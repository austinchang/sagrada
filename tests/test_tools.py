"""The operator's tools: acceptance check and load test."""
import argparse
import json
import os
import socket

import pytest
import torch
from served import KEY, Server

from sagrada.tools import bench, doctor, smoke, soak
from sagrada.tools.synthetic import write_checkpoint


def fake_hl_smi(tmp_path, monkeypatch, lines: list[str]) -> None:
    script = tmp_path / "hl-smi"
    script.write_text("#!/bin/sh\ncat <<'END'\n" + "\n".join(lines) + "\nEND\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")


def test_card_listing(tmp_path, monkeypatch):
    fake_hl_smi(tmp_path, monkeypatch, ["0, 5, 1.24.3-abc, 768 MiB, 131072 MiB", "1, 4, 1.24.3-abc, 98304 MiB, 131072 MiB"])
    cards, _ = doctor.query_cards()
    assert [(c["index"], c["module"], c["used_mib"]) for c in cards] == [(0, "5", 768), (1, "4", 98304)]
    by_name = {check.name: check for check in doctor.check_machine("auto")}
    assert by_name["cards"].status == doctor.WARN and "already in use: [1]" in by_name["cards"].detail
    (tmp_path / "hl-smi").write_text("#!/bin/sh\necho 'no such field' >&2\nexit 2\n")
    assert doctor.query_cards() == (None, "hl-smi failed with code 2: no such field")


CARD = {"device": "cpu", "exec_mode": "eager", "dtype": "bfloat16"}


def shifted_positions(original):
    """The kind of mistake a bridge or graph compiler could make: decode positions off by one."""
    def decode_inputs(embedding, cos, sin, *rest):
        return original(embedding, torch.roll(cos, 1, 0), torch.roll(sin, 1, 0), *rest)
    return "decode_inputs", decode_inputs


def hidden_token(original):
    """Decode does not see the newest token in each block."""
    def decode_inputs(*args):
        result = list(original(*args))
        reads, bias, groups, mapping = result[6]
        visible = (bias == 0).sum(-1, keepdim=True)
        columns = torch.arange(bias.shape[1]).view(1, -1)
        result[6] = reads, bias.masked_fill((columns == visible - 1) & (visible > 1), -1e30), groups, mapping
        return tuple(result)
    return "decode_inputs", decode_inputs


def lost_context(original):
    """Prefill with context misses the first cached block."""
    def prefill_inputs(*args):
        result = list(original(*args))
        if result[10] is not None and args[6]:
            result[10] = result[10].clone()
            result[10][..., :args[9]] = float("-inf")
        return tuple(result)
    return "prefill_inputs", prefill_inputs


@pytest.mark.parametrize("fault", [None, shifted_positions, hidden_token, lost_context])
def test_judge_tells_rounding_from_faults(tmp_path, monkeypatch, fault):
    from sagrada.model import decoder
    model = write_checkpoint(str(tmp_path / "dense"), "dense")
    with monkeypatch.context() as patch:
        if fault is not None:
            name = "prefill_inputs" if fault is lost_context else "decode_inputs"
            patch.setattr(decoder, *fault(getattr(decoder, name)))
        result = doctor._run_on_card(model, CARD)
    assert result["cached_tokens"] >= 384 and result["step_ms"] > 0
    verdict = doctor._judge(model, result, "none")
    assert verdict["accurate"] == (fault is None), verdict


def test_a_failure_is_narrowed_down(monkeypatch):
    seen = []

    def measure(name, model, options):
        seen.append(options)
        good = options.get("exec_mode") == "eager"
        return doctor.Check(name, doctor.PASS if good else doctor.FAIL, "logprob error 9.9", {})

    monkeypatch.setattr(doctor, "_measure", measure)
    check = doctor._engine_check("engine", "model", {"device": "hpu"})
    assert check.status == doctor.FAIL and seen[0] == {"device": "hpu"} and len(seen) == 3
    assert "without the graph compiler: right" in check.detail and "with plain operators: also fails" in check.detail
    assert check.data["clues"]["with plain operators"]["status"] == doctor.FAIL


def test_a_crash_becomes_a_line_in_the_report():
    result, check = doctor._isolated("crash", os._exit, 3)
    assert result is None and check.status == doctor.FAIL and "exit code 3" in check.detail
    result, check = doctor._isolated("error", int, "x")
    assert result is None and check.detail.startswith("ValueError")


def test_smoke_test_of_a_server(monkeypatch, capsys):
    monkeypatch.setenv("SAGRADA_API_KEY", KEY)
    server = Server()
    arguments = argparse.Namespace(url=server.url, model="tiny", timeout=60.0)
    try:
        assert smoke.main(arguments) == 0
        lines = capsys.readouterr().out
        for name in ("models", "streaming", "JSON schema", "prefix cache", "16 at once", "counters"):
            assert f"[PASS] {name}" in lines, lines
        assert "[WARN] chat" in lines  # a random model cannot add
        assert smoke.main(argparse.Namespace(url=server.url, model="other", timeout=60.0)) == 1
        monkeypatch.setenv("SAGRADA_API_KEY", "wrong")
        assert smoke.main(arguments) == 1 and "[FAIL] models: /v1/models answered HTTP 401" in capsys.readouterr().out
    finally:
        server.stop()
    with pytest.raises(ValueError, match="cannot be reached"):
        smoke.main(arguments)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        slow = argparse.Namespace(url=f"http://127.0.0.1:{silent.getsockname()[1]}", model="tiny", timeout=0.2)
        assert smoke.main(slow) == 1 and "gave no answer within 0.2 s" in capsys.readouterr().out


def options(url: str, **changes) -> argparse.Namespace:
    values = dict(url=url, model=None, concurrency=[1, 4], requests=6, input_tokens=40, output_tokens=12,
                  shared_prefix=32, timeout=60.0, json=None)
    return argparse.Namespace(**{**values, **changes})


def test_load_test(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench, "FIRST_ID", 10)
    monkeypatch.setattr(bench, "LAST_ID", 300)
    monkeypatch.setenv("SAGRADA_API_KEY", KEY)
    server = Server()
    try:
        path = tmp_path / "result.json"
        assert bench.main(options(server.url, json=str(path))) == 0
        runs = json.loads(path.read_text())["runs"]
        assert [run["concurrency"] for run in runs] == [1, 4]
        for run in runs:
            assert run["failed"] == 0 and run["output_tokens"] == 6 * 12
            assert run["ttft_ms"]["p50"] <= run["ttft_ms"]["p99"] and run["cached_share"] >= 0.3
        with pytest.raises(ValueError, match="maximum context"):
            bench.main(options(server.url, input_tokens=600))
        monkeypatch.setenv("SAGRADA_API_KEY", "wrong")
        with pytest.raises(ValueError, match="401"):
            bench.main(options(server.url))
    finally:
        server.stop()
    with pytest.raises(ValueError, match="cannot be reached"):
        bench.main(options(server.url))


def test_percentiles():
    assert bench.percentile([3.0], 0.99) == 3.0
    assert bench.percentile([4.0, 1.0, 2.0, 3.0], 0.5) == 2.5
    assert bench.percentile(list(range(101)), 0.99) == 99


def test_soak_test_of_a_server(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SAGRADA_API_KEY", KEY)
    server = Server("--max-num-seqs", "4")
    try:
        path = tmp_path / "soak.json"
        options = argparse.Namespace(url=server.url, model=None, hours=15 / 3600, concurrency=6, context=256, interval=1.0,
                                     report_every=5.0, timeout=60.0, seed=3, json=str(path))
        code = soak.main(options)
        output = capsys.readouterr().out
        assert code == 0, output
        assert "[PASS] requests" in output and "[PASS] answers" in output and "[PASS] nothing left behind" in output
        report = json.loads(path.read_text())
        assert all(report["counts"][action] for action in soak.ACTIONS)
        assert {"host_memory_bytes:api", "host_memory_bytes:engine"} <= set(report["samples"][-1])
    finally:
        server.stop()


def test_soak_notices_what_goes_wrong():
    known = soak.Known([1], ["a", "b"], [{"a": -0.1, "c": -3.0}, {"b": -0.2, "d": -0.3}])
    assert soak.difference(known, ["a", "b"], known.top) == 0
    assert soak.difference(known, ["a", "d"], known.top) == pytest.approx(0.1)  # two close candidates changed places
    assert soak.difference(known, ["c", "b"], known.top) == pytest.approx(2.9)  # an unlikely token
    assert soak.difference(known, ["a", "b"], [{"a": -0.9, "c": -3.0}, {"b": -0.2}]) == pytest.approx(0.8)

    def values(memory: float, **others) -> dict:
        return {"requests_running": 0, "requests_waiting": 0, "kv_cache_usage_ratio": 0.0,
                "graphs_compiled_after_warmup": 0, "host_memory_bytes:engine": memory * 2**20, **others}

    def judge(samples: list[dict], **record) -> dict[str, str]:
        full = soak.Record(samples=[soak.Sample(i * 10.0, v) for i, v in enumerate(samples)], **record)
        return {what: status for status, what, _ in soak.verdicts(full)}

    steady = judge([values(1000 + i % 3) for i in range(40)])
    assert set(steady.values()) == {soak.PASS}
    assert judge([values(1000 + 10 * i) for i in range(40)])["memory, engine"] == soak.WARN
    assert judge([values(1000), values(1000, kv_cache_usage_ratio=0.1)])["nothing left behind"] == soak.FAIL
    assert judge([values(1000), values(1000, graphs_compiled_after_warmup=2)])["graphs"] == soak.WARN
    slower = [(i * 10.0, 0.01 if i < 20 else 0.02) for i in range(40)]
    assert judge([values(1000)] * 40, pace=slower)["speed"] == soak.WARN

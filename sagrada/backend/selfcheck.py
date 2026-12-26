"""Checks on the card itself what the engine is about to rely on.

A driver, bridge and firmware combination this engine has never seen may change the signature or the behaviour of a
fused operator. Rather than trusting it, each operator is run through the same graph compiler as the model, on
random BF16 data, and compared with the fp32 reference computed on the host. An operator that raises or disagrees is
replaced by its plain counterpart: slower, but right.

There is no replacement for the graph compiler. The few things every graph takes for granted, above all that tensors
which live longer than one graph are updated when they should be and left alone otherwise, are checked as well. If
one of them does not hold, the engine refuses to start.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import torch

from sagrada.backend.kernels import (FP8_MAX, MASKED, Kernels, attention_over_groups, fp8_quantize, groups_for_decode,
                                     groups_for_prompt, select_for_decode, select_for_prompt, swap)
from sagrada.backend.runtime import Runtime
from sagrada.config import ConfigError, EngineConfig
from sagrada.log import get_logger
from sagrada.model.spec import MXFP4_GROUP, ModelSpec, NgramSpec
from sagrada.ngrams import NgramHash

logger = get_logger(__name__)

# BF16 keeps about 8 bits; the relative L2 error of a healthy kernel is well below one percent.
TOLERANCE = 0.02
FP8_TOLERANCE = 0.08


@dataclass
class KernelReport:
    kernel: str
    case: str
    ok: bool
    error: float | None
    detail: str = ""


@dataclass
class _Case:
    """``kernel`` is what to give up if it fails, ``method`` what to call if that is something else."""
    kernel: str
    case: str
    inputs: tuple  # host tensors, and lists of them
    rows: torch.Tensor | None = None  # which part of the result to compare
    tolerance: float = TOLERANCE
    method: str = ""


class _Parts:
    """Goes to the card as one tensor and arrives as a list of its parts."""

    def __init__(self, tensors: list[torch.Tensor]):
        self.whole = torch.stack(tensors)


# What only some models need, besides the operations all of them share.
FEATURES = ("sinks", "sizes", "selection", "groups", "ngrams", "moe", "fp8_moe", "swiglu_moe", "mxfp4_moe", "fp8_linear",
            "fp8_rows")


def features_of(spec: ModelSpec, quantization: str) -> set[str]:
    precision = spec.precision(quantization)
    found = {"sinks"} if spec.attention_sinks else set()
    if spec.latent is not None:
        found |= {"sizes"} if spec.latent.value_dim != spec.latent.plain_dim + spec.latent.rope_dim else set()
        found |= {"selection"} if spec.latent.index_top_k else set()
    if spec.group_index is not None:
        found.add("groups")
    if spec.ngrams is not None:
        found.add("ngrams")
    if precision == "fp8":
        found.add("fp8_linear")
        if spec.ngrams is not None or spec.moe is not None:
            found.add("fp8_rows")
    if spec.moe is not None and spec.moe.swiglu is not None:
        found.add("mxfp4_moe" if precision == "mxfp4" else "swiglu_moe")
    elif spec.moe is not None:
        found.add("fp8_moe" if precision == "fp8" else "moe")
    return found


def _cases(features: Collection[str]):
    generator = torch.Generator().manual_seed(1234)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    yield _Case("rms_norm", "3-D", (rand(4, 9, 64), rand(64).abs() + 0.5, 1e-6))

    angles = torch.rand(24, 1, 16, generator=generator) * 6.28
    angles = torch.cat((angles, angles), dim=-1)
    yield _Case("rotary", "blockwise", (rand(24, 4, 32), angles.cos().to(torch.bfloat16),
                                        angles.sin().to(torch.bfloat16)))

    lengths = torch.tensor([128, 77], dtype=torch.int32)
    q, k, v = rand(2, 8, 128, 32), rand(2, 2, 128, 32), rand(2, 2, 128, 32)
    valid = torch.arange(128).view(1, 1, -1, 1) < lengths.view(-1, 1, 1, 1)
    yield _Case("prompt_attention", "causal, right padding, grouped KV heads", (q, k, v, None, lengths), valid)

    past_k, past_v = rand(2, 2, 256, 32), rand(2, 2, 256, 32)
    past = torch.tensor([256, 130], dtype=torch.int32)
    columns, rows = torch.arange(256).view(1, 1, -1), torch.arange(128).view(1, -1, 1)
    visible = torch.cat(((columns < past.view(-1, 1, 1)).expand(2, 128, -1),
                         (columns[..., :128] <= rows) & (columns[..., :128] < lengths.view(-1, 1, 1))), dim=-1)
    mask = torch.zeros(visible.shape, dtype=torch.bfloat16).masked_fill(~visible, float("-inf")).unsqueeze(1)
    with_context = (q, torch.cat((past_k, k), 2), torch.cat((past_v, v), 2), mask, lengths)
    yield _Case("prompt_attention", "explicit mask with context", with_context, valid)
    if "sizes" in features:
        yield _Case("prompt_attention", "values of another size than the keys",
                    (q, k, rand(2, 2, 128, 20), None, lengths), valid)
    if "sinks" in features:
        sinks = rand(8) + 2
        yield _Case("prompt_attention", "causal, attention sinks", (q, k, v, None, lengths, sinks), valid)
        yield _Case("prompt_attention", "explicit mask, attention sinks", (*with_context, sinks), valid)

    groups = torch.tensor([0, 0, 0, 1, 2, 2, 3, 3], dtype=torch.int32)  # three rows, the last two blocks are padding
    mapping = (groups.view(-1, 1) == torch.arange(3).view(1, -1)).to(torch.bfloat16)
    top = torch.randn(8, 8, generator=generator) * 3
    total = torch.rand(8, 8, generator=generator) * 20 + 1
    yield _Case("merge_block_weights", "padded groups", (top, total, groups, mapping), (groups < 3).view(-1, 1))

    experts, hidden, ffn = 8, 64, 96
    ids = torch.stack([torch.randperm(experts, generator=generator)[:3] for _ in range(40)])
    weights = torch.softmax(torch.randn(40, 3, generator=generator), dim=-1)
    gate_up = [rand(2 * ffn, hidden) * 0.1 for _ in range(experts)]
    down = [rand(hidden, ffn) * 0.1 for _ in range(experts)]
    biases = [rand(2 * ffn) for _ in range(experts)], [rand(hidden) for _ in range(experts)]
    if "moe" in features:
        x, parts = rand(40, hidden), (_Parts(gate_up), _Parts(down))
        yield _Case("moe", "8 experts, top 3", (x, ids, weights, gate_up, down, "silu"))
        yield _Case("moe_by_token", "matrices of all experts in one tensor", (x, ids, weights, *parts, "silu"),
                    method="moe")
        yield _Case("moe_by_token", "chosen experts only", (x, ids, weights, *(part.whole for part in parts), "silu"))
    if "fp8_moe" in features:
        pairs = [(fp8_quantize(a), fp8_quantize(b)) for a, b in zip(gate_up, down)]
        x, matrices = rand(40, hidden), ([a[0] for a, _ in pairs], [b[0] for _, b in pairs])
        scales = [a[1].squeeze(-1) for a, _ in pairs], [b[1].squeeze(-1) for _, b in pairs]
        parts, part_scales = [_Parts(x) for x in matrices], [_Parts(x) for x in scales]
        yield _Case("fp8_moe", "dynamic scales", (x, ids, weights, *matrices, *scales, "silu"), None, FP8_TOLERANCE)
        yield _Case("moe_by_token", "FP8 matrices of all experts in one tensor",
                    (x, ids, weights, *parts, *part_scales, "silu"), None, FP8_TOLERANCE, method="fp8_moe")
        yield _Case("moe_by_token", "chosen experts only, FP8", (
            x, ids, weights, *(part.whole for part in parts), "silu", *(part.whole for part in part_scales)))
    if "fp8_rows" in features:
        table = fp8_quantize(torch.randn(300, 16, generator=generator))[0]
        picked = torch.randint(0, 300, (50,), dtype=torch.int32, generator=generator)
        yield _Case("fp8_rows", "rows of a table in FP8", (table, picked, torch.bfloat16))
    if "swiglu_moe" in features:
        yield _Case("swiglu_moe", "8 experts, top 3",
                    (rand(40, hidden) * 3, ids, weights, gate_up, down, *biases, 1.702, 7.0))
    if "mxfp4_moe" in features:

        def packed(rows: int, columns: int) -> list[torch.Tensor]:
            return [torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=generator)
                    for _ in range(experts)]

        def exponents(rows: int, columns: int) -> list[torch.Tensor]:
            return [torch.randint(118, 123, (rows, columns // MXFP4_GROUP), dtype=torch.uint8, generator=generator)
                    for _ in range(experts)]

        yield _Case("mxfp4_moe", "8 experts, top 3", (
            rand(40, hidden) * 3, ids, weights, packed(2 * ffn, hidden), packed(hidden, ffn),
            exponents(2 * ffn, hidden), exponents(hidden, ffn), *biases, 1.702, 7.0))

    if "fp8_linear" in features:
        weight = rand(48, 64)
        scale = (weight.float().abs().amax(dim=-1) + 1e-8) / FP8_MAX
        yield _Case("fp8_linear", "dynamic scales", (rand(20, 64), (weight.float() / scale.unsqueeze(-1)).to(
            torch.float8_e4m3fn), scale), None, FP8_TOLERANCE)


def _graph_cases(features: Collection[str]):
    """Yields (case, tensors, graphs). Each graph is a function of all the tensors and may update them in place."""
    from sagrada.runner.sampling import record_tokens

    generator = torch.Generator().manual_seed(4321)
    block = 16

    def rand(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(dtype)

    def write_block(cache, values, slots, blocks):
        cache.index_copy_(0, slots.to(torch.int64), values)
        return cache.unflatten(0, (-1, block)).index_select(0, blocks) * 2

    def read_block(cache, values, slots, blocks):
        return cache.unflatten(0, (-1, block)).index_select(0, blocks).float().sum(dim=1)

    slots = torch.tensor([[2], [5]], dtype=torch.int32) * block + torch.arange(block, dtype=torch.int32)
    yield "KV cache: write, then read in the same and the next graph", (
        rand(8 * block, 4, 32), rand(2 * block, 4, 32), slots.flatten(), torch.tensor([5, 0, 2, 7], dtype=torch.int32)
    ), (write_block, read_block)

    def advance(pool, saved, rows, places, step):
        state = pool.index_select(0, rows)
        fresh = state * 0.5 + step
        pool.index_copy_(0, rows.to(torch.int64), fresh)
        return torch.matmul(fresh, swap(state, -1, -2))

    def save(pool, saved, rows, places, step):
        saved.index_copy_(0, places.to(torch.int64), pool.index_select(0, rows))

    fp32 = torch.float32
    yield "recurrent states: read, update and save", (
        rand(5, 4, 8, 8, dtype=fp32), torch.zeros(3, 4, 8, 8), torch.tensor([3, 1], dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32), rand(2, 4, 8, 8, dtype=fp32)), (advance, save)

    def record(board, table, tokens, rows, host_ids, use_host):
        record_tokens(board, rows, tokens)

    def feed(board, table, tokens, rows, host_ids, use_host):
        ids = host_ids * use_host + board.index_select(0, rows) * (use_host == 0).to(torch.int32)
        return ids, table.index_select(0, ids)

    yield "token board: written by one graph, read by another", (
        torch.zeros(9, dtype=torch.int32), rand(50, 32), torch.tensor([7, 41, -1, 12], dtype=torch.int32),
        torch.tensor([3, 0, 8, 5], dtype=torch.int32), torch.tensor([0, 0, 2, 33], dtype=torch.int32),
        torch.tensor([0, 0, 1, 1], dtype=torch.int32)), (record, feed)

    if "selection" in features:

        def prompt(q, weights, keys, blocks, bias, groups, mapping):
            return (select_for_prompt(q, weights, keys, None, 20) == 0).to(torch.int32)

        def decode(q, weights, keys, blocks, bias, groups, mapping):
            return (select_for_decode(q[:, 0], weights[:, 0], blocks, bias, groups, mapping, 20) == 0).to(torch.int32)

        groups = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.int32)  # two sequences and padding
        used = torch.tensor([block, block, 9, block, 11, 1, 1]).view(-1, 1)
        hidden = torch.arange(block).view(1, -1) >= used
        yield "sparse attention: the right part of the context is chosen", (
            rand(2, 40, 8, 32), rand(2, 40, 8, dtype=fp32), rand(2, 40, 32), rand(7, block, 32),
            torch.zeros(7, block).masked_fill(hidden, MASKED), groups,
            (groups.view(-1, 1) == torch.arange(2).view(1, -1)).to(torch.bfloat16)), (prompt, decode)


    if "groups" in features:

        def prompt_groups(q, keys, blocks, bias, groups, mapping):
            return (groups_for_prompt(q, keys, None, 5, 4) == 0).to(torch.int32)

        def decode_groups(q, keys, blocks, bias, groups, mapping):
            return (groups_for_decode(q[:, 0], blocks, bias, groups, mapping, 5, 4) == 0).to(torch.int32)

        groups = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.int32)
        used = torch.tensor([block, block, 9, block, 11, 1, 1]).view(-1, 1)
        hidden = torch.arange(block).view(1, -1) >= used
        keys = rand(2, 12, 32)
        keys[:, ::3] = 0  # groups that no query is interested in
        yield "sparse attention: the right groups of the context are chosen", (
            rand(2, 48, 4, 32), keys, rand(7, block // 4, 32), torch.zeros(7, block).masked_fill(hidden, MASKED), groups,
            (groups.view(-1, 1) == torch.arange(2).view(1, -1)).to(torch.bfloat16)), (prompt_groups, decode_groups)

        def own_keys(entries, index_q, q, k_cache, v_cache, places, past, length):
            return attention_over_groups(plain, index_q, entries, q, k_cache, v_cache, places, past, length, 5, 4)

        plain, entries = Kernels(), rand(112, 32)
        entries[::3] = 0
        yield "sparse attention: every query gets the keys of its own groups", (
            entries, rand(64, 4, 32), rand(64, 8, 32), rand(800, 2, 32), rand(800, 2, 32),
            torch.randperm(200, generator=generator)[:112].to(torch.int32), torch.tensor([352], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32)), (own_keys,)

    if "ngrams" in features:
        from sagrada.model.layers import finish_hash, hash_tables
        spec = NgramSpec(layers=(0,), dim=64, order=3, heads_per_order=8, table_size=10_000_000, seed=1234, conv_kernel=4,
                         boundary=0)
        hashing = NgramHash.create(spec, 5000, 0)
        recent = torch.randint(0, 5000, (40, 2), generator=generator)
        recent[::7, 0] = recent[::5, 1] = 0
        yield "n-gram tables: the right rows are looked up", (
            torch.randint(0, 5000, (40,), dtype=torch.int32, generator=generator),
            torch.from_numpy(hashing.before(recent.numpy())), *hash_tables(hashing, 0, spec.heads)), (finish_hash,)


def _difference(actual, expected) -> str | None:
    actual = actual.cpu()
    if not expected.dtype.is_floating_point:
        wrong = int((actual != expected).sum())
        return f"{wrong} of {expected.numel()} integers are wrong" if wrong else None
    error = float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6))
    return None if error <= TOLERANCE else f"relative error {error:.4f}"


@torch.inference_mode()
def check_graphs(runtime: Runtime, features: Collection[str] = FEATURES) -> list[KernelReport]:
    """Runs small graphs that share tensors, on the card and on the host, and compares everything they leave behind."""
    reports = []
    for case, host, graphs in _graph_cases(features):
        problem = None
        try:
            card = _to(list(host), runtime.device)
            compiled = [runtime.compile(graph) for graph in graphs]
            for turn in range(3):
                for graph, program in zip(graphs, compiled):
                    outputs, results = graph(*host), program(*card)
                    pairs = [] if outputs is None else (
                        [(results, outputs)] if isinstance(outputs, torch.Tensor) else list(zip(results, outputs)))
                    found = [(f"result {i}", _difference(a, b)) for i, (a, b) in enumerate(pairs)]
                    found += [(f"tensor {i}", _difference(a, b)) for i, (a, b) in enumerate(zip(card, host))]
                    problem = problem or next((f"{place} after {graph.__name__}, turn {turn + 1}: {what}"
                                               for place, what in found if what), None)
        except Exception as error:  # noqa: BLE001
            problem = f"{type(error).__name__}: {str(error)[:300]}"
        reports.append(KernelReport("graph", case, problem is None, None, problem or ""))
    return reports


def require_working_graphs(runtime: Runtime, features: Collection[str], quiet: bool = False) -> None:
    broken = [report for report in check_graphs(runtime, features) if not report.ok]
    if not broken:
        if not quiet:
            logger.info("graph check: ok")
        return
    how = "compiled graphs do" if runtime.exec_mode == "compile" else "the card does"
    raise ConfigError(f"{how} not behave as the engine needs, so its answers would be wrong. "
                      + "; ".join(f"{report.case}: {report.detail}" for report in broken)
                      + ". Run the doctor and keep its report"
                      + (". --enforce-eager avoids the graph compiler, but is slow" if runtime.exec_mode == "compile"
                         else ""))


def _to(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device, copy=True)  # also if the device is the host: graphs update their inputs
    if isinstance(value, _Parts):
        whole = value.whole.to(device)
        return [whole[index] for index in range(whole.shape[0])]
    return [_to(item, device) for item in value] if isinstance(value, list) else value


@torch.inference_mode()
def check_kernels(runtime: Runtime, kernels: Kernels, features: Collection[str] = FEATURES,
                  only: Collection[str] | None = None) -> list[KernelReport]:
    """Compares the fused operators, or ``only`` some of them, with plain ones in fp32 on the host."""

    def widen(value):
        if isinstance(value, _Parts):
            value = list(value.whole)
        if isinstance(value, list):
            return [widen(item) for item in value]
        return value.float() if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 else value

    reference = Kernels(fp32_softmax=True)
    reports = []
    for case in _cases(features):
        if only is not None and case.kernel not in only:
            continue
        try:
            method = case.method or case.kernel
            expected = getattr(reference, method)(*widen(list(case.inputs))).float()
            compiled = runtime.compile(lambda *args, method=getattr(kernels, method): method(*args))
            actual = compiled(*[_to(x, runtime.device) for x in case.inputs]).cpu().float()
            if case.rows is not None:
                expected, actual = expected * case.rows, torch.where(case.rows, actual, 0.0)
            error = float((actual - expected).norm() / expected.norm())
            ok = error <= case.tolerance  # False for NaN as well
            reports.append(KernelReport(case.kernel, case.case, ok, error, "" if ok else f"limit is {case.tolerance}"))
        except Exception as error:  # noqa: BLE001 - whatever goes wrong, the fallback is the same
            reports.append(KernelReport(case.kernel, case.case, False, None, f"{type(error).__name__}: {str(error)[:300]}"))
    return reports


@torch.inference_mode()
def check_sampling(runtime: Runtime, vocab_size: int) -> list[KernelReport]:
    """The device sampler against the same code on the host. With the random numbers given, the tokens must agree."""
    from sagrada.core.modes import FULL, GREEDY, MODE_NAMES, PLAIN, TOP_K
    from sagrada.runner.sampling import sample_tokens

    rows = 16
    generator = torch.Generator().manual_seed(99)
    logits = torch.randn(rows, vocab_size, generator=generator) * 4
    floats = torch.tensor([[0.8, 0.9, 0.001, (row + 0.5) / rows] for row in range(rows)])
    reports = []
    for mode in (GREEDY, PLAIN, TOP_K, FULL):
        top_k = torch.full((rows,), 40 if mode == TOP_K else 0, dtype=torch.int32)
        try:
            expected = sample_tokens(logits, floats, top_k, mode)
            compiled = runtime.compile(lambda *args, mode=mode: sample_tokens(*args, mode))
            actual = compiled(*(_to(x, runtime.device) for x in (logits, floats, top_k))).cpu()
            wrong = int((actual != expected).sum())
            # One may differ: rounding decides if a random number falls exactly between two tokens.
            reports.append(KernelReport("sampling", MODE_NAMES[mode], wrong <= 1, wrong / rows))
        except Exception as error:  # noqa: BLE001
            reports.append(KernelReport("sampling", MODE_NAMES[mode], False, None,
                                        f"{type(error).__name__}: {str(error)[:300]}"))
    return reports


def _log(report: KernelReport, quiet: bool) -> None:
    value = "failed to run" if report.error is None else f"relative error {report.error:.4f}"
    log = logger.warning if not report.ok else logger.debug if quiet else logger.info
    log("kernel check %-20s %-42s %s: %s %s", report.kernel, report.case, "ok" if report.ok else "DISABLED", value,
        report.detail)


def device_sampling_works(runtime: Runtime, vocab_size: int, quiet: bool = False) -> bool:
    reports = check_sampling(runtime, vocab_size)
    for report in reports:
        _log(report, quiet)
    if all(report.ok for report in reports):
        return True
    logger.warning("the card does not sample correctly; tokens are drawn on the host, which costs speed")
    return False


def select_kernels(runtime: Runtime, config: EngineConfig, spec: ModelSpec, quiet: bool = False) -> Kernels:
    """The fused kernels that passed the comparison, and the plain version of the ones that did not.

    ``quiet`` leaves out the lines about healthy kernels; with several cards one list is enough.
    """
    try:
        from sagrada.backend.hpu_kernels import HpuKernels
        kernels = HpuKernels(config.fp32_softmax)
    except Exception:  # noqa: BLE001
        logger.exception("the fused HPU kernels are not usable; falling back to plain PyTorch operators")
        return Kernels(config.fp32_softmax)
    reports = check_kernels(runtime, kernels, features_of(spec, config.quantization))
    for report in reports:
        _log(report, quiet)
    failed = frozenset(report.kernel for report in reports if not report.ok)
    if "mxfp4_moe" in failed:
        # The plain version unpacks every expert at every step, which is out of the question.
        how = "" if runtime.exec_mode == "compile" else ", and only exists in compiled graphs"
        raise ConfigError(f"the operator for experts in MXFP4 does not work on this card{how}. Without --quantization "
                          "mxfp4 the experts are unpacked to BF16, which needs four times the memory")
    if failed:
        kernels = HpuKernels(config.fp32_softmax, disabled=failed)
        broken = [report for report in check_kernels(runtime, kernels, features_of(spec, config.quantization),
                                                     only=failed - {"moe_by_token"}) if not report.ok]
        if broken:
            raise ConfigError("neither the card's own operators nor plain ones give the right results for: "
                              + "; ".join(f"{report.kernel} ({report.detail})" for report in broken)
                              + ". Run the doctor and keep its report")
        logger.warning("running without the card's own operators for: %s. Results are correct but slower.",
                       ", ".join(sorted(failed)))
    return kernels

"""The HTTP server as a client sees it: a real process, real sockets."""
import json
import threading
import time

import httpx
import jsonschema
import pytest
from served import KEY, Server, served_model

SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "enum": ["Taipei", "Hsinchu"]},
                                           "days": {"type": "integer", "minimum": 1, "maximum": 9}},
          "required": ["city", "days"], "additionalProperties": False}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "x", "parameters": SCHEMA}},
         {"type": "function", "function": {"name": "stop_line", "parameters": {
             "type": "object", "properties": {"line": {"type": "integer", "enum": [3]}}, "required": ["line"],
             "additionalProperties": False}}}]


@pytest.fixture(scope="module")
def server():
    running = Server("--reasoning-parser", "qwen3", "--tool-call-parser", "hermes")
    yield running
    assert running.stop() in (0, -15), running.log


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(served_model())


def contents(events: list[dict], index: int = 0, key: str = "content") -> str:
    return "".join(c["delta"].get(key) or "" for e in events for c in e["choices"] if c["index"] == index)


def finish(events: list[dict], index: int = 0) -> str:
    reasons = [c["finish_reason"] for e in events for c in e["choices"] if c["index"] == index and c["finish_reason"]]
    assert len(reasons) == 1
    return reasons[0]


# --- basics ----------------------------------------------------------------------------------------------------------


def test_service_endpoints(server):
    assert httpx.get(server.url + "/health", trust_env=False).json() == {"status": "ok"}
    models = server.http.get("/v1/models").json()["data"]
    assert [m["id"] for m in models] == ["tiny", "tiny-alias"] and models[0]["max_model_len"] == 512
    assert server.http.get("/v1/models/tiny-alias").json()["id"] == "tiny-alias"
    assert server.http.get("/v1/models/some/other").status_code == 404
    assert server.http.get("/version").json()["engine"] == "sagrada"
    text = server.http.get("/metrics").text
    assert "sagrada_kv_cache_usage_ratio" in text and "sagrada_time_to_first_token_seconds_bucket" in text


def test_every_answer_names_its_request(server):
    given = server.http.get("/v1/models", headers={"X-Request-Id": "from-the-proxy-7"})
    assert given.headers["x-request-id"] == "from-the-proxy-7"
    ids = {server.http.get("/v1/models", headers=h).headers["x-request-id"] for h in ({}, {"X-Request-Id": "a b"}, {})}
    assert len(ids) == 3 and all(len(name) == 32 for name in ids)


def test_tokenize_round_trip(server, tokenizer):
    text = "Hello 世界, 1 2 3"
    done = server.post("/tokenize", prompt=text, return_token_strs=True).json()
    assert done["tokens"] == tokenizer(text)["input_ids"] and done["count"] == len(done["token_strs"])
    assert server.post("/detokenize", tokens=done["tokens"]).json()["prompt"] == text
    chat = server.post("/tokenize", messages=[{"role": "user", "content": "Hi"}]).json()["tokens"]
    assert tokenizer.decode(chat) == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"


def test_greedy_answer_is_the_reference_answer(server, tokenizer):
    """Tokenizer, template, engine and detokenizer together must equal HuggingFace end to end."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(served_model(), dtype=torch.float32).eval()
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Hello there"}], tokenize=False,
                                           add_generation_prompt=True)
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    expected = model.generate(ids, max_new_tokens=24, do_sample=False)[0, ids.shape[1]:].tolist()
    answer = server.chat(ignore_eos=True, chat_template_kwargs={})
    message = answer["choices"][0]["message"]
    assert message["content"].strip() == tokenizer.decode(expected, skip_special_tokens=True).strip()
    assert answer["usage"]["prompt_tokens"] == ids.shape[1] and answer["usage"]["completion_tokens"] == 24
    assert answer["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("options", [
    dict(temperature=0),
    dict(temperature=1.0, seed=5, top_k=20),
    dict(temperature=0.9, seed=11, n=3, repetition_penalty=1.2),
])
def test_streaming_and_plain_answers_agree(server, options):
    body = dict(model="tiny", max_tokens=40, ignore_eos=True, **options)
    messages = [{"role": "user", "content": "Tell me something 你好"}]
    plain = server.post("/v1/chat/completions", messages=messages, **body).json()
    events = server.stream("/v1/chat/completions", messages=messages, stream_options={"include_usage": True}, **body)
    for choice in plain["choices"]:
        assert contents(events, choice["index"]) == choice["message"]["content"]
        assert finish(events, choice["index"]) == choice["finish_reason"] == "length"
    assert len(plain["choices"]) == options.get("n", 1)
    usage = events[-1]
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 40 * options.get("n", 1)
    assert plain["usage"]["total_tokens"] == usage["usage"]["total_tokens"]
    if options.get("n"):
        assert len({c["message"]["content"] for c in plain["choices"]}) == 3


def test_completions_with_several_prompts(server, tokenizer):
    prompts = ["The quick brown", "def main():"]
    body = dict(max_tokens=20, temperature=0, ignore_eos=True)
    plain = server.post("/v1/completions", prompt=prompts, logprobs=2, **body).json()
    assert [c["index"] for c in plain["choices"]] == [0, 1]
    single = server.post("/v1/completions", prompt=tokenizer(prompts[1])["input_ids"], **body).json()
    assert single["choices"][0]["text"] == plain["choices"][1]["text"]
    logprobs = plain["choices"][0]["logprobs"]
    assert len(logprobs["tokens"]) == len(logprobs["token_logprobs"]) == len(logprobs["text_offset"]) == 20
    assert all(max(top.values()) == value for top, value in zip(logprobs["top_logprobs"], logprobs["token_logprobs"]))
    events = server.stream("/v1/completions", prompt=prompts, **body)
    for index in range(2):
        text = "".join(c["text"] for e in events for c in e["choices"] if c["index"] == index)
        assert text == plain["choices"][index]["text"]
    echoed = server.post("/v1/completions", prompt=prompts[0], echo=True, **body).json()["choices"][0]["text"]
    assert echoed == prompts[0] + plain["choices"][0]["text"]
    assert plain["usage"]["prompt_tokens"] == sum(len(tokenizer(p)["input_ids"]) for p in prompts)


def test_chat_logprobs(server):
    answer = server.chat(logprobs=True, top_logprobs=3, max_tokens=8, ignore_eos=True)
    entries = answer["choices"][0]["logprobs"]["content"]
    assert len(entries) == 8
    for entry in entries:
        assert len(entry["top_logprobs"]) == 3 and entry["logprob"] == entry["top_logprobs"][0]["logprob"]
        assert bytes(entry["bytes"]).decode() == entry["token"]
    events = server.stream("/v1/chat/completions", messages=[{"role": "user", "content": "Hello there"}],
                           logprobs=True, top_logprobs=3, max_tokens=8, temperature=0, ignore_eos=True)
    streamed = [x for e in events for c in e["choices"] for x in (c.get("logprobs") or {}).get("content") or []]
    assert [x["token"] for x in streamed] == [x["token"] for x in entries]


def test_stop_strings(server):
    body = dict(prompt="The quick brown", max_tokens=60, temperature=0, ignore_eos=True)
    free = server.post("/v1/completions", **body).json()["choices"][0]["text"]
    stop = free[20:24]
    cut = free[:free.index(stop)]
    stopped = server.post("/v1/completions", stop=[stop, "never seen"], **body).json()
    choice = stopped["choices"][0]
    assert (choice["text"], choice["finish_reason"]) == (cut, "stop")
    assert stopped["usage"]["completion_tokens"] < 60
    events = server.stream("/v1/completions", stop=stop, **body)
    assert "".join(c["text"] for e in events for c in e["choices"]) == cut
    kept = server.post("/v1/completions", stop=stop, include_stop_str_in_output=True, **body).json()
    assert kept["choices"][0]["text"] == cut + stop


def test_prefix_cache_shows_in_usage(server):
    long = "one two three four five six seven eight nine ten " * 6
    first = server.chat(long)["usage"]
    second = server.chat(long)["usage"]
    assert second["prompt_tokens_details"]["cached_tokens"] >= first["prompt_tokens"] - 32
    assert server.post("/reset_prefix_cache").status_code == 200
    assert server.chat(long)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    salted = server.chat(long, cache_salt="tenant-b")["usage"]
    assert salted["prompt_tokens_details"]["cached_tokens"] == 0


# --- constrained output ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [0, 1.0])
def test_json_schema(server, temperature):
    options = dict(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}},
                   max_tokens=450, temperature=temperature, chat_template_kwargs={"enable_thinking": False})
    choice = server.chat(**options)["choices"][0]
    jsonschema.validate(json.loads(choice["message"]["content"]), SCHEMA)
    assert choice["finish_reason"] == "stop"
    events = server.stream("/v1/chat/completions", messages=[{"role": "user", "content": "?"}], **options)
    jsonschema.validate(json.loads(contents(events)), SCHEMA)


def test_white_space_in_json_is_limited(server, tokenizer):
    """A model that only wants to emit line breaks must still finish its object."""
    line_break = tokenizer("\n")["input_ids"]
    choice = server.chat(response_format={"type": "json_schema", "json_schema": {"schema": SCHEMA}}, max_tokens=450,
                         logit_bias={str(line_break[0]): 90}, chat_template_kwargs={"enable_thinking": False})[
                             "choices"][0]
    assert choice["finish_reason"] == "stop" and choice["message"]["content"].count("\n") > 40
    jsonschema.validate(json.loads(choice["message"]["content"]), SCHEMA)


def test_other_constraints(server):
    closed = {"enable_thinking": False}
    assert server.chat(structured_outputs={"choice": ["alpha", "beta gamma"]}, chat_template_kwargs=closed)[
        "choices"][0]["message"]["content"] in ("alpha", "beta gamma")
    digits = server.chat(guided_regex="[0-9]{3}-[a-c]{2}", chat_template_kwargs=closed)["choices"][0]["message"]
    assert digits["content"][3] == "-" and digits["content"][:3].isdigit() and len(digits["content"]) == 6
    grammar = 'root ::= "sum(" [0-9] "," [0-9] ")"'
    assert server.chat(guided_grammar=grammar, chat_template_kwargs=closed)["choices"][0]["message"][
        "content"].startswith("sum(")
    obj = server.chat(response_format={"type": "json_object"}, max_tokens=300, temperature=0.5, seed=3,
                      chat_template_kwargs=closed)["choices"][0]
    assert obj["finish_reason"] == "length" or isinstance(json.loads(obj["message"]["content"]), (dict, list))


def test_constraint_waits_for_the_end_of_the_reasoning(server, tokenizer):
    """The bias makes the model close its reasoning at once; only what follows has to match the schema."""
    end = tokenizer.convert_tokens_to_ids("</think>")
    options = dict(response_format={"type": "json_schema", "json_schema": {"schema": SCHEMA}}, max_tokens=450)
    free = server.chat(chat_template_kwargs={"enable_thinking": True}, **{**options, "max_tokens": 12})["choices"][0]
    assert free["message"]["content"] in (None, "") and free["message"]["reasoning_content"]
    forced = server.chat(chat_template_kwargs={"enable_thinking": True}, logit_bias={str(end): 100}, **options)
    message = forced["choices"][0]["message"]
    jsonschema.validate(json.loads(message["content"]), SCHEMA)
    # Without a decision in the prompt the model may open a block itself, or answer right away.
    direct = server.chat(**options)["choices"][0]["message"]
    jsonschema.validate(json.loads(direct["content"]), SCHEMA)


# --- reasoning and tools ---------------------------------------------------------------------------------------------


def test_reasoning_is_separated(server):
    options = dict(guided_regex="[a-z]{5}</think>\\n\\n[0-9]{4}", max_tokens=60)
    # The constraint must cover the reasoning here, so the request goes through a prompt the server sees as closed.
    prompt = [{"role": "user", "content": "x"}]
    raw = server.post("/v1/completions", prompt="<|im_start|>assistant\n<think>\n", temperature=0, **options).json()
    assert "</think>" in raw["choices"][0]["text"]
    open_block = server.stream("/v1/chat/completions", messages=prompt, max_tokens=20, temperature=0,
                               ignore_eos=True, chat_template_kwargs={"enable_thinking": True})
    assert contents(open_block, key="reasoning_content") and not contents(open_block)
    assert contents(open_block, key="reasoning") == contents(open_block, key="reasoning_content")
    hidden = server.chat(max_tokens=20, ignore_eos=True, include_reasoning=False,
                         chat_template_kwargs={"enable_thinking": True})["choices"][0]["message"]
    assert "reasoning_content" not in hidden and not hidden["content"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "get_weather"}}])
def test_forced_tool_calls(server, stream, choice):
    body = dict(messages=[{"role": "user", "content": "Weather?"}], tools=TOOLS, tool_choice=choice, max_tokens=300,
                temperature=0.7, seed=2, parallel_tool_calls=False, chat_template_kwargs={"enable_thinking": False})
    if stream:
        events = server.stream("/v1/chat/completions", **body)
        calls = [call for e in events for c in e["choices"] for call in c["delta"].get("tool_calls") or []]
        reason, content = finish(events), contents(events)
        assert [call["index"] for call in calls] == list(range(len(calls)))
    else:
        answer = server.post("/v1/chat/completions", **body).json()["choices"][0]
        calls, reason, content = answer["message"]["tool_calls"], answer["finish_reason"], answer["message"]["content"]
    assert len(calls) == 1 and reason == "tool_calls" and not content
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
    function = calls[0]["function"]
    jsonschema.validate(json.loads(function["arguments"]), schemas[function["name"]])
    assert calls[0]["id"].startswith("call_") and calls[0]["type"] == "function"


@pytest.mark.parametrize("stream", [False, True])
def test_tool_calls_the_model_chooses(server, stream):
    call = '<tool_call>\\{"name": "stop_line", "arguments": \\{"line": 3\\}\\}</tool_call>'
    body = dict(messages=[{"role": "user", "content": "Stop!"}], tools=TOOLS, max_tokens=200, temperature=0,
                guided_regex="Sure\\. " + call, chat_template_kwargs={"enable_thinking": False})
    if stream:
        events = server.stream("/v1/chat/completions", **body)
        calls = [call for e in events for c in e["choices"] for call in c["delta"].get("tool_calls") or []]
        content, reason = contents(events), finish(events)
    else:
        answer = server.post("/v1/chat/completions", **body).json()["choices"][0]
        calls, content, reason = answer["message"]["tool_calls"], answer["message"]["content"], answer["finish_reason"]
    assert content == "Sure." and reason == "tool_calls"
    assert calls[0]["function"]["name"] == "stop_line" and json.loads(calls[0]["function"]["arguments"]) == {"line": 3}


def test_a_forced_call_that_is_cut_off_is_shown_as_text(server):
    body = dict(messages=[{"role": "user", "content": "Weather?"}], tools=TOOLS, tool_choice="required", max_tokens=6,
                temperature=0, chat_template_kwargs={"enable_thinking": False})
    plain = server.post("/v1/chat/completions", **body).json()["choices"][0]
    events = server.stream("/v1/chat/completions", **body)
    assert plain["finish_reason"] == finish(events) == "length" and "tool_calls" not in plain["message"]
    assert plain["message"]["content"] == contents(events) != ""


def test_developer_messages_become_system_messages(server, tokenizer):
    tokens = server.post("/tokenize", messages=[{"role": "developer", "content": "Be brief"}]).json()["tokens"]
    assert tokenizer.decode(tokens).startswith("<|im_start|>system\nBe brief")


def test_tool_results_go_back_into_the_prompt(server, tokenizer):
    messages = [{"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": '{"city": "Taipei", "days": 2}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "sunny"}]}]
    tokens = server.post("/tokenize", messages=messages).json()["tokens"]
    text = tokenizer.decode(tokens)
    assert "<tool_call>get_weather city=Taipei days=2</tool_call>" in text and "tool\nsunny" in text


# --- errors ----------------------------------------------------------------------------------------------------------

HELLO = [{"role": "user", "content": "Hello"}]


@pytest.mark.parametrize("path,body,status,fragment", [
    ("chat/completions", dict(messages=HELLO, model="gpt-9"), 404, "does not exist"),
    ("chat/completions", dict(messages=[]), 400, "must not be empty"),
    ("chat/completions", dict(messages="x"), 400, "messages"),
    ("chat/completions", dict(messages=[{"role": "wizard", "content": "x"}]), 400, "role"),
    ("chat/completions", dict(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://x"}}]}]), 400, "text only"),
    ("chat/completions", dict(messages=HELLO, temperature=-1), 400, "temperature"),
    ("chat/completions", dict(messages=HELLO, n=99), 400, "n must be"),
    ("chat/completions", dict(messages=HELLO, top_logprobs=3), 400, "logprobs"),
    ("chat/completions", dict(messages=HELLO, logprobs=True, top_logprobs=50), 400, "logprobs"),
    ("chat/completions", dict(messages=HELLO, max_tokens=0), 400, "max_tokens"),
    ("chat/completions", dict(messages=HELLO, chat_template="{{ 1 }}"), 400, "disabled"),
    ("chat/completions", dict(messages=HELLO, priority=3), 400, "priority"),
    ("chat/completions", dict(messages=HELLO, tool_choice="required"), 400, "tools"),
    ("chat/completions", dict(messages=HELLO, tools=TOOLS, tool_choice={
        "type": "function", "function": {"name": "nope"}}), 400, "unknown tool"),
    ("chat/completions", dict(messages=HELLO, response_format={"type": "json_schema", "json_schema": {
        "schema": {"type": "strange"}}}), 400, "constraint"),
    ("chat/completions", dict(messages=HELLO, guided_regex="(("), 400, "constraint"),
    ("chat/completions", dict(messages=HELLO, guided_regex="a", guided_choice=["b"]), 400, "only one"),
    ("chat/completions", dict(messages=[{"role": "user", "content": "word " * 2000}]), 400, "maximum context"),
    ("completions", dict(prompt=""), 400, "empty"),
    ("completions", dict(prompt=[999999]), 400, "token ids"),
    ("completions", dict(prompt="x", echo=True, logprobs=1), 400, "echo"),
    ("completions", dict(prompt="x", logit_bias={"word": 1}), 400, "logit_bias"),
])
def test_bad_requests(server, path, body, status, fragment):
    for stream in (False, True):  # the status must be right even if a stream was asked for
        response = server.http.post(f"/v1/{path}", json={**body, "stream": stream})
        assert response.status_code == status, response.text
        error = response.json()["error"]
        assert fragment in error["message"] and error["code"] == status


def test_transport_level_errors(server):
    assert server.http.post("/v1/completions", content=b"{nope").status_code == 400
    assert server.http.get("/v1/nothing").status_code == 404
    assert server.http.get("/v1/completions").status_code == 405
    for headers in ({"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {KEY}"}, {"Authorization": ""}):
        response = server.http.get("/v1/models", headers=headers)
        assert response.status_code == 401 and response.json()["error"]["type"] == "authentication_error"
    for path in ("/health", "/metrics", "/version", "/openapi.json"):
        assert httpx.get(server.url + path, trust_env=False).status_code == 200
    for path in ("/", "/tokenize", "/reset_prefix_cache", "/v2/anything", "/health/"):  # known or not
        assert httpx.get(server.url + path, trust_env=False).status_code == 401
    huge = b"x" * (33 * 2**20)
    assert server.http.post("/v1/completions", content=huge).status_code == 413
    pieces = (huge[i:i + 2**20] for i in range(0, len(huge), 2**20))  # no Content-Length
    assert server.http.post("/v1/completions", content=pieces).status_code == 413
    assert server.chat()["choices"]


def test_a_stop_string_inside_of_a_forced_tool_call(server):
    """What is left is no JSON and no call any more. It is shown as it is."""
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    cut = 0
    for choice in ("required", {"type": "function", "function": {"name": "f"}}):
        for seed in range(4):
            body = dict(messages=HELLO, tools=tools, tool_choice=choice, max_tokens=60, temperature=1, seed=seed,
                        stop=['{"', "}"], include_stop_str_in_output=True)
            answer = server.post("/v1/chat/completions", **body)
            assert answer.status_code == 200, answer.text
            first = answer.json()["choices"][0]
            events = server.stream("/v1/chat/completions", **body)
            assert not any("error" in event for event in events)
            streamed = [choice for event in events for choice in event["choices"]]
            assert streamed[-1]["finish_reason"] == first["finish_reason"]
            assert "".join(c["delta"].get("content") or "" for c in streamed) == (first["message"]["content"] or "")
            if first["finish_reason"] == "stop" and first["message"]["content"]:
                cut += 1
    assert cut > 2


def test_a_client_that_leaves_frees_its_place(server):
    body = dict(messages=HELLO, max_tokens=480, ignore_eos=True, temperature=0)
    with server.http.stream("POST", "/v1/chat/completions", json={**body, "stream": True}) as response:
        lines = response.iter_lines()
        for _ in range(6):
            next(lines)
    with pytest.raises(httpx.ReadTimeout):
        server.http.post("/v1/chat/completions", json=body, timeout=0.3)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and server.metric("requests_total", reason="abort") < 2:
        time.sleep(0.1)
    assert server.metric("requests_total", reason="abort") >= 2
    server.chat(max_tokens=1)
    assert server.metric("requests_running") == 0 and server.metric("kv_cache_usage_ratio") == 0


def test_many_clients_at_once(server):
    alone = {i: server.chat(f"Question {i}", max_tokens=30, ignore_eos=True)["choices"][0]["message"]["content"]
             for i in range(12)}
    results = {}

    def ask(i: int) -> None:
        events = server.stream("/v1/chat/completions", messages=[{"role": "user", "content": f"Question {i}"}],
                               max_tokens=30, temperature=0, ignore_eos=True)
        results[i] = contents(events)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == alone

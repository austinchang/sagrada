"""GPT-OSS's way of writing: every message says in a header what it is and for whom."""
import json

import pytest
from fastapi.testclient import TestClient
from served import served_model

from sagrada.config import EngineConfig
from sagrada.core.scheduler import TokenEvent
from sagrada.core.sequence import FinishReason
from sagrada.server import app
from sagrada.server.client import EngineClient
from sagrada.server.parsers import HARMONY_MARKS, Delta, HarmonyParser, harmony_state

# In the style of the published template: one call per message, a description for every tool, thoughts by either name.
TEMPLATE = """\
<|start|>system<|message|>Reasoning: {{ reasoning_effort or 'medium' }}<|end|>\
{%- for tool in tools or [] %}<|start|>developer<|message|>{{ '// ' + tool.function.description }}\
 type {{ tool.function.name }}<|end|>{%- endfor %}\
{%- for message in messages %}\
{%- if message.role == 'assistant' and message.tool_calls %}\
{%- if message.content and message.thinking %}{{ raise_exception('both') }}{% endif %}\
{%- if message.content or message.thinking %}\
<|start|>assistant<|channel|>analysis<|message|>{{ message.content or message.thinking }}<|end|>{% endif %}\
<|start|>assistant to=functions.{{ message.tool_calls[0].function.name }}<|channel|>commentary json<|message|>\
{{ message.tool_calls[0].function.arguments | tojson }}<|call|>\
{%- elif message.role == 'assistant' %}<|start|>assistant<|channel|>final<|message|>{{ message.content }}\
{%- if not loop.last or add_generation_prompt %}<|end|>{% endif %}\
{%- elif message.role == 'tool' %}<|start|>functions.x to=assistant<|channel|>commentary<|message|>\
{{ message.content | tojson }}<|end|>\
{%- else %}<|start|>{{ message.role }}<|message|>{{ message.content }}<|end|>{% endif %}{%- endfor %}\
{%- if add_generation_prompt %}<|start|>assistant{% endif %}"""
THOUGHTS = "<|channel|>analysis<|message|>Let me think. 今天<|end|><|start|>assistant"
ANSWER = "<|channel|>final<|message|>It is 4.<|return|>"
CALL = '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Taipei"}<|call|>'


def parse(text: str, step: int | None = None, state: str = "assistant", **options) -> tuple[str, str, list]:
    for name, mark in HARMONY_MARKS.items():
        text = text.replace(name, mark)
    parser, total = HarmonyParser(state, **options), Delta()
    step = step or max(1, len(text))
    for delta in [parser.push(text[i:i + step]) for i in range(0, len(text), step)] + [parser.finish()]:
        total.reasoning += delta.reasoning
        total.content += delta.content
        total.tool_calls += delta.tool_calls
    return total.reasoning, total.content, [(call.name, call.arguments) for call in total.tool_calls]


WEATHER = ("get_weather", '{"city": "Taipei"}')


@pytest.mark.parametrize("step", [1, 2, 7, None])
@pytest.mark.parametrize("text,expected", [
    (THOUGHTS + ANSWER, ("Let me think. 今天", "It is 4.", [])),
    (ANSWER, ("", "It is 4.", [])),
    (THOUGHTS + CALL, ("Let me think. 今天", "", [WEATHER])),
    (' to=functions.get_weather<|channel|>commentary json<|message|>{"city": "Taipei"}', ("", "", [WEATHER])),
    ("<|channel|>commentary<|message|>I look it up.<|end|><|start|>assistant" + CALL, ("", "I look it up.", [WEATHER])),
    ("<|channel|>analysis<|message|>cut off in the mid", ("cut off in the mid", "", [])),
    ("<|channel|>ana", ("", "", [])),
    ("no format at all", ("", "no format at all", [])),
    ("<|channel|>final<|message|>a<|channel|>final<|message|>b", ("", "ab", [])),  # an end that was left out
    ("", ("", "", [])),
])
def test_messages(text, expected, step):
    assert parse(text, step) == expected


def test_the_end_of_the_prompt_decides_where_the_answer_begins():
    assert harmony_state("<|start|>user<|message|>Hi<|end|><|start|>assistant") == "assistant"
    state = harmony_state("<|start|>user<|message|>Hi<|end|><|start|>assistant<|channel|>final<|message|>It")
    assert parse(" is 4.<|return|>", state=state) == ("", " is 4.", [])
    assert parse(CALL, tools=False)[1:] == ('{"city": "Taipei"}', [])  # nobody asked for calls
    assert parse(CALL + "<|start|>assistant" + CALL, single_call=True)[2] == [WEATHER]


# --- the whole server, with an engine that says what it is told to ---------------------------------------------------


class Playback(EngineClient):
    script: list[int] = []
    requests: list = []

    def start(self) -> None:
        self.info = {"max_model_len": 4096, "vocab_size": 400, "device": "none", "eos_token_ids": self.eos}
        self.requests = []

    async def stop(self) -> None:
        pass

    @property
    def ready(self) -> bool:
        return self.info is not None

    async def generate(self, request):
        self.requests.append(request)
        for index, token in enumerate(self.script):
            last = token in self.eos or index == len(self.script) - 1
            reason = FinishReason.STOP if token in self.eos else FinishReason.LENGTH
            yield [TokenEvent(request.request_id, token, reason if last else None)]
            if last:
                return


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    from tokenizers import AddedToken
    from transformers import AutoTokenizer
    path = str(tmp_path_factory.mktemp("gpt-oss"))
    tokenizer = AutoTokenizer.from_pretrained(served_model())
    tokenizer.add_special_tokens({"additional_special_tokens": [AddedToken(name, special=True) for name in HARMONY_MARKS]})
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(path)
    api = app.ApiServer(EngineConfig(model=path, device="cpu"), app.ServerConfig(served_model_names=("gpt",)))
    api.client = Playback(api.engine_config)
    api.client.eos = tuple(tokenizer.convert_tokens_to_ids(["<|return|>", "<|call|>"]))
    api.tokenizer = tokenizer
    with TestClient(app.create_app(api)) as client:
        client.api = api
        yield client


def ask(server, script: str, **body) -> tuple[dict, dict]:
    """The message of the plain answer, and the same put together from a stream."""
    server.api.client.script = server.api.tokenizer.encode(script, add_special_tokens=False)
    body = {"messages": [{"role": "user", "content": "2+2?"}], **body}
    answer = server.post("/v1/chat/completions", json=body)
    assert answer.status_code == 200, answer.text
    choice = answer.json()["choices"][0]
    streamed = {"reasoning_content": "", "content": "", "tool_calls": [], "finish_reason": None}
    for line in server.post("/v1/chat/completions", json={**body, "stream": True}).text.splitlines():
        if line.startswith("data: {"):
            part = json.loads(line[6:])["choices"][0]
            for key in ("reasoning_content", "content"):
                streamed[key] += part["delta"].get(key) or ""
            streamed["tool_calls"] += part["delta"].get("tool_calls") or []
            streamed["finish_reason"] = part["finish_reason"] or streamed["finish_reason"]
    return {**choice["message"], "finish_reason": choice["finish_reason"]}, streamed


def test_reasoning_and_answer(server):
    assert server.api.reasoning == server.api.tools == "harmony"
    # Text that looks like the format is text: the tokenizer makes ordinary tokens of it inside of an answer.
    for message in ask(server, THOUGHTS + ANSWER):
        assert message["reasoning_content"] == "Let me think. 今天" and message["content"] == "It is 4."
        assert message["finish_reason"] == "stop" and not message.get("tool_calls")
    for message in ask(server, THOUGHTS + "<|channel|>final<|message|>It is"):
        assert message["content"] == "It is" and message["finish_reason"] == "length"


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]


def test_tool_calls(server):
    for message in ask(server, THOUGHTS + CALL, tools=TOOLS):
        (call,) = message["tool_calls"]
        assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Taipei"}'} and call["id"]
        assert message["finish_reason"] == "tool_calls" and not message["content"]
        assert message["reasoning_content"] == "Let me think. 今天"
    # A forced call may come in the format's own way or as constrained JSON in the answer.
    forced = '<|channel|>final<|message|>[{"name": "get_weather", "parameters": {"city": "Taipei"}}]<|return|>'
    for script in (THOUGHTS + CALL, THOUGHTS + forced):
        for message in ask(server, script, tools=TOOLS, tool_choice="required"):
            assert [call["function"]["name"] for call in message["tool_calls"]] == ["get_weather"], script
            assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"city": "Taipei"}
            assert message["finish_reason"] == "tool_calls" and not message["content"]


def test_constraints_wait_for_the_answer(server):
    ask(server, ANSWER, response_format={"type": "json_object"})
    state, start, end = server.api.client.requests[-1].params.think
    assert (state, start) == ("open", None) and server.api.tokenizer.decode(end) == "<|channel|>final<|message|>"
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "{"}]
    ask(server, "}<|return|>", messages=messages, continue_final_message=True, add_generation_prompt=False,
        response_format={"type": "json_object"})
    assert server.api.client.requests[-1].params.think is None


def test_conversations_in_the_form_the_template_wants(server):
    def call(name: str, key: str) -> dict:
        return {"id": key, "type": "function", "function": {"name": name, "arguments": '{"a": 1}'}}

    messages = [
        {"role": "user", "content": "Compare."},
        {"role": "assistant", "content": "I ask twice.", "reasoning_content": "Hm.", "tool_calls": [call("f", "1"),
                                                                                                    call("g", "2")]},
        {"role": "tool", "tool_call_id": "1", "content": "one"},
        {"role": "tool", "tool_call_id": "2", "content": "two"},
        {"role": "assistant", "content": "Done.", "tool_calls": []},
        {"role": "user", "content": "Thanks."},
    ]
    prompt = server.api.prompter.render(messages, tools=TOOLS, options={"reasoning_effort": "high"})
    text, state = prompt.text, prompt.state
    assert state == "assistant" and "Reasoning: high" in text and "// " in text
    order = ["analysis<|message|>Hm.\n\nI ask twice.", "to=functions.f<", '{"a": 1}', '"one"', "to=functions.g<", '"two"',
             "final<|message|>Done.", "user<|message|>Thanks."]
    places = [text.index(part) for part in order]
    assert places == sorted(places) and text.count("Hm.") == 1

import json
import random

import pytest

from sagrada.server.parsers import OutputParser, thinking_state
from sagrada.server.text import StopChecker


def pieces(text, seed):
    rng = random.Random(seed)
    while text:
        size = rng.randint(1, 5)
        yield text[:size]
        text = text[size:]


def parse(text, *, reasoning="think", tools="hermes", state="undecided", schemas=None, seed=0):
    """Feeds the text in random pieces; the result must not depend on where they are cut."""
    parser = OutputParser(reasoning, tools, state, schemas)
    thought = content = ""
    calls = []
    for delta in [parser.push(piece) for piece in pieces(text, seed)] + [parser.finish()]:
        thought, content = thought + delta.reasoning, content + delta.content
        calls += [(call.name, json.loads(call.arguments)) for call in delta.tool_calls]
    return thought, content, calls


CALL = '<tool_call>\n{"name": "get", "arguments": {"city": "新竹", "n": 2}}\n</tool_call>'
XML = ("<tool_call>\n<function=run>\n<parameter=cmd>\nls -l\necho 1\n</parameter>\n<parameter=n>\n3\n</parameter>\n"
       "<parameter=flag>\ntrue\n</parameter>\n<parameter=opts>\n{\"a\": [1]}\n</parameter>\n<parameter=id>\n007\n"
       "</parameter>\n</function>\n</tool_call>")
GLM = ("<tool_call>run<arg_key>cmd</arg_key><arg_value>ls -l\necho 1\n</arg_value><arg_key>n</arg_key><arg_value>3"
       "</arg_value><arg_key>flag</arg_key><arg_value>true</arg_value><arg_key>opts</arg_key><arg_value>{\"a\": [1]}"
       "</arg_value><arg_key>id</arg_key><arg_value>007</arg_value></tool_call>")
GLM_CALL = ("run", {"cmd": "ls -l\necho 1\n", "n": 3, "flag": True, "opts": {"a": [1]}, "id": "007"})
SCHEMAS = {"run": {"properties": {"cmd": {"type": "string"}, "n": {"type": "integer"}, "flag": {"type": "boolean"},
                                  "opts": {"type": "object"}, "id": {"type": "string"}}}}


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("text,options,expected", [
    ("<think>\nhmm < 3\n</think>\n\nAnswer.", {}, ("hmm < 3", "Answer.", [])),
    ("hmm\n</think>\n\nAnswer.", dict(state="open"), ("hmm", "Answer.", [])),
    ("Answer with <think> inside.", dict(state="closed"), ("", "Answer with <think> inside.", [])),
    ("Plain answer.\n\nMore.", {}, ("", "Plain answer.\n\nMore.", [])),
    ("never finished", dict(state="open"), ("never finished", "", [])),
    ("raw <think>x</think>", dict(reasoning="none", tools="none"), ("", "raw <think>x</think>", [])),
    ("<think>t</think>Let me look.\n" + CALL, {}, ("t", "Let me look.", [("get", {"city": "新竹", "n": 2})])),
    (CALL + "\n" + CALL, {}, ("", "", [("get", {"city": "新竹", "n": 2})] * 2)),
    ("<tool_call>not json</tool_call>", {}, ("", "<tool_call>not json</tool_call>", [])),
    ('<tool_call>{"name": "f", "arguments": {}}', {}, ("", "", [("f", {})])),
    ("a < b and <tool is text", {}, ("", "a < b and <tool is text", [])),
    (XML, dict(tools="qwen_xml", schemas=SCHEMAS),
     ("", "", [("run", {"cmd": "ls -l\necho 1", "n": 3, "flag": True, "opts": {"a": [1]}, "id": "007"})])),
    ("why not</think>I will." + GLM + GLM, dict(tools="glm", schemas=SCHEMAS, state="open"),
     ("why not", "I will.", [GLM_CALL] * 2)),
    (GLM.replace("</arg_key><arg_value>", "</arg_key>\n<arg_value>").replace("</arg_value><", "</arg_value>\n<").replace(
        "run<", "run\n<"), dict(tools="glm", schemas=SCHEMAS), ("", "", [GLM_CALL])),  # as GLM-4.5 writes it
    ("<tool_call>now</tool_call>", dict(tools="glm"), ("", "", [("now", {})])),
    ("<tool_call>run<arg_key>n</arg_key><arg_value>3", dict(tools="glm", schemas=SCHEMAS), ("", "", [("run", {"n": 3})])),
    ("<tool_call>run<arg_key>n", dict(tools="glm"), ("", "<tool_call>run<arg_key>n", [])),
    ("<tool_call>two words</tool_call>", dict(tools="glm"), ("", "<tool_call>two words</tool_call>", [])),
])
def test_output_parser(text, options, expected, seed):
    assert parse(text, seed=seed, **options) == expected


def test_thinking_state():
    assert thinking_state("<|im_start|>assistant\n<think>\n") == "open"
    assert thinking_state("<|im_start|>assistant\n<think>\n\n</think>\n\n") == "closed"
    assert thinking_state("<think>old</think> text <|im_start|>assistant\n") == "undecided"


@pytest.mark.parametrize("seed", range(20))
def test_stop_strings_never_leak(seed):
    rng = random.Random(seed)
    text = "".join(rng.choice("ab#\n") for _ in range(200))
    stops = ("##", "a#b\n", "\n\n\n")
    first = min((text.find(s) for s in stops if s in text), default=len(text))
    checker, released, hit = StopChecker(stops, include=False), "", False
    for piece in pieces(text, seed):
        part, hit = checker.push(piece)
        released += part
        assert len(released) <= first and text.startswith(released)
        if hit:
            break
    released += "" if hit else checker.flush()
    assert released == text[:first] and hit == (first < len(text))

"""Splits model output into reasoning, answer and tool calls while it is being generated."""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Collection
from dataclasses import dataclass, field

from sagrada.server.text import held_back

THINK_START, THINK_END = "<think>", "</think>"
CALL_START, CALL_END = "<tool_call>", "</tool_call>"

# What stands for the markers in the text for the parser if the model writes them as control tokens: halves of characters,
# which no tokenizer produces. So an answer that merely talks about them cannot be mistaken for the real thing.
OUTPUT_MARKS = {THINK_START: "\ud810", THINK_END: "\ud811", CALL_START: "\ud812", CALL_END: "\ud813"}

# Names used by vLLM command lines, so existing start scripts keep working.
REASONING_ALIASES = {"qwen3": "think", "qwen4": "think", "deepseek_r1": "think", "glm45": "think", "glm47": "think",
                     "think": "think", "openai_gptoss": "harmony", "harmony": "harmony", "none": "none"}
TOOL_ALIASES = {"hermes": "hermes", "qwen3_coder": "qwen_xml", "qwen3_xml": "qwen_xml", "qwen4": "qwen_xml",
                "qwen_xml": "qwen_xml",
                "glm45": "glm", "glm47": "glm", "glm": "glm", "openai": "harmony", "harmony": "harmony", "none": "none"}


@dataclass
class ToolCall:
    name: str
    arguments: str  # a JSON object, as text
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:24]}")


@dataclass
class Delta:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.reasoning or self.content or self.tool_calls)


def thinking_state(prompt: str) -> str:
    """Whether the rendered prompt leaves the model inside a reasoning block: "open", "closed" or "undecided"."""
    start, end = prompt.rfind(THINK_START), prompt.rfind(THINK_END)
    if start > end and not prompt[start + len(THINK_START):].strip():
        return "open"
    if end > start and not prompt[end + len(THINK_END):].strip():
        return "closed"
    return "undecided"


class OutputParser:
    """Incremental parser. Text is released as soon as it cannot be part of a marker any more.

    ``marked`` has the markers that come as their mark (see OUTPUT_MARKS) and not as text.
    """

    def __init__(self, reasoning: str, tools: str, state: str, tool_schemas: dict[str, dict] | None = None,
                 single_call: bool = False, marked: Collection[str] = ()):
        self._tools = tools
        self._names = {OUTPUT_MARKS[marker]: marker for marker in marked}
        self._think_start, self._think_end, self._call_start, self._call_end = (
            OUTPUT_MARKS[marker] if marker in marked else marker for marker in OUTPUT_MARKS)
        self._single = single_call
        self._schemas = tool_schemas or {}
        self._buffer = ""
        self._calls = 0
        if reasoning == "none" or state == "closed":
            self._mode = "content"
        else:
            self._mode = "reasoning" if state == "open" else "undecided"
        # Templates and models put line breaks around the markers; they belong to neither part.
        self._trim = self._mode != "content" or state == "closed"

    @property
    def called_tools(self) -> bool:
        return self._calls > 0

    def push(self, text: str) -> Delta:
        self._buffer += text
        return self._drain(final=False)

    def finish(self) -> Delta:
        return self._drain(final=True)

    def _drain(self, final: bool) -> Delta:
        delta = Delta()
        while self._step(delta, final):
            pass
        delta.reasoning, delta.content = self._readable(delta.reasoning), self._readable(delta.content)
        return delta

    def _readable(self, text: str) -> str:
        """Marks in an unexpected place are nothing but text."""
        for mark, name in self._names.items():
            text = text.replace(mark, name)
        return text

    def _step(self, delta: Delta, final: bool) -> bool:
        """Processes one segment; returns True if there may be more."""
        if self._mode == "undecided":
            stripped = self._buffer.lstrip()
            if stripped.startswith(self._think_start):
                self._buffer, self._mode = stripped[len(self._think_start):], "reasoning"
                return True
            if not final and self._think_start.startswith(stripped):
                return False
            self._mode, self._trim = "content", False
            return True
        if self._trim:
            self._buffer = self._buffer.lstrip()
            if not self._buffer:
                return False
            self._trim = False
        if self._mode == "reasoning":
            return self._until(self._think_end, delta, "reasoning", "content", final)
        if self._mode == "content":
            if self._tools == "none":
                delta.content += self._buffer
                self._buffer = ""
                return False
            return self._until(self._call_start, delta, "content", "tool", final)
        return self._tool_call(delta, final)

    def _until(self, marker: str, delta: Delta, target: str, following: str, final: bool) -> bool:
        """Releases text up to ``marker`` into ``target`` and changes the mode there."""
        position = self._buffer.find(marker)
        if position >= 0:
            text, self._buffer = self._buffer[:position], self._buffer[position + len(marker):]
            setattr(delta, target, getattr(delta, target) + text.rstrip())
            self._mode, self._trim = following, following == "content"
            return True
        keep = 0
        if not final:
            keep = held_back(self._buffer, (marker,))
            # White space in front of a marker is dropped, so it has to wait as well.
            head = self._buffer[:len(self._buffer) - keep]
            keep += len(head) - len(head.rstrip())
        cut = len(self._buffer) - keep
        setattr(delta, target, getattr(delta, target) + self._buffer[:cut])
        self._buffer = self._buffer[cut:]
        return False

    def _tool_call(self, delta: Delta, final: bool) -> bool:
        position = self._buffer.find(self._call_end)
        if position < 0 and not final:
            return False
        body = self._readable(self._buffer if position < 0 else self._buffer[:position])
        self._buffer = "" if position < 0 else self._buffer[position + len(self._call_end):]
        self._mode, self._trim = "content", True
        call = self._parse_call(body)
        if call is None:
            # Better an odd-looking answer than a silently dropped one.
            delta.content += CALL_START + body + (CALL_END if position >= 0 else "")
        elif not (self._single and self._calls):
            delta.tool_calls.append(call)
            self._calls += 1
        return bool(self._buffer)

    def _parse_call(self, body: str) -> ToolCall | None:
        if self._tools == "glm":
            return self._parse_glm(body)
        if self._tools == "qwen_xml" and "<function=" in body:
            return self._parse_xml(body)
        try:
            data = json.loads(body.strip())
            name = data["name"]
            arguments = data.get("arguments", data.get("parameters", {}))
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._parse_xml(body) if "<function=" in body else None
        if not isinstance(name, str):
            return None
        if isinstance(arguments, str):
            return ToolCall(name, arguments)
        return ToolCall(name, json.dumps(arguments, ensure_ascii=False))

    def _parse_xml(self, body: str) -> ToolCall | None:
        head = re.search(r"<function=([^>\s]+)\s*>", body)
        if head is None:
            return None
        name, arguments = head.group(1), {}
        properties = self._properties(name)
        for key, value in re.findall(r"<parameter=([^>]+)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|\Z)",
                                     body[head.end():], flags=re.DOTALL):
            key = key.strip()
            value = value.removeprefix("\n").removesuffix("\n")
            arguments[key] = _convert(value, properties.get(key) or {})
        return ToolCall(name, json.dumps(arguments, ensure_ascii=False))


    def _parse_glm(self, body: str) -> ToolCall | None:
        """GLM: the name, then pairs of <arg_key> and <arg_value>. Strings are written as they are, the rest as JSON."""
        head, mark, rest = body.partition("<arg_key>")
        name = head.strip()
        pairs = re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)(?:</arg_value>|\Z)", mark + rest,
                           flags=re.DOTALL)
        if not re.fullmatch(r"[^\s<>{}\"']+", name) or (mark and not pairs):
            return None
        properties = self._properties(name)
        arguments = {key.strip(): _convert(value, properties.get(key.strip()) or {}) for key, value in pairs}
        return ToolCall(name, json.dumps(arguments, ensure_ascii=False))

    def _properties(self, tool: str) -> dict:
        return (self._schemas.get(tool) or {}).get("properties") or {}


def _types(schema: dict) -> set[str]:
    kinds = schema.get("type")
    found = set(kinds) if isinstance(kinds, list) else {kinds} if kinds else set()
    for option in schema.get("anyOf") or schema.get("oneOf") or ():
        if isinstance(option, dict):
            found |= _types(option)
    return found


def _convert(value: str, schema: dict):
    """The XML format has no types; the tool's schema tells which ones are meant."""
    kinds = _types(schema)
    if "string" in kinds and "null" not in kinds:
        return value
    text = value.strip()
    if "null" in kinds and text.lower() in ("null", "none"):
        return None
    if "string" in kinds:
        return value
    if "boolean" in kinds and text.lower() in ("true", "false"):
        return text.lower() == "true"
    if not kinds:
        # Unknown parameter: only take unmistakable JSON structures out of their text form.
        if not text.startswith(("{", "[")):
            return value
    try:
        return json.loads(text)
    except ValueError:
        return value


# --- GPT-OSS ---------------------------------------------------------------------------------------------------------

# The tokens that give GPT-OSS's output its structure. In the text of the answer each of them is represented by half of
# a character: no tokenizer produces those, so an answer that merely talks about the format cannot be mistaken for it.
HARMONY_MARKS = {"<|start|>": "\ud800", "<|end|>": "\ud801", "<|message|>": "\ud802", "<|channel|>": "\ud803",
                 "<|constrain|>": "\ud804", "<|return|>": "\ud805", "<|call|>": "\ud806"}
HARMONY_ANSWER = "<|channel|>final<|message|>"  # what is written after this is the answer
_START, _END, _MESSAGE, _CHANNEL, _CONSTRAIN, _RETURN, _CALL = HARMONY_MARKS.values()


def harmony_state(prompt: str) -> str:
    """The unfinished message at the end of a rendered prompt: normally just "assistant"."""
    _, start, tail = prompt.rpartition("<|start|>")
    return tail if start else ""


class HarmonyParser:
    """GPT-OSS answers with a series of messages, each with a header that says what it is::

        <|channel|>analysis<|message|>Let me see.<|end|>
        <|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json<|message|>{"city": "Taipei"}<|call|>
        <|start|>assistant<|channel|>final<|message|>It rains.<|return|>
    """

    def __init__(self, state: str, tools: bool = True, single_call: bool = False):
        self._tools, self._single = tools, single_call
        self._header: str | None = ""  # None inside of a message
        self._channel, self._recipient = "final", ""
        self._arguments = ""
        self._calls = 0
        self._begun = False
        for name, mark in HARMONY_MARKS.items():
            state = state.replace(name, mark)
        self.push(state)
        self._prompt = self._header or ""

    def push(self, text: str) -> Delta:
        delta = Delta()
        for part in re.split(f"([{_START}-{_CALL}])", text):
            if part in HARMONY_MARKS.values():
                self._mark(part, delta)
            elif self._header is not None:
                self._header += part
            elif self._recipient:
                self._arguments += part
            elif self._channel == "analysis":
                delta.reasoning += part
            else:  # the answer, or remarks for the user between tool calls
                delta.content += part
        return delta

    def finish(self) -> Delta:
        delta = Delta()
        if self._header is not None and not self._begun and _CHANNEL not in self._header:
            # Not the format at all. Better an odd-looking answer than none.
            delta.content = self._header.removeprefix(self._prompt)
        self._close(delta)
        return delta

    def _mark(self, mark: str, delta: Delta) -> None:
        if mark == _MESSAGE and self._header is not None:
            channel = self._header.partition(_CHANNEL)[2]
            recipient = re.search(rf"to=([^\s{_START}-{_CALL}]+)", self._header)
            self._recipient = recipient[1] if recipient else ""
            self._channel = re.match(r"\w*", channel)[0]
            self._header, self._begun = None, True
        elif mark in (_CHANNEL, _CONSTRAIN) and self._header is not None:
            self._header += mark
        elif mark == _CHANNEL:  # a new message that was not announced
            self._close(delta)
            self._header = mark
        elif mark != _MESSAGE and mark != _CONSTRAIN:
            self._close(delta)
            self._header = ""

    def _close(self, delta: Delta) -> None:
        recipient, arguments = self._recipient, self._arguments
        self._recipient = self._arguments = ""
        if not recipient:
            return
        if not self._tools:
            delta.content += arguments
        elif not (self._single and self._calls):
            delta.tool_calls.append(ToolCall(recipient.removeprefix("functions."), arguments.strip() or "{}"))
            self._calls += 1

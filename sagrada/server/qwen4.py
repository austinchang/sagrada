"""Qwen4's prompt format, written the way the model was trained on.

The published models come with a program for this and, "for backward compatibility only", with a chat template. A template
yields one long text, in which nothing tells a control token from a user who merely writes about one. Here every piece
of text is marked as one or the other, and turned into tokens on its own.
"""
from __future__ import annotations

import json
from typing import Any

from sagrada.core.params import RequestError

# How to recognise the models by their template.
SIGN = "Reasoning effort is set to "

_EFFORTS = {"xhigh": "xhigh", "high": "high", "low": "low", "off": "off", "none": "off",
            # Levels that other models have and some clients send without being asked to.
            "max": "xhigh", "medium": "high", "minimal": "low"}
_MEDIA = {"image": "<|vision_start|><|image_pad|><|vision_end|>"}
_TOOLS = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
_HOW_TO_CALL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
_EXAMPLE = ("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")

Piece = tuple[str, bool]  # a text, and whether it may contain control tokens


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _effort_of(options: dict[str, Any]) -> tuple[bool | None, str | None]:
    """What one source of settings says: thinking on or off, and how much."""
    toggle = next((options[key] for key in ("thinking", "enable_thinking") if options.get(key) is not None), None)
    if toggle is not None and not isinstance(toggle, bool):
        raise RequestError("enable_thinking must be true or false")
    effort = options.get("reasoning_effort")
    if effort is not None and effort not in _EFFORTS:
        raise RequestError(f"reasoning_effort {effort!r} is unknown; this model has xhigh, high, low and off")
    effort = None if effort is None else _EFFORTS[effort]
    if effort is not None and toggle is not None and toggle == (effort == "off"):
        raise RequestError(f"enable_thinking={toggle} and reasoning_effort={options['reasoning_effort']!r} contradict "
                           "each other")
    return False if effort == "off" else toggle if effort is None else True, None if effort == "off" else effort


def reasoning_effort(options: dict[str, Any], defaults: dict[str, Any]) -> str:
    """The level for a request, whose own settings come before those of the server."""
    thinks, effort = _effort_of(options)
    usual, usual_effort = _effort_of(defaults)
    if thinks is None:
        thinks, effort = usual, usual_effort
    if thinks is False:
        return "off"
    return effort or usual_effort or "high"


def write_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, options: dict[str, Any],
                 defaults: dict[str, Any], add_generation_prompt: bool, continue_final_message: bool) -> list[Piece]:
    """``messages`` have lists of parts as their content: {"type": "text", "text": ...} or {"type": "image"}, and tool
    results are in the order of the calls."""
    effort = reasoning_effort(options, defaults)
    keeps = next((source["preserve_thinking"] for source in (options, defaults)
                  if source.get("preserve_thinking") is not None), True)
    if not isinstance(keeps, bool):
        raise RequestError("preserve_thinking must be true or false")
    last_user = max((index for index, message in enumerate(messages) if message["role"] == "user"), default=-1)
    pieces = [*_turn("system", [(f"{SIGN}{effort}.", False)], tools)]
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "assistant":
            unfinished = continue_final_message and index == len(messages) - 1
            pieces += _assistant(message, keeps or index >= last_user, unfinished)
        elif role in ("tool", "function"):
            pieces += [("<|im_start|>tool\n", True), *_content(message), ("\n<|im_end|>\n", True)]
        else:
            pieces += _turn("user" if role == "user" else "system", _content(message))
    if add_generation_prompt:
        pieces += [("<|im_start|>assistant\n", True), ("<think>", True)]
        if effort == "off":
            pieces.append(("</think>", True))
    return [piece for piece in pieces if piece[0]]


def _turn(role: str, content: list[Piece], tools: list[dict[str, Any]] | None = None) -> list[Piece]:
    pieces = [(f"<|im_start|>{role}\n", True), *content]
    if tools:
        pieces += [("\n\n", True), (_TOOLS, True)]
        for tool in tools:
            pieces += [(_json(_described(tool)), False), ("\n", True)]
        pieces += [(_HOW_TO_CALL, True), ("<tool_call>\n", True), (_EXAMPLE, False), ("</tool_call>", True)]
    return [*pieces, ("<|im_end|>\n", True)]


def _described(tool: dict[str, Any]) -> dict[str, Any]:
    """The usual parts of a description in their usual order, whatever the client's was."""
    function = tool["function"]
    first = {key: function[key] for key in ("name", "description", "parameters") if function.get(key) is not None}
    return {"type": "function", "function": {**first, **{key: value for key, value in function.items()
                                                         if key not in first and value is not None}}}


def _content(message: dict[str, Any]) -> list[Piece]:
    return [(part["text"], False) if part["type"] == "text" else (_MEDIA[part["type"]], True)
            for part in message["content"]]


def _assistant(message: dict[str, Any], with_thoughts: bool, unfinished: bool) -> list[Piece]:
    pieces: list[Piece] = [("<|im_start|>assistant\n", True), ("<think>", True)]
    if with_thoughts:
        pieces.append(((message.get("reasoning_content") or "").strip(), False))
    pieces.append(("</think>", True))
    texts = [part["text"] for part in message["content"] if part["type"] == "text"]
    filled = [index for index, text in enumerate(texts) if text.strip()]
    if filled:
        texts = [text for index, text in enumerate(texts) if filled[0] <= index <= filled[-1]]
        texts[0] = texts[0].lstrip()
        if not unfinished:
            texts[-1] = texts[-1].rstrip()
        pieces += [(text, False) for text in texts]
    for call in message.get("tool_calls") or ():
        function = call["function"]
        body = f"<function={function['name']}>\n"
        for key, value in (function.get("arguments") or {}).items():
            body += f"<parameter={key}>\n{value if isinstance(value, str) else _json(value)}\n</parameter>\n"
        pieces += [("<tool_call>\n", True), (f"{body}</function>\n", False), ("</tool_call>", True)]
    return pieces if unfinished else [*pieces, ("<|im_end|>", True), ("\n", True)]


def in_order_of_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Puts the results of several tool calls into the order of the calls. They have no names in the prompt."""
    ordered: list[dict[str, Any]] = []
    places: dict[str, int] = {}
    run: list[dict[str, Any]] = []

    def finish() -> None:
        found = [places.get(str(message.get("tool_call_id"))) for message in run]
        if None not in found:
            run.sort(key=lambda message: places[str(message["tool_call_id"])])
        ordered.extend(run)
        run.clear()

    for message in messages:
        if message["role"] in ("tool", "function"):
            run.append(message)
            continue
        finish()
        if message["role"] == "assistant":
            places = {}
            for index, call in enumerate(message.get("tool_calls") or ()):
                places.setdefault(str(call.get("id")), index)
        ordered.append(message)
    finish()
    return ordered

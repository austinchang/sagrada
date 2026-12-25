"""Chat messages to prompt text."""
from __future__ import annotations

import base64
import binascii
import json
import threading
from dataclasses import dataclass, field
from typing import Any

from sagrada.core.params import RequestError
from sagrada.guides import load_tokenizer
from sagrada.images import ImageInput, ImageProcessor
from sagrada.server import qwen4
from sagrada.server.parsers import HARMONY_ANSWER, HARMONY_MARKS, OUTPUT_MARKS, harmony_state, thinking_state

_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}


@dataclass
class Rendered:
    """A prompt before it is turned into tokens."""
    text: str
    state: str  # where in its answer it leaves the model: see thinking_state and harmony_state
    pieces: list[qwen4.Piece] | None = None  # if there are any, each one becomes tokens on its own
    pictures: list[str] = field(default_factory=list)  # their addresses, in the order of the prompt


class Prompter:
    """Tokenizer and chat template of one model."""

    def __init__(self, path: str, trust_remote_code: bool, chat_template: str | None,
                 template_defaults: dict[str, Any] | None, eyes: ImageProcessor | None = None,
                 max_images: int | None = None):
        """``eyes`` prepares pictures for a model that can see; at most ``max_images`` of them per request."""
        self.eyes, self.max_images = eyes, max_images
        self.tokenizer = load_tokenizer(path, trust_remote_code)
        if chat_template is not None:
            self.tokenizer.chat_template = chat_template
        self.template_defaults = template_defaults or {}
        template = self.tokenizer.chat_template or ""
        template = template if isinstance(template, str) else json.dumps(template)
        # GPT-OSS's format, in which every message says what it is for.
        self.harmony = HARMONY_ANSWER in template
        # Qwen4 has a format that a template cannot express, unless somebody insists on one.
        self.qwen4 = qwen4.SIGN in template and chat_template is None
        self._lock = threading.Lock()
        self._fast = self._fast_tokenizer()
        self._plain = self._without_control_tokens() if self.qwen4 else None

    def _fast_tokenizer(self):
        """A function of the Rust tokenizer behind the Python one that is thread-safe and lets other threads run.

        The Python wrapper does neither, and a few model classes change its results. So the fast path is only used if
        both agree on a sample. Of the Rust tokenizer's functions only the ones for several texts release the GIL;
        with the others a long prompt would stop the output of every other request until it is done.
        """
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None:
            return None
        backend.no_truncation()
        backend.no_padding()
        encode = getattr(backend, "encode_batch_fast", backend.encode_batch)  # the fast one leaves out the offsets

        def fast(text: str, add_special_tokens: bool) -> list[int]:
            return encode([text], add_special_tokens=add_special_tokens)[0].ids

        sample = "Hello,  world!\n\n\t1234 été 你好，世界 🙂 <|im_start|></s>"
        same = all(fast(sample, special) == self._encode_slowly(sample, special) for special in (True, False))
        return fast if same else None

    def _without_control_tokens(self):
        """A copy of the Rust tokenizer to which a control token is nothing but text. The one Qwen4 was trained with does
        not normalise characters either."""
        from tokenizers import Tokenizer
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None:
            return None
        state = json.loads(backend.to_str())
        state.update(added_tokens=[], normalizer=None, post_processor=None, truncation=None, padding=None)
        return Tokenizer.from_str(json.dumps(state))

    def _encode_slowly(self, text: str, add_special_tokens: bool) -> list[int]:
        with self._lock:
            return list(self.tokenizer(text, add_special_tokens=add_special_tokens, verbose=False)["input_ids"])

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        if self._fast is None:
            return self._encode_slowly(text, add_special_tokens)
        return self._fast(text, add_special_tokens)

    def encode_prompt(self, prompt: Rendered, add_special_tokens: bool = False) -> list[int]:
        if prompt.pieces is None or self._plain is None or self._fast is None:
            return self.encode(prompt.text, add_special_tokens)
        tokens: list[list[int]] = [[]] * len(prompt.pieces)
        for tokenizer, control in ((self.tokenizer.backend_tokenizer, True), (self._plain, False)):
            places = [index for index, piece in enumerate(prompt.pieces) if piece[1] == control]
            encode = getattr(tokenizer, "encode_batch_fast", tokenizer.encode_batch)
            for index, result in zip(places, encode([prompt.pieces[index][0] for index in places],
                                                    add_special_tokens=False)):
                tokens[index] = result.ids
        return [token for part in tokens for token in part]

    def with_pictures(self, tokens: list[int], pictures: list[str]) -> tuple[list[int], list[ImageInput]]:
        """Prepares the pictures and makes room for them: the prompt has one token for each, the model wants as many as
        the picture has parts."""
        if self.eyes is None:
            return tokens, []
        marker = self.eyes.spec.image_token
        if tokens.count(marker) != len(pictures):
            raise RequestError("the messages contain the model's own marker for a picture, or its chat template left out "
                               "a picture")
        if self.max_images is not None and len(pictures) > self.max_images:
            raise RequestError(f"the request has {len(pictures)} pictures; at most {self.max_images} are allowed")
        images, expanded, done = [], [], 0
        for address in pictures:
            place = tokens.index(marker, done)
            image = self.eyes.prepare(_picture_file(address))
            expanded += tokens[done:place]
            image.start = len(expanded)
            expanded += [marker] * image.tokens
            images.append(image)
            done = place + 1
        return expanded + tokens[done:], images

    def token_text(self, token: int) -> str:
        return self.tokenizer.decode([token], skip_special_tokens=False)

    def marker_id(self, marker: str) -> int | None:
        """Id of a marker that is a single token in this vocabulary."""
        ids = self.encode(marker, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def harmony_marks(self) -> dict[int, str]:
        """The tokens that structure GPT-OSS's output, and what stands for them in the text given to the parser."""
        ids = {self.marker_id(name): mark for name, mark in HARMONY_MARKS.items()}
        return {token: mark for token, mark in ids.items() if token is not None}

    def output_marks(self) -> dict[int, str]:
        """The markers around thoughts and tool calls, where the vocabulary has them as control tokens. Those have no
        text of their own, so something has to stand for them in what the parser gets."""
        ids = {self.marker_id(name): mark for name, mark in OUTPUT_MARKS.items()}
        return {token: mark for token, mark in ids.items()
                if token is not None and self.tokenizer.decode([token], skip_special_tokens=True) == ""}

    def render(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
               add_generation_prompt: bool = True, continue_final_message: bool = False,
               chat_template: str | None = None, options: dict[str, Any] | None = None) -> Rendered:
        if self.tokenizer.chat_template is None and chat_template is None:
            raise RequestError("this model has no chat template; start the server with --chat-template or use "
                               "/v1/completions")
        if continue_final_message and add_generation_prompt:
            raise RequestError("continue_final_message and add_generation_prompt exclude each other")
        template = str(chat_template or self.tokenizer.chat_template)
        messages = [_message(m) for m in messages]
        if self.qwen4 and chat_template is None:
            messages = qwen4.in_order_of_calls(messages)
        pictures = [part["url"] for message in messages for part in message["content"] if part["type"] == "image"]
        if pictures and self.eyes is None:
            raise RequestError("this server handles text only")
        if self.qwen4 and chat_template is None:
            pieces = qwen4.write_prompt(messages, tools, options or {}, self.template_defaults, add_generation_prompt,
                                        continue_final_message)
            text = "".join(piece[0] for piece in pieces)
            return Rendered(text, thinking_state(text), pieces, pictures)
        for message in messages:
            if any(part["type"] == "image" for part in message["content"]):
                message["content"] = [{"type": "image"} if part["type"] == "image" else part
                                      for part in message["content"]]
            else:
                message["content"] = "\n".join(part["text"] for part in message["content"])
        if self.harmony:
            messages, tools = _for_harmony(messages), _described(tools)
        for message in messages:
            # OpenAI's newer name for the system role. Most templates have never heard of it.
            if message["role"] == "developer" and "developer" not in template:
                message["role"] = "system"
        kwargs = {**self.template_defaults, **(options or {})}
        for reserved in ("tokenize", "conversation", "tools", "chat_template", "add_generation_prompt",
                         "continue_final_message", "return_dict", "return_tensors"):
            kwargs.pop(reserved, None)
        try:
            text = self.tokenizer.apply_chat_template(messages, tools=tools or None, chat_template=chat_template,
                                                      tokenize=False, add_generation_prompt=add_generation_prompt,
                                                      continue_final_message=continue_final_message, **kwargs)
        except RequestError:
            raise
        except Exception as error:  # noqa: BLE001 - templates raise whatever they like for bad conversations
            raise RequestError(f"the chat template rejected the messages: {error}") from error
        return Rendered(text, harmony_state(text) if self.harmony else thinking_state(text), pictures=pictures)


def _for_harmony(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """GPT-OSS's template takes one tool call per message, followed by its result, and either thoughts or a remark."""
    results = {m["tool_call_id"]: m for m in messages if m["role"] == "tool" and m.get("tool_call_id")}
    ordered, placed = [], set()
    for message in messages:
        if message.get("reasoning_content"):
            message["thinking"] = message["reasoning_content"]  # its name in older versions of the template
        calls = message.get("tool_calls") or ()
        if message["role"] == "tool" and message.get("tool_call_id") in placed:
            continue
        if not calls:
            message.pop("tool_calls", None)
            ordered.append(message)
            continue
        if message["content"] and message.get("reasoning_content"):
            both = f"{message['reasoning_content']}\n\n{message['content']}"
            message.update(content="", reasoning_content=both, reasoning=both, thinking=both)
        for index, call in enumerate(calls):
            thoughts = {} if index == 0 else {"content": "", "reasoning_content": None, "reasoning": None,
                                              "thinking": None}
            ordered.append({**message, **thoughts, "tool_calls": [call]})
            if len(calls) > 1 and call.get("id") in results:
                ordered.append(results[call["id"]])
                placed.add(call["id"])
    return ordered


def _described(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """The same template cannot do without a description."""
    return tools and [{**tool, "function": {"description": "", **tool["function"]}} for tool in tools]


def _message(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role not in _ROLES:
        raise RequestError(f"unknown message role {role!r}")
    result = {key: value for key, value in message.items() if value is not None}
    result["content"] = _content(message.get("content"))
    if role == "assistant" and any(part["type"] == "image" for part in result["content"]):
        raise RequestError("an assistant message cannot contain pictures")
    if "reasoning" in result and "reasoning_content" not in result:
        result["reasoning_content"] = result["reasoning"]
    if result.get("tool_calls"):
        if not isinstance(result["tool_calls"], list):
            raise RequestError("tool_calls of a message must be a list")
        result["tool_calls"] = [_tool_call(call) for call in result["tool_calls"]]
    return result


def _content(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        raise RequestError("message content must be a string or a list of parts")
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
            parts.append({"type": "text", "text": str(part.get("text", ""))})
        elif isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
            address = part.get("image_url")
            address = address.get("url") if isinstance(address, dict) else address
            if not isinstance(address, str):
                raise RequestError("an image_url needs a url")
            parts.append({"type": "image", "url": address})
        else:
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            raise RequestError(f"content of type {kind!r} is not supported")
    return parts


def _picture_file(address: str) -> bytes:
    """The file inside of a data: address. Nothing is fetched: a server that opens the addresses it is given can be used
    to look around in its own network."""
    head, comma, data = address.partition(",")
    if not head.startswith("data:image/") or not head.endswith(";base64") or not comma:
        raise RequestError("a picture has to be sent as data:image/...;base64,...; this server does not fetch addresses")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise RequestError("a picture is not valid base64") from error


def _tool_call(call: Any) -> dict[str, Any]:
    """Templates expect the arguments as an object, clients send them back as the string they received."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise RequestError("every tool call in the conversation needs a function with a name")
    function = dict(function)
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            function["arguments"] = json.loads(arguments) if arguments.strip() else {}
        except ValueError as error:
            raise RequestError("tool call arguments in the conversation are not valid JSON") from error
    return {**call, "function": function}

"""From token ids back to text, one token at a time."""
from __future__ import annotations


class IncrementalDetokenizer:
    """Emits text as soon as it is final.

    A token may hold half a character, and some tokenizers decide about a leading space by looking at the previous
    token. So the text of a short window is decoded twice, without and with the new tokens, and the difference is
    released once it does not end inside a character.
    """

    PROMPT_CONTEXT = 6

    def __init__(self, tokenizer, prompt_ids: list[int], skip_special_tokens: bool = True):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            self._decode = lambda ids: backend.decode(ids, skip_special_tokens=skip_special_tokens)
        else:
            self._decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        self._ids = list(prompt_ids[-self.PROMPT_CONTEXT:])
        self._start = 0
        self._read = len(self._ids)

    def push(self, token: int) -> str:
        self._ids.append(token)
        return self._advance(final=False)

    def mark(self, token: int, mark: str) -> str:
        """Takes a token that stands for ``mark`` instead of text. What came before it is complete."""
        text = self._advance(final=True)
        self._ids.append(token)
        self._start = self._read = len(self._ids)
        return text + mark

    def flush(self) -> str:
        """What is left at the end, normally nothing. An unfinished character shows up as U+FFFD."""
        return self._advance(final=True)

    def _advance(self, final: bool) -> str:
        if self._read == len(self._ids):
            return ""
        known = self._decode(self._ids[self._start:self._read])
        text = self._decode(self._ids[self._start:])
        if text.endswith("\ufffd") and not final:
            # A genuine U+FFFD from the model must not hold the stream back forever.
            if len(self._ids) - self._read < 8:
                return ""
        self._start, self._read = self._read, len(self._ids)
        if self._start > 256:  # keep long generations cheap
            self._ids = self._ids[self._start:]
            self._read -= self._start
            self._start = 0
        return text[len(known):] if text.startswith(known) else text[_common(known, text):]


def _common(a: str, b: str) -> int:
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


def held_back(text: str, markers: tuple[str, ...]) -> int:
    """Length of the longest end of ``text`` that could be the beginning of one of the markers."""
    longest = 0
    for marker in markers:
        for size in range(min(len(marker) - 1, len(text)), longest, -1):
            if marker.startswith(text[len(text) - size:]):
                longest = size
                break
    return longest


class StopChecker:
    """Cuts the text at the first stop string, without ever releasing a part of one."""

    def __init__(self, stops: tuple[str, ...], include: bool):
        self.stops, self.include = stops, include
        self._buffer = ""

    def push(self, text: str) -> tuple[str, bool]:
        """Returns the text that may be released and whether a stop string was found."""
        if not self.stops:
            return text, False
        self._buffer += text
        hits = [(position, stop) for stop in self.stops if (position := self._buffer.find(stop)) >= 0]
        if hits:
            position, stop = min(hits, key=lambda hit: (hit[0], -len(hit[1])))
            released = self._buffer[:position + (len(stop) if self.include else 0)]
            self._buffer = ""
            return released, True
        keep = held_back(self._buffer, self.stops)
        released = self._buffer[:len(self._buffer) - keep]
        self._buffer = self._buffer[len(self._buffer) - keep:]
        return released, False

    def flush(self) -> str:
        rest, self._buffer = self._buffer, ""
        return rest

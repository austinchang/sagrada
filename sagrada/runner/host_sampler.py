"""Sampling on the host for requests whose logits need per-request processing.

Penalties, logit bias, constrained output and logprobs depend on data of varying size. Doing them on the card would
mean new graph shapes for every request, so these rows are copied to the host instead and share the device sampler's
final step. The state of each request (token history, grammar position) lives here, next to the logits.
"""
from __future__ import annotations

import torch

from sagrada.core.modes import choose_mode, uniform
from sagrada.core.plan import HostRequest, TokenLogprobs
from sagrada.guides import GuideCompiler
from sagrada.runner.sampling import sample_tokens


class ContradictionError(RuntimeError):
    """What the request asks for excludes every token."""


class _State:

    def __init__(self, request: HostRequest, vocab_size: int):
        self.request = request
        params = request.params
        self.num_outputs = 0
        self.seen = torch.zeros(vocab_size, dtype=torch.bool)
        self.counts = torch.zeros(vocab_size, dtype=torch.float32)
        prompt = torch.from_numpy(request.prompt_ids).long()
        self.seen[prompt[prompt < vocab_size]] = True
        stop = set(params.stop_token_ids) | (set() if params.ignore_eos else set(request.eos_token_ids))
        self.stop_ids = torch.tensor(sorted(t for t in stop if 0 <= t < vocab_size), dtype=torch.long)
        bias = {t: v for t, v in params.logit_bias.items() if 0 <= t < vocab_size}
        self.bias_ids = torch.tensor(list(bias), dtype=torch.long)
        self.bias_values = torch.tensor(list(bias.values()), dtype=torch.float32)
        self.matcher = None
        # What the guide does with the next token: "active", "waiting" for the end of the reasoning block, or
        # "optional", when the model may still open such a block with its first token.
        state = params.think[0] if params.think else "closed"
        self.guide = {"open": "waiting", "undecided": "optional"}.get(state, "active")
        self._last: tuple[int, ...] = ()

    def record(self, token: int) -> None:
        self.num_outputs += 1
        self.seen[token] = True
        self.counts[token] += 1

    def follow(self, token: int) -> bool:
        """Advances the constraint; returns False if the token violates it."""
        if self.matcher is None:
            return True
        if self.guide != "active":
            _, start, end = self.request.params.think
            if self.guide == "waiting":
                self._last = (*self._last, token)[-len(end):]
                if self._last == end:
                    self.guide = "active"
                return True
            if token == start:
                self.guide = "waiting"
                return True
            self.guide = "active"
        return self.matcher.accept_token(token)

    @property
    def guide_done(self) -> bool:
        return self.matcher is not None and self.guide == "active" and self.matcher.is_terminated()


class HostSampler:

    def __init__(self, tokenizer_path: str, trust_remote_code: bool, vocab_size: int):
        self.vocab_size = vocab_size
        self.guides = GuideCompiler(tokenizer_path, trust_remote_code, vocab_size)
        self._states: dict[str, _State] = {}

    def register(self, request: HostRequest) -> None:
        state = _State(request, self.vocab_size)
        if request.params.guide is not None:
            state.matcher = self.guides.matcher(request.params.guide, state.stop_ids.tolist())
        for token in request.output_ids.tolist():
            state.record(token)
            state.follow(token)
        self._states[request.request_id] = state

    def release(self, request_id: str) -> None:
        self._states.pop(request_id, None)

    def sample(self, request_id: str, logits: torch.Tensor) -> tuple[int, TokenLogprobs | None, bool]:
        """Samples from one row of raw logits ([vocab], fp32, on the host).

        Returns the token, its logprobs if requested, and whether the constraint is complete.
        """
        state = self._states[request_id]
        params = state.request.params
        if not torch.isfinite(logits.max()):
            return -1, None, False
        scores = logits.clone()

        if state.matcher is not None and state.guide != "waiting":
            self._apply_guide(state, scores)
        if len(state.bias_ids):
            scores[state.bias_ids] += state.bias_values
        if params.repetition_penalty != 1.0:
            penalised = torch.where(scores > 0, scores / params.repetition_penalty, scores * params.repetition_penalty)
            scores = torch.where(state.seen, penalised, scores)
        if params.frequency_penalty or params.presence_penalty:
            scores = scores - params.frequency_penalty * state.counts - params.presence_penalty * (state.counts > 0)
        if state.num_outputs < params.min_tokens and len(state.stop_ids):
            stops = scores[state.stop_ids].clone()
            scores[state.stop_ids] = float("-inf")
            if state.matcher is not None and not torch.isfinite(scores.max()):
                scores[state.stop_ids] = stops  # the output is complete; min_tokens cannot add anything to it
        if not torch.isfinite(scores.max()):
            raise ContradictionError("the constraints of this request together allow no token")

        floats = torch.tensor([[params.temperature, params.top_p, params.min_p,
                                uniform(state.request.seed, state.num_outputs)]], dtype=torch.float32)
        mode = choose_mode(params.temperature, params.top_k, params.top_p, params.min_p)
        token = int(sample_tokens(scores.unsqueeze(0), floats, torch.tensor([params.top_k]), mode))
        state.record(token)

        if not state.follow(token):
            raise RuntimeError(f"token {token} violates the constraint")
        return token, self._logprobs(logits, token, params.logprobs), state.guide_done

    def _apply_guide(self, state: _State, scores: torch.Tensor) -> None:
        import xgrammar

        bitmask = xgrammar.allocate_token_bitmask(1, self.vocab_size)
        if state.matcher.fill_next_token_bitmask(bitmask):
            opening = state.request.params.think[1] if state.guide == "optional" else None
            kept = scores[opening].clone() if opening is not None else None
            xgrammar.apply_token_bitmask_inplace(scores.unsqueeze(0), bitmask, backend="cpu")
            if kept is not None:
                scores[opening] = kept

    @staticmethod
    def _logprobs(logits: torch.Tensor, token: int, count: int | None) -> TokenLogprobs | None:
        """Log-probabilities of the unmodified model distribution."""
        if count is None:
            return None
        logprobs = torch.log_softmax(logits, dim=-1)
        top = []
        if count:
            values, ids = torch.topk(logprobs, count)
            top = list(zip(ids.tolist(), values.tolist()))
        return TokenLogprobs(token, float(logprobs[token]), top)

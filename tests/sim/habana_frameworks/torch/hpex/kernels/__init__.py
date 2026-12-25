import enum
import math

import torch

# The tests lower these limits to provoke the defects with small tensors.
BIAS_PLANE_LIMIT = 2**31
POWER_OF_TWO_MIN = 65536


class RotaryPosEmbeddingMode(enum.Enum):
    BLOCKWISE = 0
    PAIRWISE = 1


def apply_rotary_pos_emb(data, cos, sin, position_ids, offset, mode):
    assert position_ids is None and offset == 0 and mode is RotaryPosEmbeddingMode.BLOCKWISE
    if data.dim() != 3 or cos.shape != (data.shape[0], 1, data.shape[2]) or sin.shape != cos.shape:
        raise RuntimeError(f"rotary: unexpected shapes {tuple(data.shape)}, {tuple(cos.shape)}")
    first, second = data.chunk(2, dim=-1)
    return data * cos + torch.cat((-second, first), dim=-1) * sin


class FusedSDPA(torch.autograd.Function):

    @staticmethod
    def forward(ctx, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                softmax_mode="None", recompute=None, valid_sequence_lengths=None, sequence_padding_type="left",
                skip_attn_mask_check=False, skip_softmax=False, window=(-1, -1), sinks=None):
        if skip_attn_mask_check or skip_softmax or tuple(window) != (-1, -1):
            raise RuntimeError("sdpa: the engine does not use these arguments")
        if softmax_mode not in ("fast", "fp32"):
            raise RuntimeError(f"unknown softmax mode {softmax_mode!r}")
        if query.shape[1] % key.shape[1] or key.shape != value.shape:
            raise RuntimeError("sdpa: incompatible head counts")
        if is_causal and attn_mask is not None:
            raise RuntimeError("sdpa: is_causal together with a mask is not supported")
        repeats = query.shape[1] // key.shape[1]
        k = key.repeat_interleave(repeats, dim=1).float()
        v = value.repeat_interleave(repeats, dim=1).float()
        score = torch.matmul(query.float(), k.permute(0, 1, 3, 2)) * (scale or query.shape[-1]**-0.5)
        queries, keys = score.shape[-2:]
        if attn_mask is not None:
            if attn_mask.dtype != query.dtype or attn_mask.shape != (query.shape[0], 1, queries, keys):
                raise RuntimeError(f"sdpa: unexpected mask {attn_mask.dtype} {tuple(attn_mask.shape)}")
            if queries * keys * attn_mask.element_size() >= BIAS_PLANE_LIMIT:
                return torch.full_like(query, math.nan)
            if keys >= POWER_OF_TWO_MIN and keys & (keys - 1) == 0:
                return torch.full_like(query, math.nan)
            score = score + attn_mask.float()
        else:
            if not is_causal or valid_sequence_lengths is None or sequence_padding_type != "right":
                raise RuntimeError("sdpa without a mask must be causal with right-padded lengths")
            columns = torch.arange(keys, dtype=torch.int32, device=query.device)
            visible = (columns.view(1, -1) <= columns.view(-1, 1)).view(1, 1, keys, keys)
            inside = columns.view(1, 1, 1, -1) < valid_sequence_lengths.view(-1, 1, 1, 1)
            score = score.masked_fill(~(visible & inside), -math.inf)
        if sinks is not None:
            if sinks.dim() != 1 or sinks.shape[0] != query.shape[1] or sinks.device != query.device:
                raise RuntimeError(f"sdpa: unexpected sinks {tuple(sinks.shape)} on {sinks.device}")
            sink = sinks.float().view(1, -1, 1, 1).expand(*score.shape[:-1], 1)
            share = torch.softmax(torch.cat((score, sink), dim=-1), dim=-1)[..., :-1]
            return torch.matmul(share, v).to(query.dtype)
        return torch.matmul(torch.softmax(score, dim=-1), v).to(query.dtype)

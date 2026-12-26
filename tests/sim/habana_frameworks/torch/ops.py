"""The ``torch.ops.hpu`` operators the engine uses, written with ordinary tensor operations."""
import math

import torch
import torch.nn.functional as F

_FP8 = torch.float8_e4m3fn
_library = torch.library.Library("hpu", "DEF")


def _operator(schema: str):
    def register(fn):
        _library.define(schema)
        _library.impl(schema.split("(")[0], fn, "CompositeImplicitAutograd")
        return fn
    return register


@_operator("block_softmax_adjustment(Tensor block_max, Tensor block_sum, Tensor groups, int batch_size, "
           "int[] out_shape) -> Tensor")
def _block_softmax_adjustment(block_max, block_sum, groups, batch_size, out_shape):
    if block_max.dim() != 5 or list(block_max.shape) != list(out_shape):
        raise RuntimeError(f"block_softmax_adjustment expects 5-D input, got {tuple(block_max.shape)}")
    if block_max.dtype != block_sum.dtype:
        raise RuntimeError("block_softmax_adjustment expects one dtype")
    if groups.dtype != torch.int64:
        raise RuntimeError(f"block_softmax_adjustment expects int64 groups, got {groups.dtype}")
    groups = groups.to(torch.int32)
    lanes = torch.arange(batch_size, dtype=torch.int32, device=groups.device)
    member = groups.view(-1, 1) == lanes.view(1, -1)  # padding is -1 and matches nothing
    flat_max, flat_sum = block_max.flatten(1), block_sum.flatten(1)
    spread = flat_max.unsqueeze(1).masked_fill(~member.unsqueeze(-1), -math.inf)
    group_max = spread.amax(0).index_select(0, groups.clamp_min(0))
    weight = torch.exp(flat_max - group_max)
    total = torch.matmul(member.to(weight.dtype).t(), weight * flat_sum).index_select(0, groups.clamp_min(0))
    return (weight / total).view(out_shape)


@_operator("cast_to_fp8_v2(Tensor input, Tensor? scale, bool stochastic, bool is_amax, ScalarType dtype) "
           "-> (Tensor, Tensor)")
def _cast_to_fp8_v2(data, scale, stochastic, is_amax, dtype):
    assert dtype == _FP8 and not stochastic
    if scale is not None and scale.dtype != data.dtype:
        raise RuntimeError(f"cast_to_fp8_v2: data is {data.dtype}, scale is {scale.dtype}")
    wide = data.float()
    return (wide * scale if scale is not None else wide).to(_FP8), data


@_operator("cast_from_fp8(Tensor input, Tensor? scale, ScalarType out_dtype) -> Tensor")
def _cast_from_fp8(data, scale, out_dtype):
    if data.dtype != _FP8:
        raise RuntimeError(f"cast_from_fp8: data is {data.dtype}")
    wide = data.float()
    return (wide if scale is None else wide * scale).to(out_dtype)


@_operator("fp8_gemm_v2(Tensor A, bool trans_A, Tensor B, bool trans_B, Tensor? D, ScalarType out_dtype, "
           "Tensor? A_scale_inv, Tensor? B_scale_inv, Tensor? bias, bool accumulate) -> Tensor")
def _fp8_gemm_v2(A, trans_A, B, trans_B, D, out_dtype, A_scale_inv, B_scale_inv, bias, accumulate):
    if A.dtype != _FP8 or B.dtype != _FP8 or trans_A or not trans_B:
        raise RuntimeError("fp8_gemm_v2: unexpected operands")
    if B_scale_inv is None and A_scale_inv is None:
        return torch.matmul(A.float(), B.float().transpose(-1, -2)).to(out_dtype)
    if B_scale_inv.shape != (B.shape[0],):
        raise RuntimeError(f"fp8_gemm_v2: weight scale has shape {tuple(B_scale_inv.shape)}")
    return torch.matmul(A.float() * A_scale_inv, (B.float() * B_scale_inv.view(-1, 1)).t()).to(out_dtype)


def _experts(x, ids, weights, w12, w3, activation, first, last):
    if ids.dtype != torch.int64 or weights.dtype != torch.bfloat16:
        raise RuntimeError(f"mixture_of_experts: unexpected dtypes {ids.dtype}, {weights.dtype}")
    if last - first + 1 != len(w12) or len(w12) != len(w3):
        raise RuntimeError("mixture_of_experts: the expert range does not match the weights")
    act = {"silu": F.silu, "gelu": F.gelu, "relu": F.relu}[activation]
    ids, out = ids.to(torch.int32), torch.zeros_like(x)
    for index in range(len(w12)):
        share = torch.where(ids == first + index, weights.float(), 0.0).sum(-1, keepdim=True)
        gate, up = torch.matmul(x, w12[index].t()).chunk(2, dim=-1)
        out = out + torch.matmul(act(gate) * up, w3[index].t()) * share
    return out


@_operator("mixture_of_experts(Tensor hidden_states, Tensor expert_routing_table, Tensor router_weights, "
           "Tensor[] w12, Tensor[] w3, bool permuted_weights, str activation, int experts_min, int experts_max) "
           "-> Tensor")
def _mixture_of_experts(hidden_states, expert_routing_table, router_weights, w12, w3, permuted_weights, activation,
                        experts_min, experts_max):
    assert permuted_weights
    return _experts(hidden_states.float(), expert_routing_table, router_weights, [w.float() for w in w12],
                    [w.float() for w in w3], activation, experts_min, experts_max).to(hidden_states.dtype)


@_operator("mixture_of_experts.fp8_fused_weights_dynamic(Tensor hidden_states, Tensor expert_routing_table, "
           "Tensor router_weights, Tensor[] w12, Tensor[] w3, Tensor d_scale_hidden_states, Tensor[] d_scale_w12, "
           "Tensor[] d_scale_w3, bool permuted_weights, str activation, int experts_min, int experts_max) -> Tensor")
def _fp8_moe(hidden_states, expert_routing_table, router_weights, w12, w3, d_scale_hidden_states, d_scale_w12,
             d_scale_w3, permuted_weights, activation, experts_min, experts_max):
    assert hidden_states.dtype == _FP8 and permuted_weights
    wide12 = [w.float() * s.view(-1, 1) for w, s in zip(w12, d_scale_w12)]
    wide3 = [w.float() * s.view(-1, 1) for w, s in zip(w3, d_scale_w3)]
    return _experts(hidden_states.float() * d_scale_hidden_states, expert_routing_table, router_weights, wide12,
                    wide3, activation, experts_min, experts_max).to(router_weights.dtype)


def _swiglu_experts(x, ids, weights, w12, w3, w12_bias, w3_bias, first, last, alpha=1.702, limit=7.0):
    """GPT-OSS's experts: gate and data rows alternate."""
    if last - first + 1 != len(w12) or {len(w12)} != {len(w3), len(w12_bias), len(w3_bias)}:
        raise RuntimeError("mixture_of_experts: the expert range does not match the weights")
    ids, out = ids.to(torch.int32), torch.zeros_like(x)
    for index in range(len(w12)):
        share = torch.where(ids == first + index, weights.float(), 0.0).sum(-1, keepdim=True)
        inner = torch.matmul(x, w12[index].t()) + w12_bias[index].float()
        gate = inner[..., 0::2].clamp(max=limit)
        inner = (inner[..., 1::2].clamp(-limit, limit) + 1) * gate * torch.sigmoid(gate * alpha)
        out = out + (torch.matmul(inner, w3[index].t()) + w3_bias[index].float()) * share
    return out


@_operator("mixture_of_experts.bias_fused_weights(Tensor hidden_states, Tensor expert_routing_table, "
           "Tensor router_weights, Tensor[] w12, Tensor[] w3, Tensor[] w12_bias, Tensor[] w3_bias, "
           "bool permuted_weights, int experts_min, int experts_max) -> Tensor")
def _bias_moe(hidden_states, expert_routing_table, router_weights, w12, w3, w12_bias, w3_bias, permuted_weights,
              experts_min, experts_max):
    if expert_routing_table.dtype != torch.int64 or router_weights.dtype != torch.bfloat16 or not permuted_weights:
        raise RuntimeError(f"bias_fused_weights: unexpected {expert_routing_table.dtype}, {router_weights.dtype}")
    return _swiglu_experts(hidden_states.float(), expert_routing_table, router_weights, [w.float() for w in w12],
                           [w.float() for w in w3], w12_bias, w3_bias, experts_min, experts_max).to(hidden_states.dtype)


@_operator("mixture_of_experts.bias_mxfp4_fused_weights(Tensor hidden_states, Tensor expert_routing_table, "
           "Tensor router_weights, Tensor[] w12, Tensor[] w3, Tensor[] w12_bias, Tensor[] w3_bias, "
           "Tensor[] d_scale_w12, Tensor[] d_scale_w3, *, int block_size, bool permuted_weights, int experts_min, "
           "int experts_max, bool is_fp4, int chunk_size, int total_experts, float alpha, float limit) -> Tensor")
def _bias_mxfp4_moe(hidden_states, expert_routing_table, router_weights, w12, w3, w12_bias, w3_bias, d_scale_w12,
                    d_scale_w3, *, block_size, permuted_weights, experts_min, experts_max, is_fp4, chunk_size,
                    total_experts, alpha, limit):
    if expert_routing_table.dtype != torch.int32 or not (permuted_weights and is_fp4) or block_size != 32:
        raise RuntimeError(f"bias_mxfp4_fused_weights: unexpected {expert_routing_table.dtype}, {block_size}")
    if type(hidden_states) in (torch.Tensor, torch.nn.Parameter):  # not a stand-in used while a graph is recorded
        raise RuntimeError("bias_mxfp4_fused_weights has no eager implementation")

    def widen(packed, scale):
        if packed.dtype != torch.uint8 or packed.shape != (scale.shape[0], 16 * scale.shape[1]):
            raise RuntimeError(f"bias_mxfp4_fused_weights: {packed.dtype} {tuple(packed.shape)}, {tuple(scale.shape)}")
        table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device)
        table, codes = torch.cat((table, -table)), packed.to(torch.int32)
        low, high = table.index_select(0, (codes % 16).flatten()), table.index_select(0, (codes // 16).flatten())
        wide = torch.stack((low, high), dim=-1).view(*scale.shape, 32)
        return (wide * torch.exp2(scale.float() - 127.0).unsqueeze(-1)).flatten(-2)

    return _swiglu_experts(hidden_states.float(), expert_routing_table, router_weights,
                           [widen(*pair) for pair in zip(w12, d_scale_w12)],
                           [widen(*pair) for pair in zip(w3, d_scale_w3)], w12_bias, w3_bias, experts_min, experts_max,
                           alpha, limit).to(hidden_states.dtype)

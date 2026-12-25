"""The ``hpu_backend`` compiler: functionalises a graph like the real one, then interprets it.

SAGRADA_SIM_FAULT makes it misbehave: "dropped writes" loses the updates of tensors that live outside of the graph,
"fallback:NAME" pretends that it cannot compile the operator NAME.
"""
import os

import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.backends.registry import register_backend

from ..hpu.metrics import metric_global
from .bridge_config import settings

compiled_shapes = []

# Operators that may take int64 tensors: casts, views, and the ones that accept no other index.
_INT64_CONSUMERS = {"_to_copy", "to", "view", "reshape", "unsqueeze", "squeeze", "expand", "transpose", "permute",
                    "alias", "detach", "clone", "index_copy", "index_copy_", "index_reduce", "copy_"}


def _tensors(value):
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in _tensors(item)]
    return [value] if isinstance(value, torch.Tensor) else []


def _refuse_known_traps(gm):
    """Graphs the real compiler miscompiles, runs on the host or does not build.

    Taken from comments in vllm-gaudi 0.33 (ops/causal_conv1d_pytorch.py, ops/granite_causal_conv1d.py,
    ops/hpu_gdn_pytorch.py, ops/hpu_sparse_attn_indexer.py, patches.py, v1/worker/hpu_model_runner.py), and from what
    a Gaudi 3 with software 1.24.1 said to version 0.1.0.
    """
    experts = any("mixture_of_experts" in str(node.target) for node in gm.graph.nodes)
    if experts and any(x.dim() > 5 for node in gm.graph.nodes for x in _tensors(node.meta.get("val"))):
        raise AssertionError("ndim is currently not supported for MOE")
    for node in gm.graph.nodes:
        if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
            continue
        namespace, name = node.target._schema.name.split("::")
        produced = _tensors(node.meta.get("val"))
        if name == "where" and any(not x.dtype.is_floating_point for x in produced):
            raise AssertionError(f"{node.target} selects between integer tensors")
        if name == "arange" and any(x.dtype == torch.int64 for x in produced):
            raise AssertionError(f"{node.target} counts in int64")
        if name == "transpose":
            raise AssertionError(f"{node.target} may lose its result; use a permutation")
        if namespace == "hpu" or name in _INT64_CONSUMERS:
            continue
        for source in node.all_input_nodes:
            if any(x.dtype == torch.int64 for x in _tensors(source.meta.get("val"))):
                raise AssertionError(f"{node.target} computes with int64 values from {source}")


def _refuse_fallback(gm):
    """Like the bridge with PT_HPU_USE_EAGER_FALLBACK=0."""
    kind, _, name = os.environ.get("SAGRADA_SIM_FAULT", "").partition(":")
    if kind == "fallback" and os.environ.get("PT_HPU_USE_EAGER_FALLBACK") == "0":
        found = [node.name for node in gm.graph.nodes if node.op == "call_function" and node.name.startswith(name)]
        if found:
            listed = ", ".join(f"EagerFallback(node='{node}', reason='no kernel')" for node in found)
            raise AssertionError(f"Eager fallbacks found: {{{listed}}}")


class _Interpreter(torch.fx.Interpreter):

    def call_function(self, target, args, kwargs):
        if target is torch.ops.aten.copy_.default and os.environ.get("SAGRADA_SIM_FAULT") == "dropped writes":
            return args[1]
        return super().call_function(target, args, kwargs)


def _lower(gm, example_inputs):
    _refuse_known_traps(gm)
    _refuse_fallback(gm)
    metric_global("graph_compilation").count += 1
    inputs = [node for node in gm.graph.nodes if node.op == "placeholder"]
    written = {node.args[0] for node in gm.graph.nodes if node.target is torch.ops.aten.copy_.default}
    only_read = [index for index, node in enumerate(inputs) if node not in written
                 and isinstance(node.meta.get("val"), torch.Tensor) and node.meta["val"].dtype.is_floating_point]
    compiled_shapes.append(tuple(tuple(x.shape) for x in example_inputs if isinstance(x, torch.Tensor)))
    output = next(node for node in gm.graph.nodes if node.op == "output").args[0]
    outputs = output if isinstance(output, (list, tuple)) else (output,)
    fakes = [node.meta.get("val") if isinstance(node, torch.fx.Node) else node for node in outputs]
    for node in gm.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor) and any(not isinstance(size, int) for size in value.shape):
            raise AssertionError(f"dynamic shape {tuple(value.shape)} in a graph that must be static")
        if isinstance(value, torch.Tensor) and node.op == "placeholder" and value.device.type == "cpu":
            raise AssertionError("a host tensor was passed into a device graph")

    def execute(args):
        if settings["PT_COMPILE_ONLY_MODE"]:
            # Nothing ran: in-place updates did not happen and the outputs hold garbage.
            garbage = []
            for fake in fakes:
                if not isinstance(fake, torch.Tensor):
                    garbage.append(fake)
                    continue
                value = torch.empty(tuple(fake.shape), dtype=fake.dtype, device=fake.device)
                garbage.append(value.fill_(float("nan")) if fake.dtype.is_floating_point else value.fill_(0))
            return garbage
        held = list(args)
        result = _Interpreter(gm).run(*args, enable_io_processing=False)
        if os.environ.get("PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE", "1") != "0":
            # The compiler sees one graph at a time. What this one only reads, it may use as scratch space afterwards.
            for index in only_read:
                held[index].fill_(float("nan"))
        return result

    execute._boxed_call = True
    return execute


register_backend(name="hpu_backend", compiler_fn=aot_autograd(fw_compiler=_lower, bw_compiler=_lower,
                                                              keep_inference_input_mutations=True))

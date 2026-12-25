"""The generated checkpoints must be what HuggingFace expects, and the engine must agree with it on them."""
import pytest
import torch
from helpers import params, run, tokens_of

from sagrada.config import EngineConfig
from sagrada.core.engine import Engine
from sagrada.tools.synthetic import FAMILIES, VOCAB, write_checkpoint


@pytest.mark.parametrize("family", FAMILIES)
def test_checkpoint_loads_and_agrees_with_huggingface(tmp_path, family):
    from transformers import AutoModelForCausalLM
    path = write_checkpoint(str(tmp_path / family), family)
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager",
                                                       output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    model.float()  # what was stored in MXFP4 is still in BF16
    engine = Engine(EngineConfig(model=path, device="cpu", exec_mode="eager", max_model_len=256, max_num_seqs=4,
                                 max_num_batched_tokens=128, block_size=16, num_kv_blocks=80))
    prompts = {str(n): torch.randint(3, VOCAB, (n,), generator=torch.Generator().manual_seed(n)).tolist()
               for n in (1, 16, 45, 140, 230)}
    events = run(engine, {key: (tokens, params(max_tokens=16)) for key, tokens in prompts.items()})
    seen = set()
    for key, tokens in prompts.items():
        generated = tokens_of(events[key])
        with torch.no_grad():
            logprobs = torch.log_softmax(model.eval()(torch.tensor([tokens + generated])).logits[0], -1)
        rows = logprobs[len(tokens) - 1:-1]
        assert all(float(row.max() - row[t]) < 2e-3 for row, t in zip(rows, generated))
        seen.update(generated)
    assert len(seen) > 20, "the model repeats itself too much to be a useful check"

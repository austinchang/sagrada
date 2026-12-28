[繁體中文](../qwen4-gaudi3.md) | English

# Qwen4-35B-A3B-FP8 on one Gaudi 3

Measured on 2026-12-26 with one HL-338 (128 GB), driver 1.24.1, FP8 weights, a 128K context, at most 16 concurrent requests, and text only. The computation mixes FP8, BF16 and a small amount of FP32.

## Results

Load test with 1,024 input tokens and 256 output tokens.

| Concurrent requests | rc2 (32K) | Now (128K) | Per token | Time to first token (median) |
|---|---|---|---|---|
| 1 | 32.8 tok/s | **68.9** | 14.0 ms | 0.16 s |
| 4 | 55.6 | **170.0** | 21.9 ms | 0.43 s |
| 8 | 68.8 | **229.1** | 32.6 ms | 0.61 s |
| 16 | 188.2 | **252.5** | 60.0 ms | 0.95 s |

| Check | Result |
|---|---|
| Finding a phrase in a long text | 32K 4/4, 128K 4/4 |
| Load test with 128 requests | 0 failed |
| Short answers | 7/8 |
| Coding, tool calls, multi-turn chat, long Chinese text | Normal |
| 12 users asking multiplications at the same time | 24/24 |
| `doctor` | 35 passed, 5 warnings, 0 failed |
| Startup time | About 14–15 minutes |

## What was fixed

"This change" means 0.2.0rc3.post1.

| Problem | Cause | Fix | Effect | Source |
|---|---|---|---|---|
| Slow with few users | Every step computed all 256 experts, and the old way of selecting only the chosen experts was even slower | Select only the chosen experts, rewritten as row × transposed matrix in BF16 | 0.83 → 0.06 ms per layer (1 token) | This change |
| DeltaNet slow | The innermost dimension of the convolution state held only 3–4 numbers, which leaves the vector engine mostly empty | Put the channels in the last dimension | 0.94 → 0.37 ms per layer (batch 16) | This change |
| Not enough memory at 128K | Prefill chunks were too large | The longer the context, the smaller the chunk | 128K starts | rc3 |
| Ties in expert scores | BF16 is not precise enough | Use FP32 | Not measured separately | rc3 |

Whole decode step (ms):

| Batch | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| Original rc3 | 41.33 | 44.14 | 46.61 | 44.16 | 61.65 | 73.63 |
| After the change | 13.98 | 17.71 | 21.64 | 31.57 | 51.53 | 58.77 |

### Where the code changed

Only 2 files, +33/−10 lines in total.

| File | Place | Before | After |
|---|---|---|---|
| `sagrada/backend/hpu_kernels.py` | New `HpuKernels.moe_by_token` | Used the generic version: matrix × column | Gaudi version: row × transposed matrix, data in BF16 |
| `sagrada/model/layers.py` | `MoE.FEW` | `0.0`, always compute all experts | `0.5`, select only the chosen experts when they are at most half of the total |
| `sagrada/model/layers.py` | `DeltaNet.conv_shape` | (channels, 3) | (3, channels) |
| `sagrada/model/layers.py` | `DeltaNet.prefill` | Transposed once each when reading and writing the convolution state | No transpose; concatenated directly |
| `sagrada/model/layers.py` | `DeltaNet.decode` | Summed over the last dimension (4 numbers) | Sums over the time dimension, so the vector engine works along the channels |

**The steps of `moe_by_token`:**

1. Use `index_select` to fetch only the 8 experts chosen by each token, and convert the FP8 weights to BF16.
2. Join the 8 experts of one token into one large matrix, and compute gate and up in a single multiplication.
3. Multiply the FP8 scales back in, apply the activation, then multiply by down.
4. Sum by expert weight in FP32, and convert back to the original type at the end.

**What `FEW = 0.5` means:** there are 256 experts and each token chooses 8, so a step of up to 16 tokens (16 × 8 = 128) takes the new path, and anything larger uses the original fused operation. At 32 tokens the new path is still faster, but it needs twice the working memory, so the limit stays at 0.5.

**Neither change alters the model's algorithm**, only how it is computed and how the data is laid out. The relative error of the new `moe_by_token` is at most 0.0002; the self-check limit is 0.02.

### Timing of each part

MoE on its own (ms per layer):

| Tokens | 1 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| Old, chosen experts only | 0.338 | 2.041 | 3.326 | 2.865 | – | 5.152 |
| **New, chosen experts only** | **0.063** | **0.322** | **0.519** | **0.641** | 1.450 | 1.271 |
| Fused operation (all experts) | 0.828 | 0.804 | 0.982 | 1.313 | 1.884 | 2.419 |

DeltaNet mixer on its own (ms per layer):

| Batch | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| Old layout | 0.129 | 0.232 | 0.553 | 0.936 |
| **New layout** | **0.080** | **0.121** | **0.220** | **0.366** |

**Tried, but not useful:**

- Computing the chosen experts entirely in FP8: faster at 16 tokens, but the error is about 0.044, above the self-check limit of 0.02.
- Slicing attention: saves memory, but 128K prefill goes from 35.57 to 38.29 seconds.

About the vector engine: [Gaudi TPC Programming Model](https://docs.habana.ai/en/latest/TPC/TPC_User_Guide/TPC_Programming_Model.html)

## Settings

The parts of `deploy/.env` that differ from the defaults. Find `MODULES` with `./sagradactl cards`; `BASE_IMAGE` must match the driver version:

```ini
MODULES=7
MODEL_ROOT=/data/models
MODEL=Qwen4-35B-A3B-FP8
SERVED_NAME=qwen4-35b-a3b
MAX_MODEL_LEN=131072
MAX_NUM_SEQS=16
EXTRA_ARGS=--language-model-only
BASE_IMAGE=intel/gaudi-pytorch-installer:1.24.1-482-ptfork-2.11.0-ubuntu24.04
```

Start with `MAX_MODEL_LEN=32768`, and change it to 131072 once that works. The steps are in [rc-test.md](../rc-test.md) (in Chinese).

## Known issues

- Of 6 questions compared with reference answers from FP32 on a CPU, 3 differ within the first 16 tokens. For one of them, with a 700-token prompt, generating token by token and recomputing the whole sequence give different results. The cause has not been found.
- `doctor`: 35 passed, 5 warnings, 0 failed. The warnings are `prompt_attention` with attention sinks exceeding the error limit (2), and `operators` that could not be checked (3).
- 5 unit tests fail: `test_a_constraint_that_never_gets_ready_fails_alone[2]` and the `gpt-oss` comparison with HuggingFace also fail in 0.2.0rc3; two `test_on_a_simulated_card` tests need the simulated device to be built first; `test_vllm_metrics` passes only some of the time, as it does in 0.2.0rc3.
- Not tested yet: several cards, image input, long-term stability.
- `MoE.FEW = 0.5` was measured only for this model on a single card. Measure again for another model or number of cards.

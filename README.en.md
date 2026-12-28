[繁體中文](README.md) | English

# Sagrada: an independent inference engine for Gaudi 3

Sagrada does the same job as vLLM: it turns a HuggingFace model into an OpenAI-compatible API that serves many users at once. The difference is that it is written from scratch and only for Intel Gaudi 3. The whole engine is about 9,700 lines of Python, small enough for one person to read and change. It is named after Gaudí's Sagrada Família.

> **Current status (0.2.0rc3.post1, pre-release)**
> This is a test version, not a stable release. **Qwen4-35B-A3B-FP8 has run on one real Gaudi 3 with a 128K context** (text only): with 1, 4, 8 and 16 concurrent requests it generated 69, 170, 229 and 252 tokens/s. The method, the numbers and the known issues are in [docs/en/qwen4-gaudi3.md](docs/en/qwen4-gaudi3.md). Version 0.1.0 also ran Qwen3.8-27B-FP8.
> GPT-OSS, GLM-5, image input and multi-card serving have only been checked on a CPU and on the simulated device. **They have not yet run on a real Gaudi 3.**
> For that reason, always run `sagradactl doctor` before your first deployment. It checks everything that needs checking on your own cards in one go. What has been verified is listed in [docs/verification.md](docs/verification.md).

The engine is original work and contains no code copied from vLLM. Knowledge of the Gaudi platform (how to call the fused operations, which patterns give wrong results) comes mainly from reading Intel's [vllm-gaudi](https://github.com/vllm-project/vllm-gaudi). Each point is listed with its source in [docs/architecture.md](docs/architecture.md#從-intel-的-vllm-學到什麼).

The operations guide and the Qwen4 report are available in English. The other documents under `docs/` and the labels in the figures are currently in Traditional Chinese.

![A request passes through three layers of processes](docs/img/overview.svg)

| What you want to do | Where to look |
| --- | --- |
| Get the service running | "Deployment" below |
| Understand how it works | [docs/architecture.md](docs/architecture.md) |
| Tune settings, monitor, troubleshoot | [docs/en/operations.md](docs/en/operations.md) |
| See what has and has not been verified | [docs/verification.md](docs/verification.md) |

## Deployment

### Requirements

| Item | Requirement |
| --- | --- |
| Cards | Gaudi 3; use 1, 2, 4 or 8 at a time |
| Driver | 1.24.3. Versions 1.23.0 to 1.24.2 may also work, but were only tested on a CPU with the matching PyTorch |
| Host | Docker with compose v2, the habana container runtime, `hl-smi` and `curl`; the current user must be able to run `docker` |
| Network | Building the image needs access to the base image registry and PyPI; running it does not |
| Model | A local HuggingFace directory in safetensors format |

### Steps

1. **Put it on the host**, anywhere you like, for example your home directory:

   ```bash
   tar xzf sagrada-0.2.0rc3.post1.tar.gz        # if you have the zip: python3 -m zipfile -e sagrada-0.2.0rc3.post1.zip .
   cd sagrada-0.2.0rc3.post1/deploy
   chmod +x sagradactl
   ```

2. **Find a free card.** Note the module column, not the index. The last line is the `BASE_IMAGE` for this driver; note that too:

   ```bash
   ./sagradactl cards
   ```

3. **Fill in the settings.** At minimum, change `MODULES`, `MODEL_ROOT`, `MODEL`, `SERVED_NAME` and `PORT`. If your driver is not 1.24.3, change `BASE_IMAGE` as well:

   ```bash
   cp .env.example .env
   vi .env
   ```

4. **Check and build.** `check` changes nothing, and it stops right away if another container is using the cards:

   ```bash
   ./sagradactl check
   ./sagradactl build
   ```

5. **Verify on the hardware.** Start with a quick look at the versions and fused operations, then do the full run. The full run uses a small model to go through every kind of computation that the model in `.env` needs. It compiles many graphs, so allow an hour. Both runs must end with `0 failed`:

   ```bash
   ./sagradactl doctor --quick
   ./sagradactl doctor
   ```

   The last line gives the location of the report, under `deploy/reports/`. If anything says `FAIL`, stop here. The JSON report already contains a first diagnosis (for example, "correct when graph compilation is off"), so keep it for whoever helps you.

6. **Start:**

   ```bash
   ./sagradactl up
   ```

   It waits until the model is ready and then asks it a few questions. The first start takes longer because every graph has to be compiled. Compiled graphs are saved, so later restarts are much faster.

![Deployment order](docs/img/deploy.svg)

### Checking that it works

At the end, `up` prints `xxx answers at http://...`. You can check again at any time:

```bash
./sagradactl status     # state and main metrics
./sagradactl smoke      # ask the same few questions again
curl http://127.0.0.1:8010/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-8b", "messages": [{"role": "user", "content": "Hello"}]}'
```

`graphs_compiled_after_warmup` in `status` should be 0. Any other value means a request hit a shape that had not been compiled, and that step stalled for a few seconds.

### Rolling back

| Situation | What to do |
| --- | --- |
| A new setting or version causes problems | `./sagradactl rollback` shows the differences, asks for confirmation, and returns to the last working settings |
| Stop everything | `./sagradactl down` removes only its own container; the image, settings and compiled graphs stay |
| Remove it completely | After `down`, delete these yourself: `docker volume rm sagrada-recipes`, `docker rmi sagrada:0.2.0rc3.post1`, and the project directory |

`sagradactl` only touches its own container. An existing vLLM service is left alone, so pointing LiteLLM back to it restores the original setup.

### Upgrading from an older version

Keep the old and new versions in separate directories, carry the settings over, and give the image a new tag. Keep the old image, because `rollback` needs it. Change the first line to the version you have now:

```bash
OLD=~/sagrada-0.1.1/deploy
cd ~/sagrada-0.2.0rc3.post1/deploy && chmod +x sagradactl
cp -a "$OLD/.env" . && cp -a "$OLD/.state" . 2>/dev/null
sed -i 's/^SAGRADA_IMAGE=.*/SAGRADA_IMAGE=sagrada:0.2.0rc3.post1/' .env
./sagradactl check && ./sagradactl build && ./sagradactl up
```

The service is down until the new version is ready. Graphs that did not change are not recompiled, so this is faster than a first start.

### Connecting to LiteLLM

```yaml
model_list:
  - model_name: qwen3-8b
    litellm_params:
      model: openai/qwen3-8b            # after openai/, use SERVED_NAME from .env
      api_base: http://<gaudi-host>:8010/v1
      api_key: os.environ/SAGRADA_API_KEY   # any string if no key is set
```

## What is supported

| Model family | `architectures` in `config.json` |
| --- | --- |
| Llama 2 / 3.x, Mistral | `LlamaForCausalLM`, `MistralForCausalLM` |
| Qwen2 / 2.5 / 3 | `Qwen2ForCausalLM`, `Qwen3ForCausalLM` |
| Qwen3 MoE | `Qwen3MoeForCausalLM` |
| Hybrid architecture from Qwen3.5 on (linear attention + attention) | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, and the matching `ForConditionalGeneration` |
| Text part of Qwen3-VL | `Qwen3VLForConditionalGeneration`, `Qwen3VLMoeForConditionalGeneration` |
| GPT-OSS 20B / 120B | `GptOssForCausalLM`. MXFP4 experts can run without being unpacked |
| GLM-5, 5.1, 5.2, 5.3 | `GlmMoeDsaForCausalLM`. Official FP8 files, including sparse attention |
| Qwen4 | `Qwen4ForCausalLM`, `Qwen4MoeForCausalLM`, the matching `ForConditionalGeneration`, `Qwen4Exp…`. Official FP8 files. In testing |

| Feature | Status |
| --- | --- |
| Continuous batching, PagedAttention, prefix cache, chunked long prompts | Yes |
| Multi-card tensor parallelism (1, 2, 4 or 8 cards) | Yes |
| BF16; dynamic quantization to FP8 at load time; direct loading of FP8 files; MXFP4 experts (GPT-OSS) | Yes |
| Streaming, `n` answers, logprobs, stop strings, penalties | Yes |
| Tool calls (hermes, qwen3_coder, GLM and GPT-OSS formats), separate reasoning content | Yes |
| Constrained output: JSON, JSON schema, regex, grammar, choice | Yes |
| Image input (Qwen3-VL, 3.5, Qwen4; only images embedded as `data:`) | In testing |
| Video input, LoRA, speculative decoding (including MTP), multi-host, embedding | No |
| DeepSeek, GLM-5.3-Flash | No |

## When to use it, and when to use the official vLLM

| | Sagrada | [vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) |
| --- | --- | --- |
| Good for | Full control of the engine, changing the scheduler, adding your own metrics, teaching | Production, many kinds of models, images or LoRA |
| Models and features | The ones listed above | Many more |
| Hardware verification | Relies on you running `doctor` | Done continuously by Intel |
| Code size | About 9,700 lines of its own | A large project that follows upstream |

The same tool can measure the speed of both, so you can decide from numbers:

```bash
./sagradactl bench --concurrency 1 8 32                                   # Sagrada
./sagradactl bench --url http://127.0.0.1:8005 --concurrency 1 8 32       # an existing vLLM
```

For the number of cards and the settings that GPT-OSS-120B and GLM-5.3 need, see [docs/en/operations.md](docs/en/operations.md#settings-for-gpt-oss-120b-and-glm-53). For moving startup options, metric names and client code over from vLLM, see [docs/en/operations.md](docs/en/operations.md#moving-from-vllm).

## Project layout

```
sagrada/
  cli.py            commands: serve, doctor, smoke, bench, soak
  server/           HTTP API, chat templates, streaming, tool and reasoning parsers, metrics
  core/             engine: scheduling, KV blocks, bucketing, multi-process execution
  model/            model structure and weight loading
  runner/           runs step plans on one card, sampling
  backend/          Gaudi-specific: fused operations, device, HCCL, startup self-check
  tools/            doctor, smoke, bench, soak
deploy/             Dockerfile, compose, sagradactl, settings template
tests/              tests, including a simulated Gaudi device
docs/               documentation; figures are generated by docs/figures.py
```

## After changing the code

Tests run on any Linux with PyTorch 2.14; no Gaudi is needed:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.1 && pip install -e '.[test]'
bash tests/sim/build.sh        # optional: builds the simulated Gaudi device, about two minutes
pytest
```

Without `build.sh`, tests that need the simulated device are skipped automatically.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

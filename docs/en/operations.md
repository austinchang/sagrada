[繁體中文](../operations.md) | English

# Daily operation

## Settings file (deploy/.env)

| Setting | Meaning | When to change it |
| --- | --- | --- |
| `MODULES` | Which cards to use, as module ids | Changing cards, or using several |
| `MODEL_ROOT`, `MODEL` | Root directory of the models, and the model's directory name. When `MODEL_ROOT` points to a HuggingFace cache (`.../hub`), `MODEL` can simply be `Qwen/Qwen3-8B` | Changing the model |
| `SERVED_NAME` | The name clients use | Changing the model |
| `PORT`, `BIND` | Port and address to listen on | Port conflicts |
| `SAGRADA_API_KEY` | API key; separate several keys with commas | Always set it before opening the service to others |
| `MAX_MODEL_LEN` | Longest context | The longer it is, the longer startup takes and the more KV memory is used |
| `MAX_NUM_SEQS` | Maximum number of requests generating at once | See "Tuning" below |
| `MAX_NUM_BATCHED_TOKENS` | Maximum number of tokens to prefill per step | See "Tuning" below |
| `MEMORY_UTILIZATION` | Share of the memory left after loading the model that may be used | Lower it when memory runs out |
| `EXTRA_ARGS` | Other `sagrada serve` options | For example `--quantization fp8` |

After a change, run `./sagradactl up`. It recreates the container and checks everything again. The service is down until the model is ready.

The full list of options:

```bash
docker run --rm --entrypoint sagrada sagrada:0.2.0rc3.post1 serve --help
```

## Moving from vLLM

| What you have | Does it work as is? |
| --- | --- |
| Startup options | Names and meanings follow vLLM; `--max_model_len` and `--max-model-len 32K` also work |
| Options that mean nothing here, such as `--swap-space`, `--download-dir`, `--distributed-executor-backend` | They can stay. At startup the log says `has no effect here` and why |
| Options that would change the result but are not supported here, such as `--quantization inc`, `--speculative-config`, `--pipeline-parallel-size 2` | Startup fails with an error instead of pretending they work |
| `VLLM_API_KEY` | Works, with the same meaning as `SAGRADA_API_KEY` |
| Other environment variables that start with `VLLM_`, such as bucketing settings | No effect; they are listed at startup |
| Client code (OpenAI libraries, LiteLLM) | Just change the base URL |
| Grafana dashboards, alerts, autoscaling | `/metrics` also provides vLLM's metric names (19 of them, such as `vllm:num_requests_waiting`) |

## Settings for GPT-OSS-120B and GLM-5.3

| Model | `MODULES` | `EXTRA_ARGS` | Weights per card | Approximate KV room left |
| --- | --- | --- | --- | --- |
| GPT-OSS-120B | 1 card | `--quantization mxfp4` | 62 GiB | 750,000 tokens |
| GPT-OSS-120B, unpacked to BF16 | 2 cards | none needed | 111 GiB | 350,000 tokens |
| GLM-5.3 (official FP8 files) | 8 cards | none needed | 93 GiB | 300,000 tokens |

The memory figures are calculated from the file contents and formulas. The `KV cache` line in the startup log is what counts. If the model does not fit, an error says how much is missing before loading begins, not after reading hundreds of GB.

- **Set `MAX_MODEL_LEN` yourself.** Both models support very long contexts, but a longer context means more graphs to compile at startup. Confirm that 32768 works first, then raise it.
- **Reasoning effort** is set per request with `reasoning_effort`: `low`, `medium` or `high` for GPT-OSS; `low`, `high` or `max` for GLM-5.3, where the default is `max`.
- **The answer format** is chosen automatically from the chat template. To set it yourself, use the same names as vLLM: `--reasoning-parser openai_gptoss --tool-call-parser openai` for GPT-OSS, and `glm45` or `glm47` for GLM.

## Behind nginx

Two nginx defaults cause trouble: requests over 1 MB are rejected with 413, and non-streaming requests are cut off after waiting 60 seconds. This configuration has been tested:

```nginx
upstream sagrada {
    server 127.0.0.1:8010;
    keepalive 32;
}
server {
    listen 8080;
    client_max_body_size 32m;
    location / {
        proxy_pass http://sagrada;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Request-Id $request_id;
        proxy_read_timeout 600s;
    }
}
```

- You do not need to turn off buffering for streaming; the service tells nginx in its response. A stream that waits in the queue for a long time receives a comment line every 15 seconds, so it is not mistaken for a dead connection.
- To serve under a subpath such as `/llm/`, add `--root-path /llm` to `EXTRA_ARGS`.
- Every response carries an `X-Request-Id`. With the configuration above, it matches the id in the nginx log.

## What happens when something goes wrong

| Situation | What the service does |
| --- | --- |
| The card or the compiler hangs | After 60 seconds without progress, `/health` returns 503 `stalled`. After 300 seconds it logs the line where each process is stuck and exits, and Docker restarts it. Adjust with `--stall-timeout` |
| The engine or a card's process dies | Requests in progress receive an error, the service exits, and Docker restarts it |
| Too many requests | With more than 1,024 in the queue it returns 503 with `Retry-After`. Adjust with `--max-waiting` |
| A client disconnects or stops reading | A disconnect frees the slot at once; a connection that accepts no data at all is closed after 300 seconds |
| A JSON schema or regex is too complex | The request is rejected if compiling takes more than 30 seconds; others are not affected |
| The request itself is invalid | Returns 400 with the reason. A single request cannot affect the engine |
| A stop signal arrives | No new requests are accepted; those in progress get up to 60 more seconds. Adjust with `--shutdown-timeout` |

## Tuning

| Symptom | Check first | What to try |
| --- | --- | --- |
| The first token is slow | Whether `requests_waiting` is above 0 | Requests are queueing: raise `MAX_NUM_SEQS` or add cards |
| Other users' output pauses when a long prompt arrives | `time_per_output_token_seconds` | Lower `MAX_NUM_BATCHED_TOKENS`, for example to 2048 |
| Total throughput is too low | `batch_efficiency_ratio` | Below 0.7: lower `--bucket-padding` |
| `preemptions` keeps rising | Whether `kv_cache_usage_ratio` is close to 1 | Not enough KV: lower `MAX_NUM_SEQS` or `MAX_MODEL_LEN`, or add cards |
| Startup takes too long | The warm-up seconds in the log | `--bucket-padding 0.5 --context-bucket-padding 1.0` roughly halves the number of shapes |

Run `./sagradactl bench` before a change to keep a baseline, then run it again afterwards and compare.

Before opening the service for real use, leave this running overnight. It mixes long and short prompts, streaming, clients that leave midway, JSON output and invalid requests. At the end it checks whether answers changed, memory kept growing or speed dropped:

```bash
./sagradactl soak --hours 8
```

## Monitoring

`http://host:port/metrics` is in Prometheus format and needs no key. All names start with `sagrada_`; the same figures are listed again under vLLM's names (starting with `vllm:`).

| Metric | Meaning | Normal value |
| --- | --- | --- |
| `requests_running`, `requests_waiting` | Requests running and queued | A queue that stays above 0 means there is not enough capacity |
| `kv_cache_usage_ratio` | KV memory usage | If it stays above 0.9, preemption starts |
| `graphs_compiled_after_warmup` | Graphs compiled after startup, including ones that were compiled, discarded and compiled again | 0 |
| `preemptions` | Total number of times a request had to give up its place | A slow rise is acceptable |
| `batch_efficiency_ratio` | Share of useful tokens in each batch | 0.7 or more |
| `engine_stalled_seconds` | Time with work waiting but no progress | Close to 0; 30 seconds is a sensible alert threshold |
| `time_to_first_token_seconds` | Time until the first token: queueing (`queue_time_seconds`) plus reading the prompt (`prefill_time_seconds`) | Depends on your needs |
| `token_gap_seconds` | Gap between two tokens; shows pauses | Depends on your needs |
| `time_per_output_token_seconds` | Average gap between tokens per request | Depends on your needs |
| `host_memory_bytes` | Host memory used by the API, the engine and each card's process | Grows a little in the first few hours, then levels off |
| `prompt_tokens_cached_total` | Tokens saved by the prefix cache | Should keep rising when a system prompt is shared |
| `requests_total{reason="error"}` | Failed requests | 0 |

`/health` returns 200 only when the service can serve, which makes it suitable for load balancers. Otherwise it returns 503 with `loading`, `stalled`, or `failed` (it has failed and is about to exit).

## Troubleshooting

| Message or symptom | Cause | What to do |
| --- | --- | --- |
| `belongs to the running container ...` | Another container is using the card | Find a free card with `./sagradactl cards` and change `MODULES` |
| `MiB in use by a process outside of the containers` | A program outside any container is holding the card | Run `sudo hl-smi` on the host to see which one |
| `different releases` | The driver and image versions differ | Change `BASE_IMAGE` to the line it prints, then rebuild under a new tag |
| `is not supported by Gaudi` | This combination of two or four cards is not supported | Choose one of the combinations listed in the message |
| `The card numbering has probably changed` | The indexes changed after a reboot | Run `./sagradactl up` again |
| `kernel check ... DISABLED` | A fused operation gives wrong results on this card | The service is still correct, only slower; keep the doctor report |
| `compiled graphs do not behave as the engine needs` | Compiled graphs lose or corrupt data outside the graph, so answers would be wrong and the service does not start | Run `doctor` and keep the report. In an emergency add `--enforce-eager`, which is much slower |
| `the bridge has compiled N graphs again` | The host is short of memory, so compiled graphs were discarded and compiled again | Check how much host memory is left, and make sure `PT_HPU_HOST_MEMORY_THRESHOLD_PERCENT` has not been set to something else |
| A request fails with `the model produced non-finite logits` | The computation for this request produced NaN; only this request is affected | Retry if it is occasional. If the same prompt always does it, keep the prompt for investigation |
| The questions after deployment report `gave no answer within 300 s` | The service is running, but too slowly | Look for `DISABLED` in the log, and check that `graphs_compiled_after_warmup` is 0 |
| `This user cannot reach Docker` | The current user may not run `docker` | Use `sudo`, or ask an administrator to add you to the `docker` group |
| `only N KV blocks fit` | Too little memory is left after loading the model | Lower `MAX_MODEL_LEN`, use FP8, or add cards |
| `was not covered by warm-up` | A shape came up that had not been compiled | Answers are still correct. Note the shape in the message; it is an engine bug worth fixing |
| Requests return 503 `overloaded` | The queue is longer than `--max-waiting`, 1,024 by default | Have clients retry later, or raise the limit |
| The log shows `no progress for` and the service restarts | The engine was stuck for more than 300 seconds | The message goes on to show where each process stopped; keep it together with `dmesg` |
| A request returns 400 `the constraints of this request together allow no token` | The request's own conditions contradict each other, for example by banning every token | Check the combination of `stop_token_ids`, `min_tokens` and `logit_bias` |
| `has links to files outside of MODEL_ROOT` | The model directory contains links to places the container cannot see | Point `MODEL_ROOT` to a directory that contains both; for a HuggingFace cache, use `hub` |
| A request returns 400 `maximum context length` | The prompt is too long | Shorten the prompt or raise `MAX_MODEL_LEN` |

To read the log, run `./sagradactl logs`. Times are in UTC. For more detail, set `LOG_LEVEL=DEBUG` in `.env` and run `up` again.

## Security

- Without `SAGRADA_API_KEY`, anyone who can reach the port can use the service.
- `/health`, `/metrics`, `/version` and `/docs` never need a key. Do not expose them directly to the internet.
- The model directory is mounted read-only. The engine does not connect to the internet, and does not run code shipped with a model unless you add `--trust-remote-code`.
- Chat templates sent inside a request are rejected by default, because a template is effectively a program that runs on the server.

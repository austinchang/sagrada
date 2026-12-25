# 0.2.0rc3 real-card test plan (Qwen4-35B-A3B on one Gaudi 3)

0.2.0rc2 served Qwen4-35B-A3B-FP8 with a context of 32K: 32.8, 55.6, 68.8 and 188.2 tokens/s for 1, 4, 8 and 16
requests at a time. With 131072 it ran out of memory during warm-up. This version should be faster below 16 requests and
start with 131072. Stop at the first step that fails and send back the
report and the log; do not work around a failure.

Settings in `deploy/.env` for a host whose only card is module 7:

```
MODULES=7
MODEL_ROOT=/data/models
MODEL=<directory of Qwen4-35B-A3B-FP8 below MODEL_ROOT>
SERVED_NAME=qwen4-35b-a3b
PORT=8010
CONTAINER_NAME=sagrada-rc3
MAX_MODEL_LEN=32768
MAX_NUM_SEQS=16
SAGRADA_IMAGE=sagrada:0.2.0rc3
BASE_IMAGE=intel/gaudi-pytorch-installer:1.24.1-482-ptfork-2.11.0-ubuntu24.04
EXTRA_ARGS=--language-model-only
```

| Step | Command (in `deploy/`) | What decides |
| --- | --- | --- |
| 1 | `./sagradactl cards`, `./sagradactl check` | module 7 is free, base image matches the driver |
| 2 | `./sagradactl build` | image is built |
| 3 | `./sagradactl doctor --quick` | no FAIL; note which kernels are reported as replaced or disabled |
| 4 | `./sagradactl doctor --models dense hybrid qwen4` | `hybrid` compiles (0.1.0: "ndim is currently not supported for MOE"); `operators` names the operator if it still fails |
| 5 | `./sagradactl --yes up` | loads, warms up, smoke questions pass; note load time, warm-up time, memory |
| 6 | same prompts as the CPU float32 reference | first tokens and log-probabilities agree; 17 x 23 = 391 |
| 7 | `./sagradactl bench --concurrency 1 4 8 16` | tokens/s, time to first token; `sagrada` log shows no graph compiled after warm-up |
| 8 | `MAX_MODEL_LEN=131072`, `up` (note the memory in use), needle at 32K and 128K | needle found, no out-of-memory |
| 9 | `./sagradactl down` | card is free again, the usual service is back |

Send back: `deploy/reports/`, `docker logs sagrada-rc3`, and the numbers of steps 5 to 8.

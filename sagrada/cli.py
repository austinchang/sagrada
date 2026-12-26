"""Command line. Options that also exist in vLLM have the same name and meaning, so start scripts carry over.

Nothing heavy is imported at the top: the engine processes import this module again when they start, and they have to
prepare their environment before torch is loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from sagrada import __version__
from sagrada.config import DEVICES, DTYPES, EXEC_MODES, QUANTIZATIONS, ConfigError, EngineConfig
from sagrada.log import failure_text, get_logger, setup_logging

logger = get_logger(__name__)

# vLLM options an existing command line may contain although they mean nothing here. Accepted, so the command keeps
# working, and named in the log, so nobody believes they have an effect. Everything else that is unknown is an error.
_ALWAYS_ON = ("--enable-auto-tool-choice", "--enable-chunked-prefill", "--disable-log-requests",
              "--no-enable-log-requests", "--disable-log-stats", "--disable-uvicorn-access-log",
              "--async-scheduling", "--enable-request-id-headers", "--enable-prompt-tokens-details",
              "--use-v2-block-manager")
_WITHOUT_EFFECT = {
    "--api-server-count": "there is one API process",
    "--chat-template-content-format": "both forms of message content are accepted",
    "--compilation-config": "graphs are always built for the shapes the scheduler uses",
    "--distributed-executor-backend": "every card has its own process",
    "--download-dir": "models are local directories",
    "--guided-decoding-backend": "xgrammar is always used",
    "--max-log-len": "requests are not logged",
    "--max-logprobs": "the limit is 20",
    "--preemption-mode": "preempted requests are always computed again",
    "--response-role": "it is always assistant",
    "--scheduler-delay-factor": "prefill starts as soon as there is room",
    "--structured-outputs-config": "xgrammar is always used",
    "--swap-space": "preempted requests are computed again instead of being moved to host memory",
    "--tokenizer-mode": "the fast tokenizer is used where there is one",
    "--uvicorn-log-level": "see SAGRADA_LOG_LEVEL",
    "--weights-load-device": "weights always pass through host memory, one tensor at a time",
}
# The same, but only one value describes what this engine does.
_FIXED = {"--load-format": ("auto", "safetensors"), "--runner": ("auto", "generate"), "--task": ("auto", "generate"),
          "--data-parallel-size": ("1",), "--pipeline-parallel-size": ("1",), "--cpu-offload-gb": ("0", "0.0"),
          "--kv-cache-dtype": ("auto",)}


def _count(text: str) -> int:
    """A number of tokens; like in vLLM also written as 32K (times 1024) or 32k (times 1000)."""
    units = {"k": 10**3, "m": 10**6, "K": 2**10, "M": 2**20}
    try:
        return int(float(text[:-1]) * units[text[-1]]) if text[-1:] in units else int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of tokens") from error


def _json_object(text: str) -> dict:
    try:
        value = json.loads(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


def _pixel_limits(text: str) -> dict:
    value = _json_object(text)
    if set(value) - {"min_pixels", "max_pixels"} or not all(isinstance(v, int) for v in value.values()):
        raise argparse.ArgumentTypeError("only the numbers min_pixels and max_pixels are known")
    return value


def _image_limit(text: str) -> int | None:
    """vLLM's forms: {"image": 4} or image=4."""
    text = text.strip()
    value = _json_object(text) if text.startswith("{") else dict([text.partition("=")[::2]])
    try:
        limit = value.get("image")
        return None if limit is None else max(0, int(limit))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("write it as image=4") from error


def _add_engine_options(parser: argparse.ArgumentParser) -> None:
    d = EngineConfig(model="-")
    model = parser.add_argument_group("model")
    model.add_argument("model_path", nargs="?", metavar="MODEL", help="local HuggingFace checkpoint directory")
    model.add_argument("--model", help="the same as MODEL")
    model.add_argument("--tokenizer", help="tokenizer directory, if it is not the model's")
    model.add_argument("--trust-remote-code", action="store_true", help="run tokenizer code shipped with the model")
    model.add_argument("--dtype", choices=DTYPES, default=d.dtype, help="default: bfloat16 on Gaudi")
    model.add_argument("--quantization", "-q", choices=QUANTIZATIONS, default=d.quantization,
                       type=lambda name: "auto" if name == "compressed-tensors" else name,
                       help="auto: FP8 checkpoints run in FP8, others in BF16; fp8: quantise linear layers while "
                            "loading; none: BF16 for everything")
    model.add_argument("--max-model-len", type=_count, help="context length; default: the model's, at most 32768")

    run = parser.add_argument_group("execution")
    run.add_argument("--device", choices=DEVICES, default=d.device)
    run.add_argument("--tensor-parallel-size", "-tp", type=int, default=d.tensor_parallel_size, metavar="N",
                     help="number of cards: 1, 2, 4 or 8")
    run.add_argument("--enforce-eager", action="store_true",
                     help="no graph compilation: starts quickly, runs slowly; for debugging")
    run.add_argument("--kernels", choices=("auto", "reference"), default=d.kernels,
                     help="auto: fused kernels that pass the start-up check; reference: plain PyTorch only")
    run.add_argument("--fast-softmax", action="store_true", help="attention softmax in BF16 instead of FP32")
    run.add_argument("--seed", type=int, default=d.seed)

    batch = parser.add_argument_group("batching")
    batch.add_argument("--max-num-seqs", type=int, default=d.max_num_seqs, help="sequences generated at the same time")
    batch.add_argument("--max-num-batched-tokens", type=_count, default=d.max_num_batched_tokens,
                       help="prefill tokens per step; larger: more throughput, longer pauses for running requests")
    batch.add_argument("--max-num-partial-prefills", "--max-num-prefill-seqs", "--max-prefill-seqs",
                       dest="max_prefill_seqs", type=int, default=d.max_prefill_seqs,
                       help="short prompts that may share one prefill pass")
    batch.add_argument("--max-waiting", type=int, default=d.max_waiting,
                       help="queue length from which requests are refused with 503; 0: no limit")
    batch.add_argument("--no-async-scheduling", dest="async_scheduling", action="store_false",
                       help="wait for every step before planning the next; for debugging")
    batch.add_argument("--speculative-tokens", type=int, default=d.speculative_tokens, choices=(0, 1),
                       help="1: let the model's own prediction layer (MTP) propose a token for every step to check")
    batch.add_argument("--stall-timeout", type=float, default=d.stall_timeout, metavar="SECONDS",
                       help="end the server if the cards make no progress for this long; 0: never")

    cache = parser.add_argument_group("KV cache")
    cache.add_argument("--gpu-memory-utilization", "--device-memory-utilization", "--memory-utilization",
                       dest="memory_utilization", type=float, default=d.memory_utilization,
                       help="share of the memory left after loading that may be used")
    cache.add_argument("--graph-reserved-memory", type=float, default=d.graph_reserved_memory,
                       help="share of that memory kept free for the work space of compiled graphs")
    cache.add_argument("--num-kv-blocks", "--num-gpu-blocks-override", dest="num_kv_blocks", type=int,
                       help="fixed number of KV blocks instead of measuring free memory")
    cache.add_argument("--block-size", type=int, default=d.block_size, help="tokens per KV block, a power of two")
    cache.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction,
                       default=d.enable_prefix_caching)
    cache.add_argument("--state-snapshots", type=int, default=d.state_snapshots,
                       help="recurrent states kept for prefix caching of hybrid models")

    pictures = parser.add_argument_group("pictures (models that can see)")
    pictures.add_argument("--language-model-only", action="store_true",
                          help="text only: saves the memory and the start-up time of the image encoder")
    pictures.add_argument("--max-image-tokens", type=_count, default=d.max_image_tokens,
                          help="largest number of tokens a picture may take; larger ones are scaled down")
    pictures.add_argument("--mm-processor-kwargs", type=_pixel_limits, default={}, metavar="JSON",
                          help="""e.g. '{"max_pixels": 1048576}'; also min_pixels""")

    shapes = parser.add_argument_group("bucketing and warm-up")
    shapes.add_argument("--bucket-padding", type=float, default=d.bucket_padding,
                        help="largest relative gap between neighbouring shapes; smaller: less padding, longer warm-up")
    shapes.add_argument("--context-bucket-padding", type=float, default=d.context_bucket_padding,
                        help="the same for prefill with cached context")
    shapes.add_argument("--no-warmup", dest="warmup", action="store_false",
                        help="compile on first use; the first requests are slow")


def _add_server_options(parser: argparse.ArgumentParser) -> None:
    server = parser.add_argument_group("server")
    server.add_argument("--host", default="0.0.0.0")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--served-model-name", nargs="+", default=[], metavar="NAME",
                        help="names clients may use; default: the directory name of the model, and the model as "
                             "given on the command line")
    server.add_argument("--api-key", nargs="+", default=[], metavar="KEY",
                        help="better: environment variable SAGRADA_API_KEY or VLLM_API_KEY (several keys separated "
                             "by commas)")
    server.add_argument("--reasoning-parser", default="auto", help="auto, qwen3, deepseek_r1, glm45 or none")
    server.add_argument("--tool-call-parser", default="auto", help="auto, hermes, qwen3_coder, glm47, openai or none")
    server.add_argument("--chat-template", help="file with a Jinja template, or the template itself")
    server.add_argument("--default-chat-template-kwargs", type=_json_object, default={}, metavar="JSON",
                        help="""e.g. '{"enable_thinking": false}'""")
    server.add_argument("--trust-request-chat-template", action="store_true",
                        help="accept chat templates sent by clients")
    server.add_argument("--generation-config", choices=("auto", "none", "vllm"), default="auto",
                        help="auto: sampling defaults from the model's generation_config.json; none: neutral defaults")
    server.add_argument("--override-generation-config", type=_json_object, default={}, metavar="JSON",
                        help="""sampling defaults, e.g. '{"temperature": 0.6}'""")
    server.add_argument("--scheduling-policy", choices=("fcfs", "priority"), default="fcfs")
    server.add_argument("--disable-fastapi-docs", action="store_true", help="no /docs and no /openapi.json")
    server.add_argument("--root-path", default="", metavar="PATH",
                        help="path under which a reverse proxy publishes this server")
    server.add_argument("--allowed-origins", type=json.loads, default=[], metavar="JSON", help="CORS, a JSON list")
    server.add_argument("--max-body-mb", type=int, default=32, help="largest accepted request body")
    server.add_argument("--limit-mm-per-prompt", type=_image_limit, metavar="image=N",
                        help="largest number of pictures in a request")
    server.add_argument("--shutdown-timeout", type=float, default=60.0, metavar="SECONDS",
                        help="how long requests in progress may take to finish after a stop signal")
    for name in _ALWAYS_ON:
        server.add_argument(name, action="store_true", help=argparse.SUPPRESS)
    for name in _WITHOUT_EFFECT:
        server.add_argument(name, help=argparse.SUPPRESS)
    for name, values in _FIXED.items():
        server.add_argument(name, choices=values, help=argparse.SUPPRESS)


def _given_model(args: argparse.Namespace) -> str:
    if args.model and args.model_path and args.model != args.model_path:
        raise ConfigError("the model was given twice")
    model = args.model or args.model_path
    if not model:
        raise ConfigError("the model directory is missing")
    return model


def engine_config(args: argparse.Namespace) -> EngineConfig:
    from sagrada.model.location import locate
    direct = ("tokenizer", "trust_remote_code", "dtype", "quantization", "max_model_len", "device",
              "tensor_parallel_size", "kernels", "seed", "max_num_seqs", "max_num_batched_tokens", "max_prefill_seqs",
              "max_waiting", "async_scheduling", "speculative_tokens", "stall_timeout", "memory_utilization", "graph_reserved_memory", "num_kv_blocks",
              "block_size", "enable_prefix_caching", "state_snapshots", "bucket_padding", "context_bucket_padding",
              "warmup", "language_model_only", "max_image_tokens")
    return EngineConfig(model=locate(_given_model(args))[0], exec_mode="eager" if args.enforce_eager else "compile",
                        fp32_softmax=not args.fast_softmax, min_image_pixels=args.mm_processor_kwargs.get("min_pixels"),
                        max_image_pixels=args.mm_processor_kwargs.get("max_pixels"), **{name: getattr(args, name) for name in direct}).validate()


def _served_names(args: argparse.Namespace) -> tuple[str, ...]:
    """Without a name of its own the model has two: a short one, and like in vLLM the one it was started with."""
    from sagrada.model.location import locate
    if args.served_model_name:
        return tuple(args.served_model_name)
    given = _given_model(args)
    return tuple(dict.fromkeys((locate(given)[1], given)))


def _chat_template(value: str | None) -> str | None:
    if value is None:
        return None
    if os.path.isfile(value):
        with open(value, encoding="utf-8") as handle:
            return handle.read()
    if "{" not in value:
        raise ConfigError(f"chat template file {value!r} not found")
    return value


def _mention_ignored(args: argparse.Namespace) -> None:
    for name, reason in _WITHOUT_EFFECT.items():
        if getattr(args, name[2:].replace("-", "_")) is not None:
            logger.warning("%s has no effect here: %s", name, reason)
    variables = sorted(name for name in os.environ if name.startswith("VLLM_") and name != "VLLM_API_KEY")
    if variables:
        logger.warning("environment variables of vLLM have no effect here: %s", ", ".join(variables))


def serve(args: argparse.Namespace) -> int:
    # The API process never touches a card, so it must not load the Gaudi bridge along with torch either.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = engine_config(args)
    _mention_ignored(args)

    # Find out about an unusable model before anything is started.
    from sagrada.model.spec import load_spec
    spec = load_spec(config.model)
    spec.check_tensor_parallel(config.tensor_parallel_size)
    logger.info("%s, %d layers%s", spec.architecture, spec.num_layers, "" if spec.stored_as == "plain" else f", stored in {spec.stored_as.upper()}")
    config.resolve_max_model_len(spec.max_position)

    from sagrada.server.app import ServerConfig
    from sagrada.server.app import serve as run_server
    overrides = {key: value for key, value in args.override_generation_config.items()}
    unknown = set(overrides) - {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                                "frequency_penalty"}
    if unknown:
        raise ConfigError(f"--override-generation-config does not know {sorted(unknown)}")
    from_environment = os.environ.get("SAGRADA_API_KEY") or os.environ.get("VLLM_API_KEY") or ""
    keys = [key for key in (*args.api_key, *from_environment.split(",")) if key.strip()]
    options = ServerConfig(host=args.host, port=args.port, served_model_names=_served_names(args),
                           api_keys=tuple(key.strip() for key in keys), reasoning_parser=args.reasoning_parser,
                           tool_parser=args.tool_call_parser, chat_template=_chat_template(args.chat_template),
                           chat_template_defaults=args.default_chat_template_kwargs,
                           trust_request_chat_template=args.trust_request_chat_template,
                           use_generation_config=args.generation_config == "auto", generation_overrides=overrides,
                           allow_priority=args.scheduling_policy == "priority",
                           allowed_origins=tuple(args.allowed_origins), max_body_mb=args.max_body_mb, max_images=args.limit_mm_per_prompt,
                           shutdown_timeout_s=args.shutdown_timeout, root_path=args.root_path.rstrip("/"),
                           show_docs=not args.disable_fastapi_docs)
    if not options.api_keys and args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("no API key is set: everyone who can reach port %d can use this server", args.port)
    return run_server(config, options)


def doctor(args: argparse.Namespace) -> int:
    from sagrada.tools.doctor import main as run
    return run(args)


def smoke(args: argparse.Namespace) -> int:
    from sagrada.tools.smoke import main as run
    return run(args)


def bench(args: argparse.Namespace) -> int:
    from sagrada.tools.bench import main as run
    return run(args)


def soak(args: argparse.Namespace) -> int:
    from sagrada.tools.soak import main as run
    return run(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sagrada", description="LLM serving engine for Intel Gaudi 3")
    parser.add_argument("--version", action="version", version=f"sagrada {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    serving = commands.add_parser("serve", help="start the OpenAI-compatible server",
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_engine_options(serving)
    _add_server_options(serving)
    serving.set_defaults(run=serve)

    checking = commands.add_parser("doctor", help="check cards, kernels and engine before going into production",
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    checking.add_argument("--device", choices=DEVICES, default="auto")
    checking.add_argument("--cards", type=int, default=1, help="also check this many cards together (2, 4 or 8)")
    checking.add_argument("--quick", action="store_true", help="versions and kernels only")
    checking.add_argument("--models", nargs="+", choices=("dense", "moe", "hybrid", "qwen4", "gpt-oss", "glm-5"),
                          default=["dense", "moe", "hybrid", "qwen4", "gpt-oss", "glm-5"], help="kinds of small test models to serve")
    checking.add_argument("--json", metavar="FILE", help="also write the report as JSON")
    checking.set_defaults(run=doctor)

    asking = commands.add_parser("smoke", help="quick functional test of a running server",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    asking.add_argument("--url", default="http://127.0.0.1:8000", help="base URL, without /v1")
    asking.add_argument("--model", help="model name; default: the first one the server lists")
    asking.add_argument("--timeout", type=float, default=300.0, help="seconds per request")
    asking.set_defaults(run=smoke)

    load = commands.add_parser("bench", help="load test for any OpenAI-compatible server",
                               formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    load.add_argument("--url", default="http://127.0.0.1:8000", help="base URL, without /v1")
    load.add_argument("--model", help="model name; default: the first one the server lists")
    load.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32], metavar="N",
                      help="requests in flight; one run per value")
    load.add_argument("--requests", type=int, help="requests per run; default: 4 per concurrent request, at least 16")
    load.add_argument("--input-tokens", type=int, default=1024)
    load.add_argument("--output-tokens", type=int, default=256)
    load.add_argument("--shared-prefix", type=int, default=0, metavar="TOKENS",
                      help="leading tokens all prompts have in common, to exercise the prefix cache")
    load.add_argument("--timeout", type=float, default=1800.0, help="seconds per request")
    load.add_argument("--json", metavar="FILE", help="also write the results as JSON")
    load.set_defaults(run=bench)

    lasting = commands.add_parser("soak", help="hours of mixed load, looking for leaks, drift and decay",
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    lasting.add_argument("--url", default="http://127.0.0.1:8000", help="base URL, without /v1")
    lasting.add_argument("--model", help="model name; default: the first one the server lists")
    lasting.add_argument("--hours", type=float, default=8.0)
    lasting.add_argument("--concurrency", type=int, default=32, metavar="N", help="clients at the same time")
    lasting.add_argument("--context", type=int, default=16384, metavar="TOKENS",
                         help="prompts are at most half as long as this")
    lasting.add_argument("--interval", type=float, default=10.0, help="seconds between two looks at the metrics")
    lasting.add_argument("--report-every", type=float, default=300.0, help="seconds between two lines of output")
    lasting.add_argument("--timeout", type=float, default=1800.0, help="seconds per request")
    lasting.add_argument("--seed", type=int, default=0)
    lasting.add_argument("--json", metavar="FILE", help="also write all measurements as JSON")
    lasting.set_defaults(run=soak)
    return parser


def main(argv: list[str] | None = None) -> int:
    given = sys.argv[1:] if argv is None else argv
    # Like vLLM: --max_model_len is --max-model-len.
    args = build_parser().parse_args([re.sub(r"^--[^=]+", lambda name: name[0].replace("_", "-"), text)
                                      for text in given])
    setup_logging("api" if args.command == "serve" else args.command)
    try:
        return args.run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as error:  # noqa: BLE001 - one place decides how much the operator gets to see
        logger.error("%s", failure_text(error))
        return 2 if getattr(error, "operator_error", False) else 1


if __name__ == "__main__":
    sys.exit(main())

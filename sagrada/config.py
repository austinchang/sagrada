"""Engine configuration.

Everything here is resolved once at start-up and read-only afterwards. This module must stay free of
torch imports: the API process reads it before the environment for the Gaudi bridge has been prepared.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

DTYPES = ("auto", "bfloat16", "float16", "float32")
DEVICES = ("auto", "hpu", "cpu")
EXEC_MODES = ("compile", "eager")
QUANTIZATIONS = ("auto", "none", "fp8", "mxfp4")
DEFAULT_MAX_MODEL_LEN = 32768


class ConfigError(ValueError):
    """A setting is invalid or two settings contradict each other."""
    operator_error = True


@dataclass
class EngineConfig:
    model: str
    tokenizer: str | None = None
    trust_remote_code: bool = False

    # execution
    device: str = "auto"
    exec_mode: str = "compile"
    compile_backend: str | None = None
    dtype: str = "auto"
    # auto: what is stored in FP8 runs in FP8. fp8: all linear layers are quantised while loading.
    # mxfp4: experts stored in 4 bits (GPT-OSS) stay in 4 bits on the card instead of being unpacked to BF16.
    quantization: str = "auto"
    tensor_parallel_size: int = 1
    kernels: str = "auto"
    fp32_softmax: bool = True

    # batching
    max_model_len: int | None = None
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 4096
    max_prefill_seqs: int = 4
    max_waiting: int = 1024  # requests accepted beyond max_num_seqs; 0: no limit
    async_scheduling: bool = True
    speculative_tokens: int = 0  # 1: the model's own prediction layer proposes a token that the next step checks
    # Seconds without any progress after which the engine is given up as stuck; 0: never.
    stall_timeout: float = 300.0

    # KV cache
    block_size: int = 128
    memory_utilization: float = 0.90
    graph_reserved_memory: float = 0.15
    num_kv_blocks: int | None = None
    enable_prefix_caching: bool = True
    state_snapshots: int = 32

    # pictures, for models that can see
    language_model_only: bool = False  # leaves out the image encoder
    max_image_tokens: int = 4096  # larger pictures are scaled down
    min_image_pixels: int | None = None  # default: what the model's preprocessor_config.json says
    max_image_pixels: int | None = None

    # bucketing and warm-up
    bucket_padding: float = 0.25
    context_bucket_padding: float = 0.5
    warmup: bool = True

    seed: int = 0
    extra: dict = field(default_factory=dict)

    def validate(self) -> "EngineConfig":
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise ConfigError(message)

        check(bool(self.model), "model path is required")
        check(self.device in DEVICES, f"device must be one of {DEVICES}, got {self.device!r}")
        check(self.exec_mode in EXEC_MODES, f"exec mode must be one of {EXEC_MODES}, got {self.exec_mode!r}")
        check(self.dtype in DTYPES, f"dtype must be one of {DTYPES}, got {self.dtype!r}")
        check(self.quantization in QUANTIZATIONS,
              f"quantization must be one of {QUANTIZATIONS}, got {self.quantization!r}")
        check(self.kernels in ("auto", "reference"), "kernels must be 'auto' or 'reference'")
        check(self.tensor_parallel_size in (1, 2, 4, 8),
              f"tensor_parallel_size must be 1, 2, 4 or 8, got {self.tensor_parallel_size}")
        check(self.block_size >= 8 and self.block_size & (self.block_size - 1) == 0,
              f"block_size must be a power of two and at least 8, got {self.block_size}")
        check(self.max_num_seqs >= 1, "max_num_seqs must be at least 1")
        check(self.max_prefill_seqs >= 1, "max_prefill_seqs must be at least 1")
        check(self.max_num_batched_tokens >= self.block_size,
              f"max_num_batched_tokens ({self.max_num_batched_tokens}) must be at least block_size ({self.block_size})")
        check(self.max_waiting >= 0, "max_waiting must be 0 (unlimited) or positive")
        check(self.stall_timeout == 0 or self.stall_timeout >= 10, "stall_timeout must be 0 (off) or at least 10 s")
        check(0.05 <= self.memory_utilization <= 1.0, "memory_utilization must be between 0.05 and 1.0")
        check(0.0 <= self.graph_reserved_memory <= 0.5, "graph_reserved_memory must be between 0 and 0.5")
        check(0.0 <= self.bucket_padding <= 1.0, "bucket_padding must be between 0 and 1")
        check(0.0 <= self.context_bucket_padding <= 1.0, "context_bucket_padding must be between 0 and 1")
        check(self.max_model_len is None or self.max_model_len >= 2, "max_model_len must be at least 2")
        check(self.num_kv_blocks is None or self.num_kv_blocks >= 2, "num_kv_blocks must be at least 2")
        check(self.state_snapshots >= 0, "state_snapshots must not be negative")
        check(self.speculative_tokens in (0, 1), "speculative_tokens must be 0 or 1")
        check(self.max_image_tokens >= 64, "max_image_tokens must be at least 64")
        check((self.min_image_pixels or 1) >= 1 and (self.max_image_pixels or 1) >= 1,
              "the limits for the pixels of a picture must be positive")
        check(not (self.min_image_pixels and self.max_image_pixels)
              or self.min_image_pixels <= self.max_image_pixels,
              "min_image_pixels must not be larger than max_image_pixels")
        return self

    def resolve_max_model_len(self, model_limit: int) -> int:
        if self.max_model_len is None:
            return min(model_limit, DEFAULT_MAX_MODEL_LEN)
        if self.max_model_len > model_limit:
            raise ConfigError(f"max_model_len {self.max_model_len} exceeds the model limit {model_limit}")
        return self.max_model_len

    @property
    def max_prefill_chunk(self) -> int:
        """Largest prefill chunk. Always whole blocks, so every chunk but the last ends on a block boundary."""
        return self.max_num_batched_tokens // self.block_size * self.block_size

    def image_rows(self) -> int:
        """Size of the table for the encoder's results, in tokens: what a single prefill step may need, that is a chunk
        full of pictures plus two that stick out at its ends, and two more that are only kept in case they come again."""
        return self.max_prefill_chunk + 4 * self.max_image_tokens

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "EngineConfig":
        return cls(**json.loads(text)).validate()


def prepare_hpu_environment(config: EngineConfig, env: dict[str, str] | None = None) -> None:
    """Set the bridge variables the engine depends on.

    The Habana bridge reads these when torch is imported, so this has to run before that, in the process that
    owns the card. A value the operator already set is left alone.
    """
    env = os.environ if env is None else env
    defaults = {
        # Eager mode with torch.compile; lazy mode is a legacy path in 1.24.
        "PT_HPU_LAZY_MODE": "0",
        # Weight sharing keeps a second handle on every parameter and is of no use for a single model.
        "PT_HPU_WEIGHT_SHARING": "0",
        # Lets the compiler use the memory of a graph's input as scratch space. It cannot see that the KV cache, the
        # recurrent states and the token board live on in the next graph, and would destroy them.
        "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE": "0",
        # The bridge drops its compiled graphs when the host looks short of memory, and counts the page cache as used.
        # On a server that has been up for a while that is always the case, and every graph would be compiled again.
        "PT_HPU_HOST_MEMORY_THRESHOLD_PERCENT": "100",
        "FUSER_ENABLE_MULTI_THREADED_INVOCATIONS": "1",
        "OMPI_MCA_btl_vader_single_copy_mechanism": "none",
    }
    if config.device == "cpu":
        return
    if _has_recurrent_state(config.model):
        # Intel's advice for these models: without it their graphs take much longer to compile.
        defaults.update(ENABLE_EXPERIMENTAL_FLAGS="true", ENABLE_SKIP_REMOVAL_OF_GRAPH_INPUT_IDENTITY_NODES="true")
    for key, value in defaults.items():
        env.setdefault(key, value)
    if env.get("PT_HPU_LAZY_MODE") != "0":
        raise ConfigError("PT_HPU_LAZY_MODE must be 0: Sagrada only supports eager mode with torch.compile")


def _has_recurrent_state(model: str) -> bool:
    from sagrada.model.spec import load_spec
    try:
        return load_spec(model).has_recurrent_state
    except (OSError, ValueError):  # reported where the model is loaded
        return False


def rank_environment(rank: int, size: int, port: int) -> dict[str, str]:
    """Identity of one process. The Gaudi bridge picks its card from LOCAL_RANK, as a position in
    HABANA_VISIBLE_MODULES if that is set, so a worker needs these before it loads the bridge."""
    return {"RANK": str(rank), "LOCAL_RANK": str(rank), "ID": str(rank), "WORLD_SIZE": str(size),
            "LOCAL_WORLD_SIZE": str(size), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}

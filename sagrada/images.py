"""Pictures on their way to the model: decoding, resizing, patches, positions.

Numpy and Pillow only. The API process decodes and resizes, so that a broken or oversized file is refused before it gets
anywhere near the engine; what travels on is small, whole bytes instead of floating-point numbers. The processes that own
the cards do the rest.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from dataclasses import dataclass

import numpy as np

from sagrada.config import EngineConfig
from sagrada.core.params import RequestError
from sagrada.model.spec import ModelSpec, VisionSpec

# A small file can unpack to gigabytes. No camera and no screen comes near this.
MAX_SOURCE_PIXELS = 100_000_000
MAX_ASPECT_RATIO = 200

# What the encoder makes of a picture lies in a table on the card, one row per token. Two rows are special: one is always
# zero and stands for tokens that are text, the other one takes the results of padding.
NO_IMAGE, SCRATCH_ROW, FIRST_ROW = 0, 1, 2


@dataclass
class ImageInput:
    """One picture of a request, resized to a whole number of tokens."""
    pixels: np.ndarray  # uint8, [height, width, channels]
    rows: int  # of tokens
    cols: int
    patches: int
    digest: bytes  # stands for the contents
    start: int = 0  # index of the first token in the prompt

    @property
    def tokens(self) -> int:
        return self.rows * self.cols

    @property
    def stop(self) -> int:
        return self.start + self.tokens


def _processor_config(model_dir: str) -> dict:
    for name in ("preprocessor_config.json", "processor_config.json"):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                values = json.load(handle)
            return values.get("image_processor") or values
    return {}


class ImageProcessor:
    """Turns image files into what the encoder of one model expects."""

    def __init__(self, model_dir: str, spec: VisionSpec, max_tokens: int, min_pixels: int | None = None,
                 max_pixels: int | None = None):
        config = _processor_config(model_dir)
        size = config.get("size") or {}
        self.spec = spec
        self.unit = spec.patch_size * spec.merge_size  # side of the square that one token stands for
        self.max_tokens = max_tokens
        self.min_pixels = min_pixels or int(config.get("min_pixels") or size.get("shortest_edge") or 65536)
        limit = max_pixels or int(config.get("max_pixels") or size.get("longest_edge") or 16777216)
        self.max_pixels = max(min(limit, max_tokens * self.unit**2), self.unit**2)
        self.min_pixels = min(self.min_pixels, self.max_pixels)
        self.mean = np.array(config.get("image_mean") or [0.5] * spec.channels, dtype=np.float32)
        self.std = np.array(config.get("image_std") or [0.5] * spec.channels, dtype=np.float32)

    # --- in the API process --------------------------------------------------------------------------------------

    def target_size(self, height: int, width: int) -> tuple[int, int]:
        """Nearest size that is a whole number of tokens and within the limits, with nearly the same proportions."""
        if max(height, width) > MAX_ASPECT_RATIO * min(height, width):
            raise RequestError(f"the image is {width} x {height} pixels; one side may be at most {MAX_ASPECT_RATIO} "
                               "times as long as the other")
        unit = self.unit
        rows, cols = round(height / unit), round(width / unit)
        if rows * cols * unit**2 > self.max_pixels:
            shrink = math.sqrt(height * width / self.max_pixels)
            rows = max(1, math.floor(height / shrink / unit))
            cols = max(1, math.floor(width / shrink / unit))
        elif rows * cols * unit**2 < self.min_pixels:
            grow = math.sqrt(self.min_pixels / (height * width))
            rows, cols = math.ceil(height * grow / unit), math.ceil(width * grow / unit)
        if rows * cols > self.max_tokens:  # a long, narrow strip
            raise RequestError(f"the image is {width} x {height} pixels, which takes more than the {self.max_tokens} "
                               "tokens an image may have")
        return rows * unit, cols * unit

    def prepare(self, data: bytes) -> ImageInput:
        """Decodes and resizes. Raises RequestError for anything that is not a usable image."""
        from PIL import Image, ImageOps
        try:
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                if width * height > MAX_SOURCE_PIXELS:
                    raise RequestError(f"the image has {width} x {height} pixels; at most "
                                       f"{MAX_SOURCE_PIXELS // 1_000_000} million are accepted")
                # Photos often say that they have to be turned before they are shown.
                picture = ImageOps.exif_transpose(image).convert("RGB")
        except RequestError:
            raise
        except Exception as error:  # noqa: BLE001 - the decoders raise all kinds of errors for broken files
            raise RequestError(f"the image cannot be read: {error}") from error
        height, width = self.target_size(picture.height, picture.width)
        pixels = np.ascontiguousarray(picture.resize((width, height), Image.Resampling.BICUBIC), dtype=np.uint8)
        digest = hashlib.blake2b(pixels, digest_size=16, salt=width.to_bytes(4, "little")).digest()
        rows, cols = height // self.unit, width // self.unit
        return ImageInput(pixels, rows, cols, rows * cols * self.spec.patches_per_token, digest)

    # --- in the processes that own the cards ---------------------------------------------------------------------

    def patches(self, image: ImageInput) -> np.ndarray:
        """Float32, [patches, channels * patch_size ** 2]. The patches of one token follow each other."""
        spec, size, merge = self.spec, self.spec.patch_size, self.spec.merge_size
        values = (image.pixels.astype(np.float32) * np.float32(1 / 255) - self.mean) / self.std
        grid = values.reshape(image.rows, merge, size, image.cols, merge, size, spec.channels)
        return grid.transpose(0, 3, 1, 4, 6, 2, 5).reshape(-1, spec.channels * size * size)


def image_processor(config: EngineConfig, spec: ModelSpec) -> ImageProcessor | None:
    """None for a model that reads text only."""
    if spec.vision is None or config.language_model_only:
        return None
    limit = min(config.max_image_tokens, config.resolve_max_model_len(spec.max_position))
    return ImageProcessor(config.model, spec.vision, limit, config.min_image_pixels, config.max_image_pixels)


def patch_coordinates(rows: int, cols: int, merge: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of every patch, in the order of ImageProcessor.patches."""
    row, col = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
    order = [part.reshape(rows, merge, cols, merge).transpose(0, 2, 1, 3).ravel() for part in (row, col)]
    return order[0].astype(np.int32), order[1].astype(np.int32)


def grid_corners(rows: int, cols: int, merge: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Learned positions exist for a grid of side x side only. For any other grid they are interpolated: returns the four
    neighbours of every patch in that grid, [patches, 4], and their weights."""

    def axis(index: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        place = index.astype(np.float32) * np.float32(side - 1) / np.float32(max(size - 1, 1))
        low = np.floor(place)
        share = place - low
        return (np.stack((low, np.minimum(low + 1, side - 1)), axis=1).astype(np.int32),
                np.stack((1 - share, share), axis=1).astype(np.float32))

    row, col = patch_coordinates(rows, cols, merge)
    (row_ids, row_weights), (col_ids, col_weights) = axis(row, rows * merge), axis(col, cols * merge)
    ids = (row_ids[:, :, None] * side + col_ids[:, None, :]).reshape(-1, 4)
    return ids, (row_weights[:, :, None] * col_weights[:, None, :]).reshape(-1, 4)


def decoder_positions(length: int, images: list[ImageInput]) -> tuple[np.ndarray, int]:
    """Positions [3, length] of a prompt with images: time, row, column.

    The tokens of a picture share one moment and lie in a plane. The text after it goes on behind the longer side, so
    positions fall behind the token count: the second result is what has to be added to an index from there on.
    """
    positions = np.empty((3, length), dtype=np.int32)
    done = position = 0
    for image in images:
        text = image.start - done
        positions[:, done:image.start] = np.arange(position, position + text)
        position += text
        span = slice(image.start, image.stop)
        positions[0, span] = position
        positions[1, span] = position + np.repeat(np.arange(image.rows), image.cols)
        positions[2, span] = position + np.tile(np.arange(image.cols), image.rows)
        position += max(image.rows, image.cols)
        done = image.stop
    positions[:, done:] = np.arange(position, position + length - done)
    return positions, position - done

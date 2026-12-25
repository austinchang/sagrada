"""Finds the checkpoint that is meant: a directory, or a model in the cache HuggingFace's tools download to.

The cache keeps the files of ``org/name`` in ``models--org--name/blobs`` and has directories of links to them, one for
each downloaded revision: ``models--org--name/snapshots/<revision>``. ``refs/main`` names the current one.
"""
from __future__ import annotations

import os
import re

from sagrada.config import ConfigError


def _snapshot(entry: str) -> str:
    """The current revision in a model's directory of the cache."""
    snapshots = os.path.join(entry, "snapshots")
    try:
        with open(os.path.join(entry, "refs", "main"), encoding="utf-8") as handle:
            chosen = os.path.join(snapshots, handle.read().strip())
        if os.path.isdir(chosen):
            return chosen
    except OSError:
        pass
    revisions = sorted(os.listdir(snapshots))
    if len(revisions) != 1:
        raise ConfigError(f"{snapshots} holds {len(revisions)} revisions; give the directory of the one that is meant")
    return os.path.join(snapshots, revisions[0])


def _cache_entries(model: str) -> list[str]:
    """Where org/name could be: next to the given path, and for a bare name in the user's own cache."""
    parent, name = os.path.split(os.path.abspath(model))
    parent, organisation = os.path.split(parent)
    entry = f"models--{organisation}--{name}"
    found = [os.path.join(parent, entry)]
    if re.fullmatch(r"[\w.-]+/[\w.-]+", model) and not model.startswith("."):
        home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        found.append(os.path.join(os.environ.get("HF_HUB_CACHE") or os.path.join(home, "hub"), entry))
    return found


def locate(model: str) -> tuple[str, str]:
    """Returns the checkpoint's directory and the name to show to clients."""
    path = os.path.abspath(model)
    if not os.path.exists(path):
        path = next((entry for entry in _cache_entries(model) if os.path.isdir(entry)), path)
    if os.path.isdir(os.path.join(path, "snapshots")) and not os.path.isfile(os.path.join(path, "config.json")):
        path = _snapshot(path)
    config = os.path.join(path, "config.json")
    if os.path.islink(config) and not os.path.exists(config):
        raise ConfigError(f"{config} is a link to {os.readlink(config)}, which does not exist here. In a container the "
                          f"directory that holds the files behind the links has to be mounted as well")
    in_cache = re.search(r"/models--([^/]+?)--([^/]+)/snapshots/[^/]+$", path)
    return path, f"{in_cache[1]}/{in_cache[2]}" if in_cache else os.path.basename(path)

"""Disk-based caching for expensive computations."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import TypeVar, Callable, Any

T = TypeVar("T")
CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"


def _get_cache_path(cache_key: str) -> Path:
    """Get cache file path for a given key."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{cache_key}.pkl"


def cache_get(cache_key: str, default: T | None = None) -> T | None:
    """Load cached value if it exists."""
    path = _get_cache_path(cache_key)
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Warning: failed to load cache {cache_key}: {e}")
    return default


def cache_set(cache_key: str, value: Any) -> None:
    """Save value to cache."""
    path = _get_cache_path(cache_key)
    try:
        with open(path, "wb") as f:
            pickle.dump(value, f)
        print(f"✓ Cached {cache_key}")
    except Exception as e:
        print(f"Warning: failed to cache {cache_key}: {e}")


def cache_or_compute(cache_key: str, compute_fn: Callable[[], T], force: bool = False) -> T:
    """Load from cache or compute and cache the result."""
    if not force:
        cached = cache_get(cache_key)
        if cached is not None:
            print(f"✓ Loaded {cache_key} from cache")
            return cached
    print(f"Computing {cache_key}...")
    result = compute_fn()
    cache_set(cache_key, result)
    return result


def cache_clear(cache_key: str | None = None) -> None:
    """Clear specific cache entry or all cache."""
    if cache_key is None:
        import shutil
        if CACHE_DIR.exists():
            shutil.rmtree(CACHE_DIR)
        print("✓ Cache cleared")
    else:
        path = _get_cache_path(cache_key)
        if path.exists():
            path.unlink()
        print(f"✓ Cleared {cache_key}")

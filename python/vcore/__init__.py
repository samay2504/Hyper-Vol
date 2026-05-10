from __future__ import annotations

__all__ = ["__version__"]

try:
    from importlib.metadata import version
except ImportError:  # pragma: no cover - Python < 3.8 not supported anyway.
    version = None

try:
    __version__ = version("vcore") if version is not None else "0.1.0"
except Exception:  # pragma: no cover - source checkout without installed metadata.
    __version__ = "0.1.0"

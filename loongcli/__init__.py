from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version

_FALLBACK_VERSION = "1.0.0"


def _resolve_version() -> str:
    try:
        return _pkg_version("loongcli")
    except PackageNotFoundError:
        return _FALLBACK_VERSION


__version__ = _resolve_version()

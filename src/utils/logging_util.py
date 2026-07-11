from __future__ import annotations

# Design requirements:
# - Provide a single place to obtain module loggers so that errors which are
#   intentionally recovered from (best-effort fallbacks) are still recorded
#   instead of being silently swallowed.
# - Keep library modules free of global logging configuration; only the app
#   entry point (src/main.py) should call configure_logging().

import logging
import os

_DEFAULT_LEVEL = "INFO"
_CONFIGURED = False


def configure_logging(level: str | int | None = None) -> None:
    """Configure root logging once for the application.

    Level resolution order: explicit ``level`` argument, then the ``LLMPROBE_LOG_LEVEL``
    environment variable, then a default of ``INFO``.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    resolved = level if level is not None else os.environ.get("LLMPROBE_LOG_LEVEL", _DEFAULT_LEVEL)
    if isinstance(resolved, str):
        resolved = logging.getLevelName(resolved.strip().upper())
    if not isinstance(resolved, int):
        resolved = logging.INFO
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)

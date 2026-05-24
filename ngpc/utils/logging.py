"""Lightweight structured logging configuration.

Importing this module does not configure logging automatically — call
:func:`setup_logging` from your script's entry point to opt in.
"""

from __future__ import annotations

import logging
import sys
from typing import TextIO


_DEFAULT_FORMAT = "[%(asctime)s] %(levelname)-7s %(name)s — %(message)s"
_DEFAULT_DATEFMT = "%H:%M:%S"


def setup_logging(
    level: str | int = "INFO",
    *,
    stream: TextIO | None = None,
    format_: str = _DEFAULT_FORMAT,
    datefmt: str = _DEFAULT_DATEFMT,
) -> None:
    """Configure root logging for the ``ngpc`` namespace.

    Parameters
    ----------
    level
        Log level name (``"DEBUG"``, ``"INFO"``, ...) or numeric level.
    stream
        Output stream. Defaults to ``sys.stderr``.
    format_, datefmt
        Standard :mod:`logging` format strings.
    """
    if stream is None:
        stream = sys.stderr

    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(fmt=format_, datefmt=datefmt))

    root = logging.getLogger("ngpc")
    # Replace handlers to avoid duplicate logs on re-call.
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the ``ngpc`` namespace.

    Typical usage at module top level::

        from ngpc.utils.logging import get_logger
        logger = get_logger(__name__)
    """
    if not name.startswith("ngpc"):
        name = f"ngpc.{name}"
    return logging.getLogger(name)

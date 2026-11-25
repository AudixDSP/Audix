"""Centralized application logging, crash diagnostics, and observability."""

from __future__ import annotations

import atexit
import faulthandler
import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_logger = logging.getLogger("audix")
_file_handler: RotatingFileHandler | None = None
_crash_file_handle: Any = None
_crash_file_path: Path | None = None


def _close_crash_file() -> None:
    global _crash_file_handle, _crash_file_path
    if _crash_file_handle is not None:
        try:
            faulthandler.disable()
        except (OSError, RuntimeError, ValueError):
            pass
        try:
            _crash_file_handle.close()
        except OSError:
            pass
        _crash_file_handle = None
        _crash_file_path = None


atexit.register(_close_crash_file)


def get_logger(name: str) -> logging.Logger:
    """Return a logger instance with the given module name."""
    return logging.getLogger(name)


def _sys_excepthook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    _logger.critical("Unhandled system exception:", exc_info=(exc_type, exc_value, exc_tb))
    for h in logging.root.handlers:
        try:
            h.flush()
        except OSError:
            pass


def _thread_excepthook(args: Any) -> None:
    tname = args.thread.name if args.thread else "unknown"
    _logger.critical(
        "Unhandled exception in thread '%s':",
        tname,
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )
    for h in logging.root.handlers:
        try:
            h.flush()
        except OSError:
            pass


def _unraisable_hook(unraisable: Any) -> None:
    obj = getattr(unraisable, "object", None)
    _logger.critical(
        "Unraisable exception in %s: %s",
        obj,
        unraisable.exc_value,
        exc_info=(unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback),
    )
    for h in logging.root.handlers:
        try:
            h.flush()
        except OSError:
            pass


def setup_logging(
    config: Any = None,
    log_dir: Path | str | None = None,
    default_level: int = logging.INFO,
) -> None:
    """Initialize structured rotating file logging, stderr console logging, and fault handlers."""
    global _file_handler, _crash_file_handle, _crash_file_path

    level = default_level
    if os.environ.get("AUDIX_DEBUG", "").strip() in ("1", "true", "True") or os.environ.get("DEBUG", "").strip() in ("1", "true", "True"):
        level = logging.DEBUG
    elif config is not None:
        try:
            if bool(config.get("logging", "debug")):
                level = logging.DEBUG
        except KeyError:
            pass

    from utils.paths import ensure_user_logs_dir

    target_dir = Path(log_dir) if log_dir is not None else ensure_user_logs_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    log_file = (target_dir / "audix.log").resolve()
    crash_file_path = (target_dir / "crash.log").resolve()

    root = logging.getLogger()
    root.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(threadName)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    for handler in root.handlers:
        if isinstance(handler, (RotatingFileHandler, logging.StreamHandler)):
            handler.setLevel(level)

    reuse_file_handler = (
        _file_handler is not None
        and _file_handler in root.handlers
        and Path(_file_handler.baseFilename).resolve() == log_file
    )
    if reuse_file_handler and _file_handler is not None:
        _file_handler.setLevel(level)
        _file_handler.setFormatter(formatter)
    else:
        if _file_handler is not None:
            if _file_handler in root.handlers:
                root.removeHandler(_file_handler)
            try:
                _file_handler.close()
            except OSError:
                pass
            _file_handler = None
        try:
            rfh = RotatingFileHandler(
                str(log_file),
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            rfh.setLevel(level)
            rfh.setFormatter(formatter)
            root.addHandler(rfh)
            _file_handler = rfh
        except OSError as exc:
            print(f"Warning: Failed to setup rotating file log at {log_file}: {exc}", file=sys.stderr)

    has_stream_handler = any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root.handlers)
    if not has_stream_handler and sys.stderr is not None:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(level)
        sh.setFormatter(formatter)
        root.addHandler(sh)

    try:
        if _crash_file_handle is not None and _crash_file_path != crash_file_path:
            _close_crash_file()
        if _crash_file_handle is None:
            _crash_file_handle = open(str(crash_file_path), "a", encoding="utf-8")
            _crash_file_path = crash_file_path
        faulthandler.enable(file=_crash_file_handle, all_threads=True)
    except (OSError, RuntimeError, ValueError) as exc:
        _logger.warning("Failed enabling faulthandler: %s", exc)

    sys.excepthook = _sys_excepthook
    threading.excepthook = _thread_excepthook
    if hasattr(sys, "unraisablehook"):
        sys.unraisablehook = _unraisable_hook

"""Centralized application logging, crash diagnostics, and observability."""

from __future__ import annotations

import atexit
import contextlib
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


_LOG_MAX_BYTES = 5 * 1024 * 1024
_LOG_BACKUP_COUNT = 7
_CRASH_MAX_BYTES = 1 * 1024 * 1024
_CRASH_BACKUP_COUNT = 5


def _rotate_crash_log_if_needed(
    crash_file_path: Path,
    max_bytes: int = _CRASH_MAX_BYTES,
    backup_count: int = _CRASH_BACKUP_COUNT,
) -> None:
    """Rotate ``crash.log`` into ``crash.log.1..N`` before opening it for faulthandler."""
    try:
        if not crash_file_path.exists() or crash_file_path.stat().st_size < max_bytes:
            return
        oldest = crash_file_path.with_name(f"{crash_file_path.name}.{backup_count}")
        if oldest.exists():
            oldest.unlink()
        for idx in range(backup_count - 1, 0, -1):
            src = crash_file_path.with_name(f"{crash_file_path.name}.{idx}")
            if src.exists():
                src.replace(crash_file_path.with_name(f"{crash_file_path.name}.{idx + 1}"))
        crash_file_path.replace(crash_file_path.with_name(f"{crash_file_path.name}.1"))
    except OSError:
        pass


def _close_crash_file() -> None:
    global _crash_file_handle, _crash_file_path
    if _crash_file_handle is not None:
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            faulthandler.disable()
        with contextlib.suppress(OSError):
            _crash_file_handle.close()
        _crash_file_handle = None
        _crash_file_path = None


atexit.register(_close_crash_file)


def get_logger(name: str) -> logging.Logger:
    """Return a logger instance with the given module name."""
    return logging.getLogger(name)


def _flush_handlers() -> None:
    for h in logging.root.handlers:
        with contextlib.suppress(OSError):
            h.flush()


def _sys_excepthook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    _logger.critical("Unhandled system exception:", exc_info=(exc_type, exc_value, exc_tb))
    _flush_handlers()


def _thread_excepthook(args: Any) -> None:
    tname = args.thread.name if args.thread else "unknown"
    _logger.critical(
        "Unhandled exception in thread '%s':",
        tname,
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )
    _flush_handlers()


def _unraisable_hook(unraisable: Any) -> None:
    obj = getattr(unraisable, "object", None)
    _logger.critical(
        "Unraisable exception in %s: %s",
        obj,
        unraisable.exc_value,
        exc_info=(unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback),
    )
    _flush_handlers()


def setup_logging(
    config: Any = None,
    log_dir: Path | str | None = None,
    default_level: int = logging.INFO,
) -> None:
    """Initialize structured rotating file logging, stderr console logging, and fault handlers."""
    global _file_handler, _crash_file_handle, _crash_file_path

    level = default_level
    if os.environ.get("AUDIX_DEBUG", "").strip().lower() in ("1", "true"):
        level = logging.DEBUG
    elif config is not None:
        try:
            if bool(config.get("logging", "debug")):
                level = logging.DEBUG
        except KeyError:
            pass

    from utils.paths import user_logs_dir

    target_dir = Path(log_dir) if log_dir is not None else user_logs_dir()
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

    if (
        _file_handler is not None
        and _file_handler in root.handlers
        and Path(_file_handler.baseFilename).resolve() == log_file
    ):
        _file_handler.setLevel(level)
        _file_handler.setFormatter(formatter)
    else:
        if _file_handler is not None:
            if _file_handler in root.handlers:
                root.removeHandler(_file_handler)
            with contextlib.suppress(OSError):
                _file_handler.close()
            _file_handler = None
        try:
            rfh = RotatingFileHandler(
                str(log_file),
                maxBytes=_LOG_MAX_BYTES,
                backupCount=_LOG_BACKUP_COUNT,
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
            _rotate_crash_log_if_needed(crash_file_path)
            _crash_file_handle = open(str(crash_file_path), "a", encoding="utf-8")  # noqa: SIM115
            _crash_file_path = crash_file_path
        faulthandler.enable(file=_crash_file_handle, all_threads=True)
    except (OSError, RuntimeError, ValueError) as exc:
        _logger.warning("Failed enabling faulthandler: %s", exc)

    sys.excepthook = _sys_excepthook
    threading.excepthook = _thread_excepthook
    sys.unraisablehook = _unraisable_hook

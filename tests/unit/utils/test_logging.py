"""Unit tests for centralized logging and exception hooks."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import unittest
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import MagicMock, patch

from utils.logger import setup_logging


class TestLogging(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_setup_logging_creates_rotating_handler_with_thread_name(self) -> None:
        """Verify setup_logging creates RotatingFileHandler with threadName in format."""
        with patch.dict(os.environ, {"AUDIX_DEBUG": ""}):
            setup_logging(log_dir=self.temp_dir)

        root = logging.getLogger()
        file_handlers = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
        self.assertGreater(len(file_handlers), 0)

        rfh = file_handlers[0]
        fmt_str = getattr(rfh.formatter, "_fmt", "") or ""
        self.assertIn("%(threadName)s", fmt_str)

        test_logger = logging.getLogger("audix.test")
        test_logger.info("Test message for logging verification")

        for h in root.handlers:
            h.flush()

        log_file = self.temp_dir / "audix.log"
        self.assertTrue(log_file.exists())
        content = log_file.read_text(encoding="utf-8")
        self.assertIn("Test message for logging verification", content)
        self.assertIn("MainThread", content)

    def test_setup_logging_debug_level_env_var(self) -> None:
        """Verify AUDIX_DEBUG=1 configures DEBUG log level."""
        with patch.dict(os.environ, {"AUDIX_DEBUG": "1"}):
            setup_logging(log_dir=self.temp_dir)
            root = logging.getLogger()
            self.assertEqual(root.level, logging.DEBUG)

    def test_excepthooks_log_critical_without_terminating(self) -> None:
        """Verify sys.excepthook and threading.excepthook log at CRITICAL level."""
        from utils.logger import _sys_excepthook, _thread_excepthook

        with patch("utils.logger._logger.critical") as mock_crit:
            try:
                raise ValueError("Simulated unhandled error")
            except ValueError as exc:
                _sys_excepthook(type(exc), exc, exc.__traceback__)
            mock_crit.assert_called_once()
            self.assertIn("Unhandled system exception", mock_crit.call_args[0][0])

        with patch("utils.logger._logger.critical") as mock_crit_thread:
            try:
                raise RuntimeError("Simulated thread error")
            except RuntimeError as exc:
                args = MagicMock()
                args.thread.name = "worker-thread-test"
                args.exc_type = type(exc)
                args.exc_value = exc
                args.exc_traceback = exc.__traceback__
                _thread_excepthook(args)
            mock_crit_thread.assert_called_once()
            self.assertIn("worker-thread-test", mock_crit_thread.call_args[0][1])


if __name__ == "__main__":
    unittest.main()

    def test_setup_logging_updates_existing_handlers_on_debug_config(self) -> None:
        """Second setup_logging(config) with logging.debug=True upgrades existing handlers to DEBUG."""
        import logging
        from unittest.mock import MagicMock

        from utils.logger import setup_logging

        with tempfile.TemporaryDirectory() as tmp:
            setup_logging(log_dir=tmp, default_level=logging.INFO)
            cfg = MagicMock()
            cfg.get.return_value = True
            setup_logging(config=cfg, log_dir=tmp, default_level=logging.INFO)
            root = logging.getLogger()
            self.assertEqual(root.level, logging.DEBUG)
            for h in root.handlers:
                if isinstance(h, logging.StreamHandler):
                    self.assertEqual(h.level, logging.DEBUG)

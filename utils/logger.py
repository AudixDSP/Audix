"""Logging setup kept out of real-time callback paths."""
import logging


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

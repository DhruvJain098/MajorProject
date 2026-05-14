"""
LexAI — Centralized Logging Configuration

Import this module early in app.py to configure logging for all backend modules.
Provides both console (colored) and file (detailed) handlers.

Usage:
    import log_config  # at the top of app.py — that's it
"""

import logging
import os
import sys

LOG_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(LOG_DIR, "lexai.log")

# ── Format ──────────────────────────────────────────────
CONSOLE_FMT = "[%(asctime)s] [%(name)s] %(levelname)s -- %(message)s"
FILE_FMT = "[%(asctime)s] [%(name)s] %(levelname)s -- %(message)s  (%(filename)s:%(lineno)d)"
DATE_FMT = "%Y-%m-%d %H:%M:%S"


def setup_logging():
    """Configure root logger with console + file handlers."""
    root = logging.getLogger()

    # Avoid duplicate handlers on reload
    if any(isinstance(h, logging.FileHandler) for h in root.handlers):
        return

    root.setLevel(logging.DEBUG)

    # ── Console handler (INFO+) ──
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(CONSOLE_FMT, datefmt=DATE_FMT))
    # Prevent Unicode errors on Windows cp1252 console
    if hasattr(console.stream, 'reconfigure'):
        try:
            console.stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    root.addHandler(console)

    # ── File handler (DEBUG+) — persistent detailed log ──
    try:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(FILE_FMT, datefmt=DATE_FMT))
        root.addHandler(file_handler)
    except OSError as e:
        logging.warning(f"Could not create log file {LOG_FILE}: {e}")

    # Quiet down noisy third-party loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("watchfiles").setLevel(logging.WARNING)

    logging.info("Logging initialized -- console (INFO) + file (DEBUG) -> %s", LOG_FILE)


# Auto-configure on import
setup_logging()

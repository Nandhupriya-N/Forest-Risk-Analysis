"""
WildfireIQ – Utility Functions & Resource Management (src/utils.py)
"""

import os
import sys
import time
import json
import logging
from contextlib import contextmanager
from pathlib import Path
import psutil

# Ensure logs dir exists
LOG_DIR = Path(__file__).resolve().parent.parent / "outputs" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "wildfireiq_pipeline.log"

# Logger setup
logger = logging.getLogger("WildfireIQ")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(ch)


def get_system_hardware_info():
    """Returns genuine current system resource statistics."""
    cpu_count = psutil.cpu_count(logical=True)
    cpu_freq = psutil.cpu_freq()
    freq_mhz = cpu_freq.current if cpu_freq else 0
    ram = psutil.virtual_memory()
    disk = psutil.disk_usage(".")

    return {
        "cpu_logical_cores": cpu_count,
        "cpu_frequency_mhz": round(freq_mhz, 1),
        "total_ram_gb": round(ram.total / (1024 ** 3), 2),
        "available_ram_gb": round(ram.available / (1024 ** 3), 2),
        "used_ram_percent": ram.percent,
        "free_disk_gb": round(disk.free / (1024 ** 3), 2),
        "python_version": sys.version.split()[0],
        "platform": sys.platform
    }


@contextmanager
def timer(section_name: str):
    """Context manager for timing code execution blocks."""
    start = time.time()
    logger.info(f"Starting {section_name}...")
    try:
        yield
    finally:
        elapsed = time.time() - start
        logger.info(f"Finished {section_name} in {elapsed:.2f} seconds.")


def save_json(data: dict, filepath: Path or str):
    """Safely write JSON file with indentation."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def load_json(filepath: Path or str) -> dict:
    """Safely load JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

import sys
from pathlib import Path


LOG_FILE = Path(__file__).with_name("logfile.txt")


class _Tee:
    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary

    def write(self, message):
        self.primary.write(message)
        self.primary.flush()
        self.secondary.write(message)
        self.secondary.flush()

    def flush(self):
        self.primary.flush()
        self.secondary.flush()


def enable_logging() -> None:
    log_handle = open(LOG_FILE, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_handle)
    sys.stderr = _Tee(sys.__stderr__, log_handle)

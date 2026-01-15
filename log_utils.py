from __future__ import annotations

from datetime import datetime
from pathlib import Path


def get_run_logger(save_dir: str, filename: str = "run.log"):
    """Create a simple line-based logger that writes to SAVE_DIR/filename."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    log_path = path / filename

    def _log(msg: str, *, also_print: bool = True) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        log_path.open("a", encoding="utf-8").write(line + "\n")
        if also_print:
            print(line)

    return _log


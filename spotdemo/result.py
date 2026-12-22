"""Write the outcome of a check script as JSON."""

import json
from pathlib import Path

import numpy as np


def _plain(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"cannot write {type(value).__name__} to a result file")


def write_result(name: str, passed: bool, metrics: dict, root: Path = Path("results")) -> int:
    """Write results/<name>.json and return the process exit code."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"passed": bool(passed), "metrics": metrics}, default=_plain, indent=2, ensure_ascii=False)
    (root / f"{name}.json").write_text(text + "\n")
    print(f"[{name}] {'PASS' if passed else 'FAIL'} {text}", flush=True)
    return 0 if passed else 1

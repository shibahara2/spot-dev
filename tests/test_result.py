import json

import numpy as np

from spotdemo.result import write_result


def test_write_result_returns_exit_code_and_writes_json(tmp_path):
    assert write_result("walk", True, {"x": 1.5}, root=tmp_path) == 0
    assert json.loads((tmp_path / "walk.json").read_text()) == {"passed": True, "metrics": {"x": 1.5}}
    assert write_result("walk", False, {}, root=tmp_path) == 1


def test_write_result_accepts_numpy_scalars(tmp_path):
    write_result("a", True, {"x": np.float32(0.5)}, root=tmp_path)
    assert json.loads((tmp_path / "a.json").read_text())["metrics"]["x"] == 0.5

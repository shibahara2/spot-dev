import json

import numpy as np
from PIL import Image

from spotdemo.building import POINTS
from spotdemo.track_plot import draw_track


def test_track_and_box_are_drawn_where_they_belong(tmp_path):
    (tmp_path / "m.pgm").write_bytes(b"P5\n400 300\n255\n" + bytes([254]) * 120000)
    (tmp_path / "m.yaml").write_text(
        "image: m.pgm\nmode: trinary\nresolution: 0.05\norigin: [-2.0, -2.5, 0]\nnegate: 0\n"
        "occupied_thresh: 0.65\nfree_thresh: 0.25\n"
    )
    home = POINTS["home"]
    (tmp_path / "m_origin.json").write_text(json.dumps({"x": home.x, "y": home.y, "yaw": 0.0}))
    n = 50
    truth = {
        "t": np.arange(n) * 0.1,
        "x": np.linspace(1.5, 9.5, n),
        "y": np.full(n, 2.0),
        "yaw": np.zeros(n),
        "boxes": np.array([[1.0, 12.0, 6.0, 0.4, 1.0, 1.0, 0.8]]),
    }
    draw_track(tmp_path / "m.yaml", truth, tmp_path / "out.png", scale=1)
    picture = np.array(Image.open(tmp_path / "out.png").convert("RGB")).astype(int)

    def at(x, y):
        """Building coordinates to the pixel; row 0 is the top."""
        return picture[300 - 1 - int((y - home.y + 2.5) / 0.05), int((x - home.x + 2.0) / 0.05)]

    assert at(5.5, 2.0)[2] > at(5.5, 2.0)[0] + 50  # blue track
    assert at(12.0, 6.0)[0] > at(12.0, 6.0)[2] + 50  # orange box
    assert tuple(at(5.5, 6.0)) == (254, 254, 254)

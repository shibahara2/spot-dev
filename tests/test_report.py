from mission.report import render
from mission.tools import Record


def meter(value=62.5, **changes):
    fields = {"t": 1.0, "kind": "meter", "target": "transformer_1_temp", "ok": True, "value": value, "unit": "°C",
              "limit": 80, "abnormal": False, "reason": None, "picture": b"png"}  # fmt: skip
    return Record(**(fields | changes))


def row(html, label):
    return next(line for line in html.split("<tr") if label in line)


def test_a_skipped_target_is_shown_as_not_inspected():
    html = render([meter()], "異常なし", None, [], "GPU")
    assert "未点検" in row(html, "配電盤 電流計") and "未点検" not in row(html, "変圧器1 温度計")


def test_numbers_come_from_the_records():
    line = row(render([meter()], "ふつう", None, [], "GPU"), "変圧器1 温度計")
    assert "62.5 °C" in line and "80 °C" in line and "正常" in line


def test_the_abnormal_is_counted_and_marked():
    html = render([meter(91.0, abnormal=True)], None, "所見は条件を満たさなかったため省略", [], "GPU")
    assert "異常 1件" in html and "異常" in row(html, "変圧器1 温度計") and "省略" in html


def test_failures_say_why():
    html = render([meter(None, ok=False, reason="not_found")], None, None, [], "GPU")
    assert "見つからない" in row(html, "変圧器1 温度計")
    html = render([meter(None, ok=True, reason="unreadable")], None, None, [], "GPU")
    assert "読み取り不可" in row(html, "変圧器1 温度計")


def test_the_later_record_counts():
    html = render([meter(None, ok=False, reason="not_found"), meter(50.0, t=9.0)], None, None, [], "GPU")
    assert "50.0 °C" in row(html, "変圧器1 温度計")


def test_the_vlm_cannot_inject_html():
    html = render([], "<script>alert(1)</script>", None, [], "<b>GPU</b>")
    assert "<script>" not in html and "&lt;script&gt;" in html and "<b>GPU" not in html


def test_it_says_what_is_not_real():
    html = render([], None, None, [], "GPU")
    assert "シミュレーション" in html and "擬似" in html


def test_an_abnormal_value_stays_whatever_comes_later():
    hot = meter(91.0, abnormal=True)
    for later in (meter(None, ok=False, reason="timeout", t=9.0), meter(None, reason="unreadable", t=9.0), meter(62.0, t=9.0)):
        html = render([hot, later], None, None, [], "GPU")
        assert "異常 1件" in html and "91.0 °C" in row(html, "変圧器1 温度計")


def test_a_value_stays_when_a_later_reading_fails():
    html = render([meter(50.0), meter(None, reason="disagree", t=9.0)], None, None, [], "GPU")
    assert "50.0 °C" in row(html, "変圧器1 温度計")


def test_a_value_near_the_limit_is_to_be_checked_whatever_comes_later():
    html = render([meter(80.0, near=True), meter(70.0, t=9.0)], None, None, [], "GPU")
    assert "要確認 1件" in html and "異常 0件" in html
    assert "要確認" in row(html, "変圧器1 温度計") and "80.0 °C" in row(html, "変圧器1 温度計")
    html = render([meter(80.0, near=True), meter(91.0, abnormal=True, t=9.0)], None, None, [], "GPU")
    assert "異常 1件" in html and "要確認 0件" in html

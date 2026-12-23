"""The inspection report: one HTML file. Numbers and verdicts come from the records, never from the VLM's words."""

import base64
from html import escape

from mission.tools import UNREAD, Record, label
from spotdemo.meters import METERS, meters_on
from spotdemo.thermal import EQUIPMENT, equipment_on
from spotdemo.verdict import deciding

REASONS = {
    "not_found": "計器が見つからない",
    "not_seen": "設備の正面が十分に見えない",
    "arm_failed": "アームが動かない",
    "camera_down": "カメラの映像が来ない",
    "timeout": "時間切れ",
    "unreachable": "到達できない",
    "off_target": "停止位置が外れた",
    "still_moving": "停止できない",
    "navigation_down": "経路計画が応答しない",
    "fell": "転倒",
    "localization_lost": "自己位置を見失った",
    "panel_not_found": "エレベーターの操作盤が見つからない",
    "button_failed": "エレベーターのボタンが点灯しない",
    "door_missed": "エレベーターに乗れなかった",
    "door_timeout": "エレベーターの扉が開かない",
    "car_blocked": "エレベーターの中に入れない",
    "exit_blocked": "エレベーターから出られない",
    "wrong_floor": "別の階に着いた",
}
HEAD = "<tr><th>対象</th><th>項目</th><th class=num>値</th><th class=num>上限</th><th>判定</th></tr>"
STYLE = """body{font-family:system-ui,"Noto Sans CJK JP","Hiragino Sans",sans-serif;max-width:960px;margin:2rem auto;
padding:0 1rem;color:#1c2733;background:#fff;line-height:1.7}h1{font-size:1.6rem;margin:.2rem 0}h2{font-size:1.15rem;
margin-top:2rem}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #d5dce3;padding:.5rem .6rem;
text-align:left}.num{text-align:right;font-variant-numeric:tabular-nums}.bad{color:#b3261e;font-weight:700}
.unknown,.check{color:#8a5a00;font-weight:700}.tag{display:inline-block;background:#1c2733;color:#fff;padding:.1rem .6rem;
font-size:.85rem}.pictures{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:1rem}
figure{margin:0}img{width:100%}figcaption,.small{font-size:.85rem;color:#51606f}"""


def _verdict(record: Record | None) -> tuple[str, str]:
    """Text and style of the last column."""
    if record is None:
        return "未点検", "unknown"
    if not record.ok:
        return f"点検できず（{REASONS.get(record.reason, record.reason)}）", "unknown"
    if record.reason in UNREAD:
        return "読み取り不可", "unknown"
    if record.abnormal:
        return "異常", "bad"
    return ("要確認", "check") if record.near else ("正常", "")


def _row(kind: str, target: str, record: Record | None) -> str:
    text, style = _verdict(record)
    value = f"{record.value:.1f} {record.unit}" if record and record.value is not None else "－"
    if kind == "meter":
        what, limit = "計器の読み取り（VLM）", f"{METERS[target].limit:g} {METERS[target].unit}"
    else:
        what, limit = "最高温度（擬似熱画像、正面のみ）", f"{EQUIPMENT[target].limit_c:g} °C"
    cells = f"<td>{escape(label(target))}</td><td>{what}</td><td class=num>{escape(value)}</td><td class=num>{limit}</td>"
    return f"<tr>{cells}<td class='{style}'>{escape(text)}</td></tr>"


def _pictures(records: list[Record]) -> str:
    kinds = {"meter": "計器", "thermal": "擬似熱画像", "photo": "写真"}
    out = []
    for r in records:
        if r.picture:
            data = base64.b64encode(r.picture).decode()
            caption = f"{escape(label(r.target))}（{kinds[r.kind]}）"
            out.append(f"<figure><img src='data:image/png;base64,{data}' alt='{caption}'><figcaption>{caption}</figcaption></figure>")
    return "".join(out) or "<p>なし</p>"


def render(records: list[Record], findings: str | None, note: str | None, calls: list, place: str,
           floors: tuple[int, ...] = (1,)) -> str:  # fmt: skip
    """calls are vlm.client.Call; place names where the VLM runs."""
    last = deciding(records)
    by_floor = {n: [("meter", name) for name in meters_on((n,))] + [("thermal", name) for name in equipment_on((n,))]
                for n in floors}  # fmt: skip
    wanted, tables = [key for keys in by_floor.values() for key in keys], ""
    for n, keys in by_floor.items():
        rows = "".join(_row(*key, last.get(key)) for key in keys)
        tables += f"<h3>{n}階</h3>" if len(floors) > 1 else ""
        tables += f"<table>{HEAD}{rows}</table>\n"
    bad = sum(bool(last.get(k) and last[k].abnormal) for k in wanted)
    near = sum(_verdict(last.get(k))[1] == "check" for k in wanted)
    open_ = sum(_verdict(last.get(k))[1] == "unknown" for k in wanted)
    seconds = sorted(c.seconds for c in calls if not c.error)
    speed = f"、応答時間の中央値 {seconds[len(seconds) // 2]:.1f} 秒" if seconds else ""
    sent = sum(c.sent_bytes for c in calls) / 1024
    words = f"<p>{escape(findings)}</p><p class=small>この文章はVLMが書いた。</p>" if findings else f"<p>{escape(note or 'なし')}</p>"
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>変電所巡視 点検報告書</title><style>{STYLE}</style></head><body>
<span class=tag>シミュレーション</span>
<h1>変電所巡視 点検報告書（{'、'.join(f'{n}階' for n in floors)}）</h1>
<p><span class='{"bad" if bad else ""}'>異常 {bad}件</span>、<span class='{"check" if near else ""}'>要確認 {near}件</span>、判定できなかった項目 {open_}件</p>
<h2>点検結果</h2>
{tables}<p class=small>値と判定は測定の記録から自動で入る。「要確認」は、上限以下だが、計器の読み取り誤差（範囲の5%）を考えると超えているかもしれない値。上限との比較は計算で行い、VLMは使わない。熱画像は、設定した温度から作った擬似画像。</p>
<h2>所見</h2>{words}
<h2>写真</h2><div class=pictures>{_pictures(records)}</div>
<h2>推論</h2><p>推論の場所: {escape(place)}。呼び出し {len(calls)} 回{speed}、送信 {sent:.0f} KB。</p>
</body></html>
"""

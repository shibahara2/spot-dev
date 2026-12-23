"""Which part of a recorded run a film shows, how fast, and with what words. No Chrome, no ffmpeg."""

from collections.abc import Iterator
from dataclasses import dataclass

from screen.story import LIFT_STEPS, TO_THE_LIFT

FPS = 25
MAP_SPEED, REPORT_S = 8, 10
OPENING_S = 3.0
DECIDING = "VLMが結果を見て、次の作業を判断する"
CAPTIONS = {
    "read_meter": "手先カメラで計器を撮影し、VLMが値を読む",
    "check_thermal": "熱画像（擬似）で過熱を調べる",
    "go_to": "地図とLiDARで自分の位置を求め、経路を計算して歩く",
    "change_floor": "アームでボタンを押し、エレベーターで別の階へ",
    "return_home": "巡視を終え、出発地点へ戻る",
    "list_points": "指示をVLMが読み、点検する対象を調べる",
    "report": "測定の記録から報告書を作る",
    "capture": "手先カメラで撮影する",
    "press_button": "アームでボタンを押す",
}


@dataclass(frozen=True)
class Cut:
    """begin and end in simulated seconds."""

    begin: float
    end: float
    speed: int
    caption: str


def _shown(tool: dict, result: dict, seen: set[str], detour: bool) -> tuple[int, str]:
    name, first = tool["name"], tool["name"] not in seen
    caption = CAPTIONS.get(name, "")
    if name == "read_meter":
        return (1 if first else 4), caption
    if name == "check_thermal":
        if result.get("overheated"):
            return 2, "熱画像（擬似）で過熱を調べる：異常を見つけた"
        return (2 if first else 8), caption
    if name == "go_to":
        return (4, "通路に置かれた箱をLiDARで見つけ、よけて通る") if detour else (8, caption)
    if name == "change_floor":
        return (2 if first else 8), caption
    return {"return_home": 16}.get(name, 1), caption


def cuts(events: list[dict], crate_after: str | None = "transformer_1") -> list[Cut]:
    """The whole mission. The crate is put in the way when the robot leaves the point crate_after."""
    found: list[Cut] = []
    seen: set[str] = set()
    tool, steps, rode, at = None, [], False, None
    for event in events:
        kind = event["event"]
        if kind == "tool":
            begin = found[-1].end if found else max(event["t"] - OPENING_S, 0.0)
            found.append(Cut(begin, event["t"], 1, DECIDING if len(found) else CAPTIONS["list_points"]))
            tool, steps, rode = event, [], False
        elif kind == "ride":
            rode = True
        elif kind == "step":
            steps.append(event)
        elif kind == "result" and tool:
            walks = tool["name"] == "go_to"
            speed, caption = _shown(tool, event["result"], seen, walks and at is not None and at == crate_after)
            if rode and tool["name"] == "return_home":
                caption = "巡視を終え、エレベーターで1階へ戻って出発地点へ"
            moments = [(tool["t"], caption)]
            if tool["name"] == "change_floor" and steps:
                moments = [(tool["t"], TO_THE_LIFT)] + [(s["t"], LIFT_STEPS[s["step"]]) for s in steps]
            ends = [t for t, _ in moments[1:]] + [event["t"]]
            found += [Cut(begin, end, speed, words) for (begin, words), end in zip(moments, ends, strict=True)]
            seen.add(tool["name"])
            at = tool["arguments"].get("point") if walks else at
            tool = None
    return [c for c in found if c.end > c.begin]


def map_cut(states: list[dict]) -> Cut:
    return Cut(states[0]["t"], states[-1]["t"], MAP_SPEED, "はじめに建物を歩き、LiDARで地図を作る")


def frames(states: list[dict], shown: list[Cut]) -> Iterator[tuple[int, dict]]:
    """For every picture of the film: which state, and what the film adds to it."""
    length, i, k = 0.0, 0, 0
    for cut in shown:
        begin, length = length, length + (cut.end - cut.begin) / cut.speed
        while k < round(length * FPS):
            t = cut.begin + (k / FPS - begin) * cut.speed
            while i + 1 < len(states) and states[i + 1]["t"] <= t + 1e-6:
                i += 1
            yield i, {"caption": cut.caption, "speed": cut.speed}
            k += 1

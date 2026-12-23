"""What the screen says about a mission, told from its diary (results/<name>_mission.jsonl). No ROS, no simulator.

Every sentence comes from the running tool and its results; the VLM writes none of them.
"""

from statistics import median

from mission.report import REASONS
from mission.tools import POINT_LABELS, label
from vlm.client import SAME_PC

ROBOT = "ロボット側"
TITLES = {
    "list_points": "点検対象の確認",
    "go_to": "移動",
    "read_meter": "検針",
    "check_thermal": "過熱の確認",
    "capture": "撮影",
    "change_floor": "階の移動",
    "press_button": "ボタン押し",
    "return_home": "出発地点へ帰る",
    "report": "報告書",
}
WALKING = "自己位置推定、経路計画、障害物の回避"
TO_THE_LIFT = "エレベーターの前まで歩く"
DOING = {
    "list_points": "登録済みの点検対象を返す",
    "go_to": WALKING,
    "return_home": WALKING,
    "read_meter": "手先カメラで撮影し、VLMが値を読む",
    "check_thermal": "熱画像（擬似）の最高温度をしきい値と比べる",
    "capture": "手先カメラで撮影する",
    "press_button": "ボタンの位置を画像と深度で求めて押す",
    "report": "測定の記録から報告書を作る",
    "change_floor": TO_THE_LIFT,
}
LIFT_STEPS = {
    "call": "呼びボタンの位置を画像と深度で求め、アームで押す",
    "board": "扉が開いたことをLiDARで確かめて乗る",
    "choose": "かごの中で行き先のボタンを押す",
    "ride": "昇降中（移動の指令を止めている）",
    "leave": "降りて、その階の地図に切り替える",
}
TROUBLE = REASONS | {
    "not_here": "その場所にいない",
    "other_floor": "別の階にある",
    "in_car": "エレベーターの中にいる",
    "gave_up": "続けて失敗したため中止",
    "robot_down": "転倒している",
    "bad_arguments": "使い方の誤り",
    "no_numbers": "書き直し（所見に数値は書かない）",
    "abnormal_not_mentioned": "書き直し（異常の記載もれ）",
}
ENDINGS = {
    "vlm_down": "VLMが応答しないため、その場で停止した",
    "no_vision": "VLMが画像を扱えないため、巡視を始めない",
    "no_tools": "VLMがtoolを使えないため、巡視を始めない",
    "broken": "シミュレーションか移動の仕組みが止まったため、デモを中断した",
}
SILENT = "VLMが応答しないため、停止する"


def _object(arguments: dict | None) -> str:
    given = arguments or {}
    if "point" in given:
        return POINT_LABELS.get(given["point"], "")
    if "target" in given:
        return label(given["target"])
    if "floor" in given:
        return f"{given['floor'][0]}階"
    return ""


def _outcome(name: str, result: dict) -> tuple[str, str]:
    """Words and style: ok, bad, check, unknown."""
    if not result.get("ok"):
        return TROUBLE.get(result.get("reason"), "できなかった"), "unknown"
    if name == "read_meter":
        if not result.get("readable"):
            return "読み取り不可", "unknown"
        value = f"{result['value']:.1f} {result['unit']}"
        if result["over_limit"]:
            return f"{value} 異常", "bad"
        return (f"{value} 要確認", "check") if result["near_limit"] else (f"{value} 正常", "ok")
    if name == "check_thermal":
        value = f"最高 {result['max_c']:.1f} °C"
        return (f"{value} 異常", "bad") if result["overheated"] else (f"{value} 正常", "ok")
    return {"go_to": "到着", "return_home": "到着", "change_floor": "到着", "report": "作成"}.get(name, "完了"), "ok"


class Story:
    """feed() it every event of the diary in turn; state() is what to show now."""

    def __init__(self) -> None:
        self._begin(None)

    def _begin(self, start: dict | None) -> None:
        self._start = start or {}
        self._tools: list[dict] = []
        self._running: str | None = None
        self._step: str | None = None
        self._ended: str | None = None
        self._silent = False  # the last question to the VLM got no answer
        self._calls: list[dict] = []
        self._floor: int | None = 1

    def feed(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "start":
            self._begin(event)
        elif kind == "vlm":
            self._calls.append(event)
            self._silent = bool(event["error"]) and event["purpose"] != "check"
        elif kind == "tool":
            self._running, self._step = event["name"], None
            text = " ".join(filter(None, (TITLES.get(event["name"], "不明な操作"), _object(event["arguments"]))))
            self._tools.append({"text": text, "result": None, "style": "", "t": event.get("t")})
        elif kind == "step":
            self._step = event["step"]
        elif kind == "ride":
            self._floor = event["to"] if event["reason"] is None else self._floor
            self._step = None
        elif kind == "result":
            self._running = self._step = None
            if self._tools:
                words, style = _outcome(event["name"], event["result"])
                self._tools[-1] |= {"result": words, "style": style}
        elif kind == "end":
            self._ended, self._running = event["ended"], None
            if self._tools and self._tools[-1]["result"] is None:
                self._tools[-1] |= {"result": "中断", "style": "unknown"}

    def _now(self) -> tuple[str, str]:
        """What is being done, and where that is computed."""
        vlm = f"VLM（{self._start.get('place', '')}）"
        if self._ended:
            return ENDINGS.get(self._ended, "巡視を終えた"), ROBOT
        if self._silent:
            return SILENT, ROBOT
        if self._running:
            if self._step:
                return LIFT_STEPS[self._step], ROBOT
            doing = DOING.get(self._running, "要求を確かめる")
            return doing, f"{ROBOT} ＋ {vlm}" if self._running == "read_meter" else ROBOT
        if not self._start:
            return "準備中", ROBOT
        if not self._tools:
            return "指示を読み、最初の作業を判断", vlm
        return "結果を見て、次の作業を判断", vlm

    def _vlm(self) -> dict:
        place, good = self._start.get("place"), [c["seconds"] for c in self._calls if not c["error"]]
        return {
            "place": place,
            "offloaded": bool(place) and place != SAME_PC,
            "model": self._start.get("model"),
            "calls": len(self._calls),
            "last_s": good[-1] if good else None,
            "median_s": median(good) if good else None,
            "sent_kb": sum(c["sent_bytes"] for c in self._calls) / 1024,
            "received_kb": sum(c["received_bytes"] for c in self._calls) / 1024,
            "tokens": sum((c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0) for c in self._calls),
        }

    def state(self) -> dict:
        doing, where = self._now()
        return {
            "instruction": self._start.get("instruction"),
            "tools": [dict(row) for row in self._tools],
            "running": self._running,
            "step": self._step,
            "doing": doing,
            "where": where,
            "vlm": self._vlm(),
            "floor": self._floor,
            "ended": self._ended,
            "error": ENDINGS.get(self._ended) if self._ended else SILENT if self._silent else None,
        }

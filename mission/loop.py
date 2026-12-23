"""The mission: the VLM decides what to do next, one tool at a time, until there is a report."""

import json
from collections.abc import Callable

from mission.tools import Toolbox
from vlm.check import check
from vlm.client import VlmClient, VlmDown

MAX_CALLS = 40
MAX_CALLS_TWO_FLOORS = 70
SYSTEM = (
    "あなたは変電所の巡視ロボットです。必ずtoolsだけで作業します。"
    "最初にlist_pointsで対象を確かめ、指示された範囲のすべての計器と設備を点検します。"
    "toolが失敗したら理由を見て、続けられる点検を続けます。値を推測しません。"
    "終わったら出発地点へ戻り、reportで所見を書きます。"
    "所見には数値を書かず、異常のあった対象、上限に近く確認が要る対象（near_limit）、点検できなかった対象を名前で挙げます。"
)
TWO_FLOORS = (
    "点検対象は2つの階にあります。別の階へはchange_floorで移動し、1つの階の点検をすべて終えてから次の階へ移ります。"
    "change_floorが失敗したら、もう一度試すか、行ける階の点検を終えて報告します。"
)
NUDGE = "報告書がまだです。toolsで続けてください。"


def _said(message: dict, turn: int) -> tuple[dict, list[tuple[str, str]]]:
    """What of the server's message belongs in the next request, and the calls in it as (name, arguments).

    Servers differ: an id may be missing, arguments may be an object. Arguments that are not JSON go back as {},
    since a server that parses them again would refuse the whole conversation.
    """
    asked, clean = [], []
    calls = message.get("tool_calls")
    for i, call in enumerate(calls if isinstance(calls, list) else []):
        call = call if isinstance(call, dict) else {}
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name, given = str(function.get("name") or "unknown"), function.get("arguments") or "{}"
        given = given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)
        asked.append((name, given))
        try:
            sound = isinstance(json.loads(given), dict)
        except ValueError:
            sound = False
        clean.append({"id": str(call.get("id") or f"call_{turn}_{i}"), "type": "function",
                      "function": {"name": name, "arguments": given if sound else "{}"}})  # fmt: skip
    said = {"role": "assistant", "content": message.get("content") or ""} | ({"tool_calls": clean} if clean else {})
    return said, asked


def run(instruction: str, client: VlmClient, toolbox: Toolbox, log: Callable[[dict], None],
        max_calls: int | None = None) -> str:  # fmt: skip
    """Returns how it ended: reported, tool_limit, no_report, vlm_down, no_vision, no_tools."""
    log({"event": "start", "instruction": instruction, "place": client.place, "model": client.model})
    problem = check(client)
    if problem:
        return _end(problem.split(":")[0], log, problem)
    max_calls = max_calls or (MAX_CALLS if len(toolbox.floors) == 1 else MAX_CALLS_TWO_FLOORS)
    try:
        ended = _converse(instruction, client, toolbox, log, max_calls)
    except VlmDown as down:
        toolbox.robot.stow()
        return _end("vlm_down", log, str(down))
    if ended != "reported":
        toolbox.call("return_home", "{}")
        toolbox.close({"tool_limit": "toolの呼び出しが上限に達したため、所見なし", "no_report": "VLMが所見を書かなかった"}[ended])
    return _end(ended, log)


def _end(ended: str, log: Callable[[dict], None], detail: str | None = None) -> str:
    log({"event": "end", "ended": ended, "detail": detail})
    return ended


def _converse(instruction, client, toolbox, log, max_calls) -> str:
    messages = [{"role": "system", "content": SYSTEM + (TWO_FLOORS if len(toolbox.floors) > 1 else "")}, {"role": "user", "content": instruction}]
    used, nudged = 0, False
    while True:
        message, asked = _said(client.chat(messages, "mission", tools=toolbox.schema), len(messages))
        messages.append(message)
        if message["content"]:
            log({"event": "says", "text": message["content"]})
        if not asked:
            if nudged:
                return "no_report"
            nudged = True
            messages.append({"role": "user", "content": NUDGE})
        for i, call in enumerate(message.get("tool_calls", [])):
            if i == 0:
                used += 1
                result = toolbox.call(*asked[0])
            else:
                result = {"ok": False, "reason": "one_at_a_time"}
            content = json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        if toolbox.reported:
            return "reported"
        if used >= max_calls:
            return "tool_limit"

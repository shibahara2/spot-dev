"""The mission: the VLM decides what to do next, one tool at a time, until there is a report."""

import json
from collections.abc import Callable

from mission.tools import Toolbox
from vlm.check import check
from vlm.client import VlmClient, VlmDown

MAX_CALLS = 40
SYSTEM = (
    "あなたは変電所の巡視ロボットです。必ずtoolsだけで作業します。"
    "最初にlist_pointsで対象を確かめ、指示された範囲のすべての計器と設備を点検します。"
    "toolが失敗したら理由を見て、続けられる点検を続けます。値を推測しません。"
    "終わったら出発地点へ戻り、reportで所見を書きます。"
    "所見には数値を書かず、異常のあった対象と、点検できなかった対象を名前で挙げます。"
)
NUDGE = "報告書がまだです。toolsで続けてください。"


def _said(message: dict) -> dict:
    """Only the parts of the server's message that belong in the next request."""
    calls = message.get("tool_calls") or []
    return {"role": "assistant", "content": message.get("content") or ""} | ({"tool_calls": calls} if calls else {})


def run(instruction: str, client: VlmClient, toolbox: Toolbox, log: Callable[[dict], None],
        max_calls: int = MAX_CALLS) -> str:  # fmt: skip
    """Returns how it ended: reported, tool_limit, no_report, vlm_down, no_vision, no_tools."""
    log({"event": "start", "instruction": instruction, "place": client.place, "model": client.model})
    problem = check(client)
    if problem:
        return _end(problem.split(":")[0], log, problem)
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
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]
    used, nudged = 0, False
    while True:
        message = _said(client.chat(messages, "mission", tools=toolbox.schema))
        messages.append(message)
        if message["content"]:
            log({"event": "says", "text": message["content"]})
        calls = message.get("tool_calls", [])
        if not calls:
            if nudged:
                return "no_report"
            nudged = True
            messages.append({"role": "user", "content": NUDGE})
        for i, call in enumerate(calls):
            if i == 0:
                used += 1
                result = toolbox.call(call["function"]["name"], call["function"]["arguments"])
            else:
                result = {"ok": False, "reason": "one_at_a_time"}
            content = json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        if toolbox.reported:
            return "reported"
        if used >= max_calls:
            return "tool_limit"

"""Does the server configured by VLM_URL answer, see pictures, and call tools?  python3 -m vlm.check"""

import io
import json
import sys
import time

from PIL import Image, ImageDraw, ImageFont

from vlm.client import VlmClient, VlmDown, image_part


def _picture() -> bytes:
    image = Image.new("RGB", (256, 256), "white")
    pen = ImageDraw.Draw(image)
    pen.ellipse([16, 16, 240, 240], outline="black", width=6)
    pen.text((128, 128), "42", font=ImageFont.load_default(100), fill="black", anchor="mm")
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


NUMBER = {
    "type": "object",
    "properties": {"number": {"type": ["integer", "null"]}},
    "required": ["number"],
    "additionalProperties": False,
}
TOOL = {
    "type": "function",
    "function": {
        "name": "start_patrol",
        "description": "巡視を始める",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def check(client: VlmClient) -> str | None:
    """None when the server can do the job, otherwise "vlm_down: ...", "no_vision" or "no_tools"."""
    question = [image_part(_picture()), {"type": "text", "text": "画像に書かれている数字を答えてください。"}]
    try:
        reply = client.chat([{"role": "user", "content": "「はい」とだけ答えてください。"}], "check", max_tokens=20)
    except VlmDown as down:
        return f"vlm_down: {down}"
    try:
        reply = client.chat([{"role": "user", "content": question}], "check", schema=NUMBER)
        if json.loads(reply["content"])["number"] != 42:
            return "no_vision"
    except (VlmDown, ValueError, LookupError, TypeError):
        return "no_vision"  # it answers text, so it is the picture that it refuses
    try:
        reply = client.chat([{"role": "user", "content": "巡視を始めてください。"}], "check", tools=[TOOL])
        called = [call["function"]["name"] for call in reply.get("tool_calls") or []]
    except (VlmDown, LookupError, TypeError):
        called = []
    return None if called == ["start_patrol"] else "no_tools"


def main() -> int:
    client = VlmClient.from_env()
    start = time.monotonic()
    problem = check(client)
    print(f"{client.model} @ {client.place}: {problem or 'OK'} ({time.monotonic() - start:.1f} s)")
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main())

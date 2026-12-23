"""A headless Chrome of our own, steered over its debugging port: loads the page, runs scripts in it, takes pictures."""

import base64
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request

from websockets.sync.client import connect

BROWSERS = ("google-chrome", "chromium", "chromium-browser")


def browser() -> str | None:
    """The first browser that is installed."""
    return next((path for name in BROWSERS if (path := shutil.which(name))), None)


class Chrome:
    """Uses a profile that is deleted afterwards, and leaves every other Chrome alone."""

    def __init__(self, size: tuple[int, int] = (1920, 1080)) -> None:
        self._profile = tempfile.TemporaryDirectory(prefix="spotdemo-chrome-", ignore_cleanup_errors=True)
        argv = [browser(), "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self._profile.name}",
                "--hide-scrollbars", "--no-first-run", "--mute-audio", "about:blank"]  # fmt: skip
        self._process = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        port = next(found[1] for line in self._process.stderr if (found := re.search(r"127\.0\.0\.1:(\d+)/", line)))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as reply:
            page = next(p for p in json.load(reply) if p["type"] == "page")
        self._socket, self._sent = connect(page["webSocketDebuggerUrl"], max_size=None), 0
        self._ask("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=1, mobile=False)

    def __enter__(self) -> "Chrome":
        return self

    def __exit__(self, *_) -> None:
        self._socket.close()
        self._process.terminate()
        self._process.wait(10)
        self._process.stderr.close()
        self._profile.cleanup()

    def _ask(self, method: str, **parameters) -> dict:
        self._sent += 1
        self._socket.send(json.dumps({"id": self._sent, "method": method, "params": parameters}))
        while True:
            reply = json.loads(self._socket.recv(timeout=60))
            if reply.get("id") == self._sent:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]

    def run(self, script: str):
        """The value of an expression; a promise is waited for."""
        reply = self._ask("Runtime.evaluate", expression=script, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in reply:
            raise RuntimeError(str(reply["exceptionDetails"])[:500])
        return reply["result"].get("value")

    def open(self, url: str) -> None:
        self._ask("Page.navigate", url=url)
        self.run("""new Promise(done => { const look = () => typeof window.show === 'function' && document.readyState === 'complete'
                 ? document.fonts.ready.then(() => done(true)) : setTimeout(look, 50); look(); })""")

    def picture(self, quality: int = 90) -> bytes:
        return base64.b64decode(self._ask("Page.captureScreenshot", format="jpeg", quality=quality)["data"])

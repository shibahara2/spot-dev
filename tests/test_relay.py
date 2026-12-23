import pytest

from stage2.run import Relay
from tests.test_vlm_client import HELLO, FakeServer
from vlm.client import VlmClient, VlmDown


def test_the_relay_carries_the_vlm_until_it_is_cut():
    server = FakeServer()
    try:
        relay = Relay(server.url)
        client = VlmClient(relay.url, "m", timeout_s=3)
        assert client.chat(HELLO, "test")["content"] == "はい"
        relay.cut()
        with pytest.raises(VlmDown):
            client.chat(HELLO, "test")
        assert VlmClient(server.url, "m").chat(HELLO, "test")["content"] == "はい"  # the real one is untouched
    finally:
        server.close()

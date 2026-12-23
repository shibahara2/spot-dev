import pytest

from stage2.run import Relay, cut_when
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


def test_a_mission_that_ends_before_the_cut_is_not_waited_for():
    class Cable:
        was_cut = False

        def cut(self):
            self.was_cut = True

    cable = Cable()
    assert not cut_when(cable, used=lambda: False, over=lambda: True, timeout=60) and not cable.was_cut
    assert cut_when(cable, used=lambda: True, over=lambda: False, timeout=60) and cable.was_cut

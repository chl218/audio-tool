import pytest

from audio_tool.common import gpu


@pytest.fixture(autouse=True)
def with_a_card(monkeypatch):
    """Every unit test sees an NVIDIA card, whatever the PC has. A test for a PC without one replaces this again."""
    monkeypatch.setattr(gpu, "pick_device", lambda: "cuda")

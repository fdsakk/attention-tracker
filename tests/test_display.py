import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from attention_monitor import AttentionMonitor, AttentionState
from display import Display


def _make_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def display():
    """A single Display instance with the Tk image pipeline stubbed out.

    ``ImageTk.PhotoImage`` is patched so the tests do not depend on a real
    display server and so repeated renders do not allocate Tk image handles.
    """
    with patch("display.ImageTk.PhotoImage", return_value=MagicMock()):
        try:
            d = Display()
        except Exception:  # pragma: no cover - no display available
            pytest.skip("Tk display not available")
        # Tk cannot accept a mocked PhotoImage handle, so neutralise the
        # canvas image update; the rest of render() is exercised normally.
        d._canvas.configure = MagicMock()
        yield d
        d.root.destroy()


def test_render_returns_none(display):
    monitor = AttentionMonitor(cooldown_seconds=10)
    with patch("display.ImageTk.PhotoImage", return_value=MagicMock()):
        result = display.render(_make_frame(), AttentionState.FOCUSED, monitor)
    assert result is None


def test_render_does_not_mutate_input_frame(display):
    monitor = AttentionMonitor(cooldown_seconds=10)
    frame = _make_frame()
    original = frame.copy()
    with patch("display.ImageTk.PhotoImage", return_value=MagicMock()):
        display.render(frame, AttentionState.FOCUSED, monitor)
    np.testing.assert_array_equal(frame, original)


def test_render_accepts_distracted_state(display):
    monitor = AttentionMonitor(cooldown_seconds=10)
    with patch("display.ImageTk.PhotoImage", return_value=MagicMock()):
        display.render(_make_frame(), AttentionState.DISTRACTED, monitor)

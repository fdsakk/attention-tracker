from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from attention_monitor import AttentionState


def _make_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_main_exits_when_camera_unavailable():
    with patch("main.cv2.VideoCapture") as mock_cap_cls:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_cap_cls.return_value = mock_cap
        with pytest.raises(SystemExit) as exc_info:
            import main
            main.main()
        assert exc_info.value.code == 1


def test_main_loop_triggers_browser_when_distracted():
    frame = _make_frame()
    with (
        patch("main.cv2.VideoCapture") as mock_cap_cls,
        patch("main.GazeDetector") as mock_det_cls,
        patch("main.AttentionMonitor") as mock_mon_cls,
        patch("main.BrowserTrigger") as mock_trig_cls,
        patch("main.Display") as mock_display_cls,
    ):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [(True, frame), (False, None)]
        mock_cap_cls.return_value = mock_cap
        mock_det = MagicMock()
        mock_det.analyze.return_value = (False, frame)
        mock_det_cls.return_value = mock_det
        mock_mon = MagicMock()
        mock_mon.update.return_value = AttentionState.DISTRACTED
        mock_mon.is_in_cooldown.return_value = False
        mock_mon_cls.return_value = mock_mon
        mock_trig = MagicMock()
        mock_trig_cls.return_value = mock_trig
        mock_display = MagicMock()
        mock_display.is_running.return_value = True
        mock_display.set_callbacks.side_effect = lambda on_start, _on_stop: on_start()
        mock_display_cls.return_value = mock_display
        import main
        main.main()
        mock_trig.start_sound.assert_called_once()
        mock_trig.open_link.assert_called_once()
        mock_mon.start_cooldown.assert_called_once()


def test_main_loop_no_trigger_when_focused():
    frame = _make_frame()
    with (
        patch("main.cv2.VideoCapture") as mock_cap_cls,
        patch("main.GazeDetector") as mock_det_cls,
        patch("main.AttentionMonitor") as mock_mon_cls,
        patch("main.BrowserTrigger") as mock_trig_cls,
        patch("main.Display") as mock_display_cls,
    ):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [(True, frame), (False, None)]
        mock_cap_cls.return_value = mock_cap
        mock_det = MagicMock()
        mock_det.analyze.return_value = (True, frame)
        mock_det_cls.return_value = mock_det
        mock_mon = MagicMock()
        mock_mon.update.return_value = AttentionState.FOCUSED
        mock_mon_cls.return_value = mock_mon
        mock_trig = MagicMock()
        mock_trig_cls.return_value = mock_trig
        mock_display = MagicMock()
        mock_display.is_running.return_value = True
        mock_display.set_callbacks.side_effect = lambda on_start, _on_stop: on_start()
        mock_display_cls.return_value = mock_display
        import main
        main.main()
        mock_trig.start_sound.assert_not_called()
        mock_trig.open_link.assert_not_called()


def test_main_stops_sound_when_focus_returns():
    frame = _make_frame()
    with (
        patch("main.cv2.VideoCapture") as mock_cap_cls,
        patch("main.GazeDetector") as mock_det_cls,
        patch("main.AttentionMonitor") as mock_mon_cls,
        patch("main.BrowserTrigger") as mock_trig_cls,
        patch("main.Display") as mock_display_cls,
    ):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [(True, frame), (True, frame), (False, None)]
        mock_cap_cls.return_value = mock_cap
        mock_det = MagicMock()
        mock_det.analyze.return_value = (False, frame)
        mock_det_cls.return_value = mock_det
        mock_mon = MagicMock()
        mock_mon.update.side_effect = [AttentionState.DISTRACTED, AttentionState.FOCUSED]
        mock_mon.is_in_cooldown.return_value = False
        mock_mon_cls.return_value = mock_mon
        mock_trig = MagicMock()
        mock_trig_cls.return_value = mock_trig
        mock_display = MagicMock()
        mock_display.is_running.return_value = True
        mock_display.set_callbacks.side_effect = lambda on_start, _on_stop: on_start()
        mock_display_cls.return_value = mock_display
        import main
        main.main()
        mock_trig.start_sound.assert_called_once()
        assert mock_trig.stop_sound.call_count >= 1

from unittest.mock import MagicMock, patch
import browser_trigger
from browser_trigger import BrowserTrigger
import config


def test_open_link_opens_correct_url():
    trigger = BrowserTrigger()
    with patch("browser_trigger.webbrowser.open") as mock_open:
        trigger.open_link()
        mock_open.assert_called_once_with(config.TARGET_URL)


def test_start_sound_uses_first_available_player():
    trigger = BrowserTrigger()
    with (
        patch("browser_trigger.shutil.which") as mock_which,
        patch("browser_trigger.os.path.exists", return_value=True),
        patch("browser_trigger.subprocess.Popen") as mock_popen,
    ):
        mock_which.side_effect = lambda name: "/usr/bin/ffplay" if name == "ffplay" else None
        trigger.start_sound()
        mock_popen.assert_called_once()
        args, kwargs = mock_popen.call_args
        assert args[0] == [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loop",
            "0",
            "-loglevel",
            "quiet",
            config.ALERT_SOUND_PATH,
        ]
        assert kwargs["stdout"] == browser_trigger.subprocess.DEVNULL
        assert kwargs["stderr"] == browser_trigger.subprocess.DEVNULL


def test_start_sound_logs_warning_when_no_player():
    trigger = BrowserTrigger()
    with (
        patch("browser_trigger.os.path.exists", return_value=True),
        patch("browser_trigger.shutil.which", return_value=None),
        patch("browser_trigger.logger.warning") as mock_warning,
    ):
        trigger.start_sound()
        mock_warning.assert_called_once()


def test_start_sound_is_idempotent_when_process_still_running():
    trigger = BrowserTrigger()
    process = MagicMock()
    process.poll.return_value = None
    trigger._sound_process = process

    with patch("browser_trigger.subprocess.Popen") as mock_popen:
        trigger.start_sound()
        mock_popen.assert_not_called()


def test_stop_sound_terminates_running_process():
    trigger = BrowserTrigger()
    process = MagicMock()
    process.poll.return_value = None
    trigger._sound_process = process

    trigger.stop_sound()

    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=0.5)
    assert trigger._sound_process is None

import logging
import os
import shutil
import subprocess
import webbrowser
import config

logger = logging.getLogger(__name__)


class BrowserTrigger:
    def __init__(self) -> None:
        self._sound_process: subprocess.Popen[bytes] | None = None

    def open_link(self) -> None:
        webbrowser.open(config.TARGET_URL)

    def start_sound(self) -> None:
        if self._sound_process is not None and self._sound_process.poll() is None:
            return

        if not os.path.exists(config.ALERT_SOUND_PATH):
            logger.warning("Brak pliku dźwięku: %s", config.ALERT_SOUND_PATH)
            return

        player_commands = (
            ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loop", "0", "-loglevel", "quiet", config.ALERT_SOUND_PATH]),
            ("mpg123", ["mpg123", "--loop", "-1", "-q", config.ALERT_SOUND_PATH]),
            ("mpv", ["mpv", "--no-video", "--really-quiet", "--loop-file=inf", config.ALERT_SOUND_PATH]),
            ("cvlc", ["cvlc", "--intf", "dummy", "--quiet", "--loop", config.ALERT_SOUND_PATH]),
        )

        for player, command in player_commands:
            if shutil.which(player):
                try:
                    self._sound_process = subprocess.Popen(
                        command,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except OSError as exc:
                    logger.error("Nie udało się uruchomić odtwarzacza %s: %s", player, exc)
                    self._sound_process = None
                return

        logger.warning("Brak wspieranego odtwarzacza audio (ffplay/mpg123/mpv/cvlc).")

    def stop_sound(self) -> None:
        if self._sound_process is None:
            return

        if self._sound_process.poll() is not None:
            self._sound_process = None
            return

        self._sound_process.terminate()
        try:
            self._sound_process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self._sound_process.kill()
            self._sound_process.wait(timeout=0.5)
        finally:
            self._sound_process = None

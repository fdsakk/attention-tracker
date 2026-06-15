import sys
import logging
import tkinter as tk
import cv2
import config
from attention_monitor import AttentionMonitor, AttentionState
from browser_trigger import BrowserTrigger
from display import Display
from gaze_detector import GazeDetector

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Nie można otworzyć kamery (index=%d)", config.CAMERA_INDEX)
        sys.exit(1)

    detector = GazeDetector()
    monitor = AttentionMonitor(
        cooldown_seconds=config.COOLDOWN_SECONDS,
        distraction_threshold=config.DISTRACTION_THRESHOLD_SECONDS,
    )
    trigger = BrowserTrigger()
    display = Display()

    tracking = [False]
    prev_state = [AttentionState.FOCUSED]

    def on_start():
        tracking[0] = True
        prev_state[0] = AttentionState.FOCUSED
        logger.info("Tracking uruchomiony.")

    def on_stop():
        tracking[0] = False
        prev_state[0] = AttentionState.FOCUSED
        trigger.stop_sound()
        logger.info("Tracking zatrzymany.")

    display.set_callbacks(on_start, on_stop)
    logger.info("Attention Tracker uruchomiony. Zamknij okno aby zakończyć.")

    try:
        while display.is_running():
            ret, frame = cap.read()
            if not ret:
                logger.warning("Nie udało się odczytać klatki — pomijam.")
                break

            if tracking[0]:
                is_looking, annotated = detector.analyze(frame)
                state = monitor.update(is_looking)

                if state == AttentionState.DISTRACTED and prev_state[0] != AttentionState.DISTRACTED:
                    trigger.start_sound()
                    if not monitor.is_in_cooldown():
                        logger.info("Uwaga oderwana — otwieram %s", config.TARGET_URL)
                        trigger.open_link()
                        monitor.start_cooldown()
                elif state == AttentionState.FOCUSED and prev_state[0] == AttentionState.DISTRACTED:
                    trigger.stop_sound()

                prev_state[0] = state
                display.render(annotated, state, monitor)
            else:
                if prev_state[0] == AttentionState.DISTRACTED:
                    trigger.stop_sound()
                    prev_state[0] = AttentionState.FOCUSED
                display.render_idle(frame)

            display.update()
    except tk.TclError:
        pass  # window closed
    finally:
        trigger.stop_sound()
        cap.release()


if __name__ == "__main__":
    main()

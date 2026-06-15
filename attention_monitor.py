import time
from enum import Enum, auto


class AttentionState(Enum):
    FOCUSED = auto()
    DISTRACTED = auto()


class AttentionMonitor:
    def __init__(self, cooldown_seconds: float = 5.0, distraction_threshold: float = 0.67) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._distraction_threshold = distraction_threshold
        self._cooldown_start: float | None = None
        self._distraction_start: float | None = None

    def update(self, is_looking: bool) -> AttentionState:
        if is_looking:
            self._distraction_start = None
            return AttentionState.FOCUSED

        now = time.monotonic()
        if self._distraction_start is None:
            self._distraction_start = now

        elapsed = now - self._distraction_start
        if elapsed >= self._distraction_threshold:
            return AttentionState.DISTRACTED

        return AttentionState.FOCUSED

    def is_in_cooldown(self) -> bool:
        if self._cooldown_start is None:
            return False
        elapsed = time.monotonic() - self._cooldown_start
        if elapsed >= self._cooldown_seconds:
            self._cooldown_start = None
            return False
        return True

    def start_cooldown(self) -> None:
        self._cooldown_start = time.monotonic()
        self._distraction_start = None

    def cooldown_remaining(self) -> float:
        if self._cooldown_start is None:
            return 0.0
        remaining = self._cooldown_seconds - (time.monotonic() - self._cooldown_start)
        return max(0.0, remaining)

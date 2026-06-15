import time
from attention_monitor import AttentionMonitor, AttentionState


def test_focused_when_looking():
    monitor = AttentionMonitor(cooldown_seconds=10)
    state = monitor.update(is_looking=True)
    assert state == AttentionState.FOCUSED


def test_distracted_when_not_looking():
    monitor = AttentionMonitor(cooldown_seconds=10, distraction_threshold=0.0)
    state = monitor.update(is_looking=False)
    assert state == AttentionState.DISTRACTED


def test_distracted_state_is_independent_from_cooldown():
    monitor = AttentionMonitor(cooldown_seconds=10, distraction_threshold=0.0)
    monitor.start_cooldown()
    state = monitor.update(is_looking=False)
    assert state == AttentionState.DISTRACTED


def test_cooldown_expires():
    monitor = AttentionMonitor(cooldown_seconds=0, distraction_threshold=0.0)
    monitor.start_cooldown()
    time.sleep(0.01)
    state = monitor.update(is_looking=False)
    assert state == AttentionState.DISTRACTED


def test_not_distracted_before_threshold():
    monitor = AttentionMonitor(cooldown_seconds=10, distraction_threshold=0.3)
    state = monitor.update(is_looking=False)
    assert state == AttentionState.FOCUSED


def test_is_in_cooldown_true_after_start():
    monitor = AttentionMonitor(cooldown_seconds=10)
    monitor.start_cooldown()
    assert monitor.is_in_cooldown() is True


def test_is_in_cooldown_false_before_start():
    monitor = AttentionMonitor(cooldown_seconds=10)
    assert monitor.is_in_cooldown() is False


def test_cooldown_remaining_decreases():
    monitor = AttentionMonitor(cooldown_seconds=10)
    monitor.start_cooldown()
    r1 = monitor.cooldown_remaining()
    time.sleep(0.05)
    r2 = monitor.cooldown_remaining()
    assert r2 < r1


def test_cooldown_remaining_zero_when_not_active():
    monitor = AttentionMonitor(cooldown_seconds=10)
    assert monitor.cooldown_remaining() == 0.0

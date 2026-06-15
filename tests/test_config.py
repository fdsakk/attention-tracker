import config


def test_target_url():
    assert config.TARGET_URL == "https://praca.mcdonalds.pl/oferty-pracy/"


def test_cooldown_default():
    assert config.COOLDOWN_SECONDS == 5


def test_gaze_ratio_range_valid():
    assert config.GAZE_RATIO_MIN < config.GAZE_RATIO_MAX
    assert 0.0 < config.GAZE_RATIO_MIN < 1.0
    assert 0.0 < config.GAZE_RATIO_MAX < 1.0


def test_camera_index():
    assert config.CAMERA_INDEX == 0
    assert isinstance(config.CAMERA_INDEX, int)
    assert config.CAMERA_INDEX >= 0

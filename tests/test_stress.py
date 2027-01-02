"""The stress settings (the suite with some of the simulator's help taken away)."""

import pytest

from mushin.steps.stress import DEFAULTS, settings


def test_settings_default_to_no_stress() -> None:
    assert settings("") == DEFAULTS
    assert not any(settings("")[k] for k in ("aim_m", "wrong", "hidden", "bump"))


def test_settings_read_the_text() -> None:
    got = settings("aim_m=0.01, wrong=0.1,bump=0.2")
    assert got["aim_m"] == 0.01 and got["wrong"] == 0.1 and got["bump"] == 0.2
    assert got["bump_m"] == DEFAULTS["bump_m"]


def test_unknown_setting_is_refused() -> None:
    with pytest.raises(ValueError):
        settings("aim=0.01")

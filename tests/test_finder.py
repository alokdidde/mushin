"""Mushin's handle finder and the mark-comparing match (v5)."""

import numpy as np
import pytest


def _metal_handle_picture() -> np.ndarray:
    """A warm cabinet front with a shaded, U-shaped metal handle: grip on rows 100-104."""
    image = np.zeros((240, 320, 3), np.uint8)
    image[:] = (180, 150, 110)  # wood
    for r in range(100, 105):  # the grip bar, brighter in the middle like a tube
        image[r, 130:190] = 150 + 20 * (2 - abs(r - 102))
    image[105:115, 132:135] = (140, 141, 143)  # posts
    image[105:115, 185:188] = (140, 141, 143)
    return image


def test_metal_handle_is_marked_on_its_grip() -> None:
    pytest.importorskip("uzumaki_skills.mushin_eval.finder")
    from mushin.steps.finder import find_handles

    bars = find_handles(_metal_handle_picture())
    assert len(bars) == 1
    bar = bars[0]
    assert abs(bar.u - 160 / 320) < 0.01
    assert abs(bar.v - 102.5 / 240) < 0.01  # on the grip, not pulled down by the posts
    assert bar.length_px >= 55


def test_compare_starts_as_the_plain_match() -> None:
    torch = pytest.importorskip("torch")
    from mushin.model.head import ObjectMatch

    torch.manual_seed(0)
    plain = ObjectMatch(32, 16)
    compare = ObjectMatch(32, 16, compare=True)
    compare.load_state_dict(plain.state_dict(), strict=False)
    goal, looks, texts = torch.randn(32), torch.randn(3, 32), torch.randn(3, 32)
    a, none_a = plain(goal, looks)
    b, none_b = compare(goal, looks, texts)
    assert torch.allclose(a, b) and torch.allclose(none_a, none_b)
    b.sum().backward()  # the comparing layers are reachable by training
    assert compare.out.weight.grad is not None and compare.out.weight.grad.abs().sum() > 0

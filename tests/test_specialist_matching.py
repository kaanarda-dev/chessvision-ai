"""Template matching and class-aware order. No PyTorch."""

from collections import Counter

import numpy as np
import pytest

from chessvision.dataset.classes import CLASSES
from chessvision.specialist.matching import METHODS, Matcher, select_method
from chessvision.specialist.training_data import balanced_order

LIGHT, DARK = (235, 236, 208), (115, 149, 82)


def square(shape=None, piece=(250, 250, 250), color=LIGHT, dx=0):
    image = np.full((64, 64, 3), color, np.uint8)
    if shape == "tall":
        image[10:54, 24 + dx : 40 + dx] = piece
    elif shape == "wide":
        image[34:54, 12 + dx : 52 + dx] = piece
    return image


@pytest.fixture
def references():
    white, black = (250, 250, 250), (60, 60, 60)
    images, labels = [], []
    for color in (LIGHT, DARK):
        images.append(square(color=color))
        labels.append(0)
        for i, (shape, piece) in enumerate(
            (s, p) for p in (white, black) for s in ("tall", "wide")
        ):
            images.append(square(shape, piece, color))
            labels.append((1, 2, 7, 8)[i])
    return np.stack(images), np.array(labels)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_finds_shifted_pieces(references, method):
    images, labels = references
    matcher = Matcher(images, labels, method)
    assert (matcher.predict(images) == labels).all()
    moved = np.stack(
        [
            square("tall", dx=1),
            square("wide", (60, 60, 60), DARK, -1),
            square(color=DARK),
        ]
    )
    found, best, margin = matcher.decide(moved)
    assert found.tolist() == [1, 8, 0]
    assert np.isfinite(best).all() and (margin > 0).all()


@pytest.mark.parametrize("method", METHODS)
def test_flat_highlight_stays_empty(references, method):
    """An unseen flat color has no variance, so correlation needs a rule."""
    matcher = Matcher(*references, method)
    marked = square(color=(245, 246, 130))[None]
    assert np.isfinite(matcher.costs(marked)).all()
    assert matcher.predict(marked).tolist() == [0]


def test_matcher_input(references):
    images, labels = references
    with pytest.raises(ValueError, match="Method must be"):
        Matcher(images, labels, "fen")
    with pytest.raises(ValueError, match="different squares"):
        Matcher(np.repeat(images, 2, 0), np.repeat(labels, 2))
    assert (
        Matcher(images, labels).fingerprint
        != Matcher(images[::-1], labels[::-1]).fingerprint
    )


def test_method_selection_is_deterministic(references):
    images, labels = references
    found = select_method(images, labels, images, labels)
    assert found == select_method(images, labels, images, labels)
    assert [r["method"] for r in found["candidates"]] == list(METHODS)
    best = max(r["leave_one_out_accuracy"] for r in found["candidates"])
    chosen = next(r for r in found["candidates"] if r["method"] == found["method"])
    assert chosen["leave_one_out_accuracy"] == best
    assert sum(found["templates_per_class"]) == len(images)


def test_balanced_order():
    rows = [
        dict(class_id=c.id, occurrences=1000 if c.id == 0 else 1)
        for c in CLASSES
        for _ in range(3)
    ]
    options = dict(piece_draws=7, empty_draws=10)
    order = balanced_order(rows, 42, 1, **options)
    assert order == balanced_order(rows, 42, 1, **options)
    assert order != balanced_order(rows, 42, 2, **options)
    assert order != balanced_order(rows, 43, 1, **options)
    assert len(set(order)) == len(order) == 12 * 7 + 10
    classes = Counter(rows[i]["class_id"] for i, _ in order)
    assert classes[0] == 10 and {classes[c] for c in range(1, 13)} == {7}
    used = Counter(i for i, _ in order)
    for c in range(13):
        own = [used[i] for i, r in enumerate(rows) if r["class_id"] == c]
        assert max(own) - min(own) <= 1
    with pytest.raises(ValueError, match="No training square"):
        balanced_order(rows[3:], 42, 1, **options)

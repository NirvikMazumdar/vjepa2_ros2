from types import SimpleNamespace

import numpy as np
import pytest

from vjepa2_ros.demo import pattern
from vjepa2_ros.encoder import Encoder, crop, decode
from vjepa2_ros.stream import Latest, Window, distance


@pytest.mark.parametrize(
    "encoding,raw",
    [
        ("rgb8", [1, 2, 3]),
        ("rgba8", [1, 2, 3, 12]),
        ("bgr8", [3, 2, 1]),
        ("bgra8", [3, 2, 1, 12]),
        ("mono8", [1]),
    ],
)
def test_decode_padding(encoding, raw):
    msg = SimpleNamespace(
        encoding=encoding,
        width=1,
        height=2,
        step=len(raw) + 1,
        data=bytes(raw + [255] + raw + [254]),
    )
    expected = [1, 1, 1] if encoding == "mono8" else [1, 2, 3]
    assert decode(msg).tolist() == [[expected], [expected]]


@pytest.mark.parametrize("encoding,step", [("16UC1", 3), ("rgb8", 2), ("rgb8", 4)])
def test_bad_input(encoding, step):
    with pytest.raises(ValueError):
        decode(SimpleNamespace(encoding=encoding, width=1, height=1, step=step, data=b"123"))


def test_center_crop():
    img = np.zeros((292, 480, 3), dtype=np.uint8)
    img[18:274, 112:368] = 128
    out = crop(img)
    assert out.shape == (256, 256, 3)
    assert np.all(out == 128)


@pytest.mark.parametrize("length,stride", [(3, 1), (0, 1), (66, 4), (2, 3), (2, 0)])
def test_invalid_clip(length, stride):
    with pytest.raises(ValueError):
        Window(length, stride)


def test_overlapping_clips_and_duplicate_timestamp():
    window = Window(4, 2)
    clips = [window.add("a", t, t) for t in (0, 1, 1, 2, 3, 4, 5)]
    first, second = [c for c in clips if c]
    assert first.frames == (0, 1, 2, 3)
    assert second.frames == (2, 3, 4, 5)
    assert second.start == 2 and second.end == 5


@pytest.mark.parametrize("camera,stamp", [("b", 12), ("a", 9), ("a", 30)])
@pytest.mark.parametrize("stride", [1, 2])
def test_breaks_reset_history(camera, stamp, stride):
    window = Window(2, stride, max_gap_ns=5)
    window.add("a", 10, 0)
    old = window.add("a", 11, 1)
    assert window.add(camera, stamp, 2) is None
    new = window.add(camera, stamp + 1, 3)
    assert old.stream != new.stream
    assert new.frames == (2, 3)


def test_only_latest_clip_waits():
    slot = Latest()
    slot.put(1)
    slot.put(2)
    assert slot.take() == 2
    slot.put(3)
    slot.close()
    assert slot.take() is None


def test_distance_bounds():
    x = np.array([1.0, 0.0])
    assert distance(None, x) == (False, 0.0)
    assert distance(x, x) == (True, 0.0)
    assert distance(x, -x) == (True, 2.0)


def test_tiny_encoder():
    model = Encoder()
    frames = [model.prepare(pattern(i)) for i in range(8)]
    vector = model.encode(frames)
    assert vector.shape == (64,)
    assert np.isclose(np.linalg.norm(vector), 1)
    np.testing.assert_allclose(vector, model.encode(frames), atol=1e-6)
    assert not np.allclose(vector, model.encode(frames[::-1]))
    with pytest.raises(ValueError):
        model.encode(frames[:3])

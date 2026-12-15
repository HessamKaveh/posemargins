"""CameraWatch: label-free camera monitor."""
import numpy as np
import pytest

from posemargins import corruptions
from posemargins.watch import FEATURES, CameraWatch, frame_features, image_features, model_features


def _scene(rng, n=40):
    """Random textured frames (a stand-in for a fixed workcell camera)."""
    out = []
    for _ in range(n):
        base = rng.integers(40, 200, (60, 80, 3)).astype(np.float32)
        img = np.kron(base, np.ones((8, 8, 1)))  # blocky 480x640 scene
        img += rng.normal(0, 6, img.shape)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def test_image_features_shape_and_validation():
    img = np.full((480, 640, 3), 128, np.uint8)
    f = image_features(img)
    assert f.shape == (6,) and np.all(np.isfinite(f))
    with pytest.raises(ValueError):
        image_features(np.zeros((10, 10), np.uint8))


def test_model_features():
    assert np.all(np.isnan(model_features()))
    f = model_features(np.array([0.9, 0.1]), np.array([[0.5] * 17, [0.1] * 17]))
    assert f[0] == pytest.approx(0.5) and f[1] == pytest.approx(0.9)
    assert len(frame_features(np.full((64, 64, 3), 9, np.uint8))) == len(FEATURES)


def test_false_alarm_rate_on_exchangeable_frames():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(6000, len(FEATURES)))
    F[rng.random(F.shape) < 0.05] = np.nan                 # missing detector statistics
    w = CameraWatch(window=10, false_alarm=0.05).fit(F[:3000])
    alarms = [w.check(F[3000:][rng.choice(3000, 10, replace=False)]) for _ in range(2000)]
    assert np.mean(alarms) <= 0.08


def test_blur_and_darkness_raise_the_alarm():
    rng = np.random.default_rng(1)
    clean = _scene(rng, 60)
    w = CameraWatch(window=5, false_alarm=0.01).fit(np.stack([frame_features(im) for im in clean[:40]]))
    ok = np.stack([frame_features(im) for im in clean[40:45]])
    assert not w.check(ok)
    for name in ("motion_blur", "low_light", "fog"):
        bad = np.stack([frame_features(corruptions.apply(im, name, 3, k)) for k, im in enumerate(clean[45:50])])
        assert w.check(bad), name
    assert next(iter(w.explain(bad)))  # names the statistic that moved most


def test_stream_and_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    F = rng.normal(size=(200, len(FEATURES)))
    w = CameraWatch(window=3).fit(F)
    assert w.update(F[0]) == "warming up"
    w.update(F[1])
    assert w.update(F[2]) in ("ok", "alarm")
    w.save(str(tmp_path / "w.json"))
    w2 = CameraWatch.load(str(tmp_path / "w.json"))
    assert w2.window_score(F[:3]) == pytest.approx(w.window_score(F[:3]), abs=1e-4)


def test_bad_arguments():
    with pytest.raises(ValueError):
        CameraWatch(window=0)
    with pytest.raises(ValueError):
        CameraWatch(false_alarm=1.5)
    with pytest.raises(ValueError):
        CameraWatch().fit(np.zeros((5, len(FEATURES))))
    with pytest.raises(RuntimeError):
        CameraWatch().check(np.zeros((3, len(FEATURES))))


@pytest.mark.parametrize("name", corruptions.HELDOUT)
def test_heldout_corruptions_keep_shape(name):
    img = np.random.default_rng(0).integers(0, 255, (48, 64, 3)).astype(np.uint8)
    for s in (1, 2, 3):
        out = corruptions.apply(img, name, s, 0)
        assert out.shape == img.shape and out.dtype == np.uint8

"""Reference predictors must never read frames after the conditioning frame."""

import numpy as np

from surgos.openh import predict_flow, predict_hold


def _clip(seed=0, T=13):
    rng = np.random.default_rng(seed)
    import cv2

    base = cv2.GaussianBlur(rng.uniform(0, 255, (144, 256, 3)).astype(np.float32), (0, 0), 1.5).astype(np.uint8)
    gt = np.stack([np.roll(base, t, axis=1) for t in range(T)])
    return gt, np.roll(base, -1, axis=1)


def test_predictors_ignore_future_frames():
    gt, hist = _clip()
    tampered = gt.copy()
    tampered[1:] = 0
    for fn in (predict_hold, predict_flow):
        assert np.array_equal(fn(gt, hist), fn(tampered, hist))
        assert np.array_equal(fn(gt, hist)[0], gt[0])


def test_flow_extrapolates_constant_motion():
    gt, hist = _clip()
    pred = predict_flow(gt, hist)
    err_flow = np.abs(pred[3, 20:-20, 20:-20].astype(int) - gt[3, 20:-20, 20:-20].astype(int)).mean()
    err_hold = np.abs(predict_hold(gt, hist)[3, 20:-20, 20:-20].astype(int) - gt[3, 20:-20, 20:-20].astype(int)).mean()
    assert err_flow < 0.5 * err_hold

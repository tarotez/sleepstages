"""Synthetic check for valid_standardizer.py (no data files needed).

A recording that starts with 200 flat epochs (cable not connected) and 5 noisy epochs, then normal EEG.
The original running std stays inflated / deflated for a long time; the valid standardizer recovers
within a few epochs. Run:  python test_valid_standardizer.py
"""
import tempfile
import numpy as np

from statistics_processing import standardizer
from valid_standardizer import ValidStandardizer, make_standardizer


class _Params:
    def __init__(self, logDir, method='original'):
        self.standardization_early_trigger = [10, 20, 30, 40, 50, 100, 150, 200, 300, 400]
        self.standardization_trigger_interval = 500
        self.logDir = logDir
        self.standardization_method = method


def _recording(rng, n_flat=200, n_noise=5, n_normal=1000, pts=512):
    epochs = [rng.normal(0, 0.01, pts) for _ in range(n_flat)]
    epochs += [rng.normal(0, 30.0, pts) for _ in range(n_noise)]
    epochs += [rng.normal(0, 3.0, pts) for _ in range(n_normal)]
    return epochs, n_flat + n_noise


def _std_after_head(std_obj, epochs, head, offset=20):
    out = None
    for i, e in enumerate(epochs):
        std_obj.standardize(e)
        if i == head + offset:
            out = std_obj.std
    return out


def main():
    rng = np.random.default_rng(0)
    epochs, head = _recording(rng)
    pts = len(epochs[0])
    storage = pts * 720
    with tempfile.TemporaryDirectory() as d:
        orig = _std_after_head(standardizer(_Params(d), storage), [e.copy() for e in epochs], head)
        valid = _std_after_head(ValidStandardizer(_Params(d), storage), [e.copy() for e in epochs], head)
        assert isinstance(make_standardizer(_Params(d, 'valid'), storage), ValidStandardizer)
        assert type(make_standardizer(_Params(d), storage)) is standardizer
    print('true std of normal EEG: 3.0')
    print('basis std 20 epochs after the head  original: %.2f  valid: %.2f' % (orig, valid))
    assert abs(valid - 3.0) < 0.3, valid
    print('OK')


if __name__ == '__main__':
    main()

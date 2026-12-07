"""valid_standardizer.py

An optional replacement for statistics_processing.standardizer used in real-time (online / offline)
prediction. Select it with "standardization_method": "valid" in the parameter json; the default
("original") keeps the current behaviour.

Why
---
During training, the EEG is standardized with the mean / std of the whole recording. During real-time
prediction, the basis is a running mean / std of the most recent epochs, refreshed only at
standardization_early_trigger and every standardization_trigger_interval epochs. When a recording starts
with a flat segment (electrode cable not yet connected) or with a noise burst, the running std is inflated
several-fold and stays inflated until the next refresh (up to about an hour with the default schedule).
During that period NREM epochs look small after standardization and are often predicted as Wake.

What it changes (and nothing else)
----------------------------------
* Flat ("no data") epochs are detected without depending on the signal scale: an epoch whose own std is
  below flat_frac (0.1) x the 95th percentile of the stored epoch stds is left out of the basis.
* Among the remaining epochs, noise bursts are left out: epochs whose std is outside
  [lo, hi] x the median epoch std (lo = 0.33, hi = 3.0).
* The basis is refreshed every epoch until `warm` (750) valid epochs have been seen; after that, the
  original refresh schedule is used.
* Only past samples are used, so it stays real-time. The storage length is the same as in the original.
  The weights of the trained classifier are not touched.
"""
import numpy as np

from statistics_processing import standardizer


def kept_mask(epoch_stds, lo=0.33, hi=3.0, flat_frac=0.1):
    """Boolean mask of the stored epochs that are used for the basis."""
    sd = np.asarray(epoch_stds, dtype=np.float64)
    if len(sd) == 0:
        return np.zeros(0, bool)
    ref_hi = np.percentile(sd, 95)
    nonflat = sd >= flat_frac * ref_hi if ref_hi > 0 else np.ones(len(sd), bool)
    if nonflat.sum() == 0:
        nonflat = np.ones(len(sd), bool)
    med = np.median(sd[nonflat])
    keep = nonflat & (sd >= lo * med) & (sd <= hi * med) if med > 0 else nonflat
    if keep.sum() == 0:
        keep = nonflat
    return keep


class ValidStandardizer(standardizer):
    lo = 0.33
    hi = 3.0
    flat_frac = 0.1
    warm = 750

    def __init__(self, params, max_storage_length):
        super().__init__(params, max_storage_length)
        self._epochs = []   # list of (epoch std, epoch samples)
        self._nvalid = 0

    def standardize(self, new_samples):
        samples = np.asarray(new_samples, dtype=np.float64)
        self._epochs.append((samples.std(), samples))
        max_epochs = max(1, int(self.max_storage_length // max(1, len(samples))))
        self._epochs = self._epochs[-max_epochs:]
        c = self.segment_counter
        keep = kept_mask([e[0] for e in self._epochs], self.lo, self.hi, self.flat_frac)
        if keep[-1]:
            self._nvalid += 1
        if self._nvalid < self.warm or (c in self.early_trigger) or (c % self.trigger_interval) == 0 or c < 10:
            arr = np.concatenate([e[1] for e, k in zip(self._epochs, keep) if k])
            self.mean = np.float64(arr.mean())
            self.std = np.float64(arr.std())
        self.segment_counter += 1
        if self.std > 0:
            return (new_samples - self.mean) / self.std
        return new_samples - self.mean


def make_standardizer(params, max_storage_length):
    """Return the standardizer selected by params.standardization_method ('original' or 'valid')."""
    method = getattr(params, 'standardization_method', 'original')
    if method == 'valid':
        return ValidStandardizer(params, max_storage_length)
    if method != 'original':
        raise ValueError("standardization_method must be 'original' or 'valid', got " + repr(method))
    return standardizer(params, max_storage_length)

"""Normalisation of the beats or whole records (3.3, Table 3.3): the authors' functions."""
import numpy

from lsm_ecg.config import config


def robustPercentiles(authorsCode, trainingBeats):
    """The 0.1th and 99.9th percentiles of the training beats' samples (the authors' robust_minmax_fit)."""
    low, high = authorsCode.stratification.robust_minmax_fit(
        trainingBeats,
        low = config.ROBUST_PERCENTILES[0],
        high = config.ROBUST_PERCENTILES[1]
    )
    return float(low), float(high)


def normalise(authorsCode, beats, normalisation, percentiles = None):
    """Beats (or a whole record, for robust) scaled to [0, 1], float32. standard: each beat by its own minimum and
    maximum (the authors' minmax_per_beat); robust: one scaling, the percentiles mapped to 0 and 1 and clipped (the
    authors' robust_minmax_apply). Robust acts sample by sample, so a record and its beats get the same values."""
    if normalisation == "standard":
        return numpy.asarray(authorsCode.stratification.minmax_per_beat(numpy.asarray(beats)), numpy.float32)
    return numpy.asarray(
        authorsCode.stratification.robust_minmax_apply(beats, percentiles[0], percentiles[1]),
        numpy.float32
    )

"""Reading and filtering MIT-BIH records, and the RR intervals around each beat (3.2, 3.3)."""
import numpy
import wfdb

from lsm_ecg.config import config

BEAT_SYMBOL_SET = set("NLRBAaJSVrFejnE/fQ?")     # every beat annotation (for the RR intervals)


def readMLII(path):
    """The record's MLII signal (mV) and its annotations. MLII is chosen by name: it is the first signal except in
    record 114, where the two are swapped (3.2)."""
    record = wfdb.rdrecord(path)
    if "MLII" not in record.sig_name:
        raise ValueError(f"{path}: no MLII signal ({record.sig_name})")
    if record.fs != config.SAMPLING_RATE:
        raise ValueError(f"{path}: sampled at {record.fs} Hz, not {config.SAMPLING_RATE}")
    annotation = wfdb.rdann(path, "atr")
    return (
        numpy.asarray(record.p_signal[:, record.sig_name.index("MLII")], numpy.float64),
        numpy.asarray(annotation.sample),
        list(annotation.symbol)
    )


def filterSignal(authorsCode, signal, filterName):
    """The front end's filter, with the settings of [1] (Table 3.3)."""
    if filterName == "median":
        return numpy.asarray(
            authorsCode.signals.median_filters(
                signal,
                fs = config.SAMPLING_RATE,
                kernel_size_ms1 = 200,
                kernel_size_ms2 = 600,
                mode = "reflect"
            )[0]
        )
    return numpy.asarray(
        authorsCode.signals.morph_filter_baseline(
            signal,
            fs = config.SAMPLING_RATE,
            k1_ratio = 0.20,
            k2_ratio = 0.35,
            k3_ratio = 0.005,
            mode = "reflect"
        )[1]
    )


def rrIntervals(allBeatSamples, rPeaks):
    """For beats at samples rPeaks: the RR interval before each (s), the mean of the up to 10 intervals before it
    (local mean RR) and the record's median RR, from every beat annotation of the record."""
    beatSamples = numpy.sort(numpy.asarray(allBeatSamples))
    intervals = numpy.diff(beatSamples) / config.SAMPLING_RATE
    median = float(numpy.median(intervals))
    beatIndices = numpy.searchsorted(beatSamples, rPeaks)          # index of each beat among all beats
    before = numpy.where(beatIndices > 0, intervals[numpy.clip(beatIndices - 1, 0, len(intervals) - 1)], median)
    cumulative = numpy.concatenate([[0.0], numpy.cumsum(intervals)])
    firstIndices = numpy.clip(beatIndices - 10, 0, None)
    localMean = numpy.where(
        beatIndices > 0,
        (cumulative[numpy.clip(beatIndices, 0, len(intervals))] - cumulative[firstIndices])
        / numpy.maximum(beatIndices - firstIndices, 1),
        median
    )
    return numpy.stack([before, localMean, numpy.full(len(rPeaks), median)], 1).astype(numpy.float32)

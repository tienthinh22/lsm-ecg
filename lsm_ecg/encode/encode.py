"""Spike encodings and their window counts (3.3, 3.5, 3.6): the authors' functions, or equivalents that the tests
check against them spike for spike; A_in."""
import numpy
import torch

from lsm_ecg.config import config
from lsm_ecg import utilities


def multithreshold(signal, levels = config.MULTITHRESHOLD_LEVELS):
    """(B, T) in [0, 1] -> (B, T, levels) uint8: a level's channel spikes at t >= 1 when the signal crosses it
    between t - 1 and t, in either direction (the authors' MultiThreshold: detect_edges 'both', endpoints included,
    one channel per level). Thresholds numpy.linspace(0, 1, levels) in the data's precision, test x >= threshold."""
    numpyDataType = {torch.float32: numpy.float32, torch.float64: numpy.float64}[signal.dtype]
    thresholds = torch.from_numpy(numpy.linspace(0.0, 1.0, levels, dtype = numpyDataType)).to(signal.device)
    above = signal[..., None] >= thresholds
    spikes = torch.zeros(above.shape, dtype = torch.uint8, device = signal.device)
    spikes[:, 1:] = above[:, 1:] != above[:, :-1]
    return spikes


def latencyCounts(signal, maximumDelay = config.LATENCY_MAXIMUM_DELAY):
    """The authors' BoundedDelayLatencyCoding, vectorised: each sample t is delayed by floor(maximumDelay (1 - x_t))
    steps (float32 arithmetic as theirs) and counted at its new step. (B, T) -> (B, T + maximumDelay) counts."""
    signal32 = numpy.asarray(signal, numpy.float32)
    delays = numpy.floor(maximumDelay * (numpy.float32(1.0) - signal32)).astype(numpy.int64)
    beatCount, stepCount = signal32.shape
    delayedSteps = numpy.arange(stepCount)[None, :] + delays
    counts = numpy.zeros((beatCount, stepCount + maximumDelay), numpy.int64)
    numpy.add.at(counts, (numpy.repeat(numpy.arange(beatCount), stepCount), delayedSteps.ravel()), 1)
    return counts


def roundRobin(counts, channels = config.LATENCY_CHANNELS):
    """The authors' counts_to_binary_population_roundrobin, vectorised: a pointer per beat moves on by each count
    k (mod channels); at step t the channels pointer_t .. pointer_t + min(k_t, channels) - 1 (mod channels) spike.
    (B, L) -> (B, L, channels)."""
    countTensor = torch.as_tensor(counts, dtype = torch.int64)
    pointers = torch.remainder(torch.cumsum(countTensor, 1) - countTensor, channels)
    spikingChannels = torch.clamp(countTensor, max = channels)
    relativeChannels = torch.remainder(torch.arange(channels)[None, None, :] - pointers[..., None], channels)
    return (relativeChannels < spikingChannels[..., None]).to(torch.uint8)


def rateCode(authorsCode, signal, device):
    """The authors' TemporalRateCoding (snnTorch spikegen.rate, 64 channels, gain 1, offset 0): random spikes,
    drawn from PyTorch's generator on the device (seed it first)."""
    spikes = authorsCode.spikeCoding.TemporalRateCoding(
        numpy.asarray(signal),
        None,
        gain = 1.0,
        offset = 0.0,
        pop_size = config.RATE_CHANNELS,
        batch_size = 1024,
        device = device,
        out_dir = None,
        spike_filename = None,
        labels_filename = None,
        save_to_disk = False
    )
    return torch.from_numpy(numpy.asarray(spikes, numpy.uint8)).to(device)


def encode(authorsCode, normalisedBeats, encoding, device):
    """(B, 577) normalised beats -> (B, T_in, C) uint8 spikes on the device (T_in 577, or 641 for latency)."""
    if encoding == "multi":
        return multithreshold(torch.from_numpy(numpy.ascontiguousarray(normalisedBeats)).to(device))
    if encoding == "rate":
        return rateCode(authorsCode, normalisedBeats, device)
    if encoding == "latency":
        return roundRobin(latencyCounts(normalisedBeats)).to(device)
    raise ValueError(encoding)


def batches(authorsCode, normalisedBeats, encoding, device, batchSize, key):
    """Yields (start, spikes) over the beats in batches of batchSize. Rate coding draws each batch with its own seed
    from key and the batch's start, so the same beats in the same batches get the same spikes in A1 and every liquid."""
    for start in range(0, len(normalisedBeats), batchSize):
        if encoding == "rate":
            torch.manual_seed(utilities.seedOf(*key, start))
        yield start, encode(authorsCode, normalisedBeats[start:start + batchSize], encoding, device)


def windowCounts(spikes, windowCount = config.WINDOW_COUNT, windowSteps = config.WINDOW_STEPS):
    """Spike counts in windowCount windows of windowSteps steps from step 0 (steps past the input are silent):
    (B, T, K) -> (B, windowCount, K) uint8."""
    beatCount, stepCount, channelCount = spikes.shape
    span = windowCount * windowSteps
    counted = spikes[:, :span].to(torch.int32)
    if stepCount < span:
        counted = torch.cat(
            [
                counted,
                torch.zeros(beatCount, span - stepCount, channelCount, dtype = torch.int32, device = counted.device)
            ],
            1
        )
    return counted.view(beatCount, windowCount, windowSteps, channelCount).sum(2).clamp(max = 255).to(torch.uint8)


def inputActivity(authorsCode, normalisedBeats, rows, encoding, device, batchSize, key):
    """A_in: input spikes per time step, summed over channels, averaged over the training beats rows (3.4, Eqs.
    12-13 of [1]), over the encoder's steps."""
    total, steps = 0, 0
    for _, spikes in batches(authorsCode, normalisedBeats[rows], encoding, device, batchSize, key + ("A_in",)):
        total += int(spikes.sum(dtype = torch.int64))
        steps += spikes.shape[0] * spikes.shape[1]
    return total / steps

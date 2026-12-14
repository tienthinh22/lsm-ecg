"""The streaming multi-threshold encoder (3.5)."""
import numpy
import torch

from lsm_ecg.config import config


class StreamEncoder:
    """The multi-threshold spikes of several streams, block by block.

    Stream i is record recordIndices[i] from sample offsets[i] on. A level spikes at a sample whose level test
    differs from the previous sample's; nothing at a record's first sample, nothing after its last (the last sample
    is repeated, so nothing changes). It gives the same spikes as encode.multithreshold on the whole record.

    Use it as encoder(first, end) for consecutive blocks of input steps, as simulate.runStreams does.

    Contract:
        Requires: normalised signals in [0, 1]; 0 <= first < end.
        Guarantees: encoder(first, end) is (streams, end - first, levels) uint8; any block can be asked for, in any
            order, and gives the same spikes (it keeps no state)."""

    def __init__(self, signals, recordIndices, offsets, device, levels = config.MULTITHRESHOLD_LEVELS):
        """The records joined end to end on the device, and each stream's start, last sample and offset."""
        lengths = numpy.array([len(signal) for signal in signals], numpy.int64)
        starts = numpy.concatenate([[0], numpy.cumsum(lengths)[:-1]])
        self.concatenatedSignals = torch.from_numpy(numpy.concatenate(signals).astype(numpy.float32)).to(device)
        self.recordStarts = torch.as_tensor(starts[numpy.asarray(recordIndices)], device = device)
        self.lastSamples = torch.as_tensor(lengths[numpy.asarray(recordIndices)] - 1, device = device)
        self.offsets = torch.as_tensor(numpy.asarray(offsets, numpy.int64), device = device)
        self.thresholds = torch.from_numpy(numpy.linspace(0.0, 1.0, levels, dtype = numpy.float32)).to(device)
        self.device = device

    def __call__(self, first, end):
        """The spikes of input steps [first, end) of every stream: (streams, end - first, levels) uint8."""
        steps = torch.arange(first - 1, end, device = self.device)
        samples = torch.minimum((self.offsets[:, None] + steps[None, :]).clamp(min = 0), self.lastSamples[:, None])
        above = self.concatenatedSignals[self.recordStarts[:, None] + samples][:, :, None] >= self.thresholds
        return (above[:, 1:] != above[:, :-1]).to(torch.uint8)     # (sample -1 is clamped to sample 0: no spike)

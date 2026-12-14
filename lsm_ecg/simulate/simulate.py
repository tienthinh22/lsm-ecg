"""Our simulator (3.9): clock-driven, PyTorch, one step function per liquid. Several liquids of one kind run side
by side as a leading dimension of every tensor (stacking: independent blocks with no synapse between them), and the
beats or streams they are fed are the batch dimension. Feeding per beat and streaming (3.5)."""
import numpy
import torch

from lsm_ecg.config import config
from lsm_ecg.simulate.maass_simulator import MaassSimulator
from lsm_ecg.simulate.paper_simulator import PaperSimulator
from lsm_ecg.simulate.step_runner import StepRunner


def makeSimulator(
    liquids,
    device,
    dataType = torch.float32,
    gains = 1.0,
    inputSizes = 1.0,
    subSteps = config.SUB_STEPS
):
    """The simulator for liquids of one kind, stacked side by side: the liquid of [1] (gains, input sizes and
    sub-steps do not apply to it), or Maass's at its gains, input sizes and sub-steps per sample."""
    if liquids[0].kind == "paper":
        return PaperSimulator(liquids, device, dataType)
    return MaassSimulator(liquids, gains, inputSizes, subSteps, device, dataType)


@torch.no_grad()
def runBeats(simulator, inputSpikes, steps = config.PER_BEAT_STEPS, runner = None, startVoltages = None):
    """Per beat (3.5): each beat from rest for `steps` input steps, its input (B, T_in, C) uint8 and silence after.
    Returns window counts (L, B, 32, N) uint8 over the first 640 steps, the spikes of every neuron summed over the
    beats and the 640 steps (L, N), and the runner. A runner passed in is reused (reset) only if it was made for this
    simulator, this many beats and channels and these starting voltages; otherwise a new one is made."""
    rowCount, inputSteps, channelCount = inputSpikes.shape
    reusable = (
        runner is not None and runner.simulator is simulator and runner.rowCount == rowCount
        and runner.inputBuffer.shape[1] == channelCount and runner.startVoltages is startVoltages
    )
    if (reusable):
        runner.reset()
    else:
        runner = StepRunner(simulator, rowCount, channelCount, startVoltages = startVoltages)
    counts = torch.zeros(
        simulator.liquidCount,
        rowCount,
        config.WINDOW_COUNT,
        simulator.neuronCount,
        device = simulator.device,
        dtype = torch.int32
    )
    for i in range(steps):
        stepSpikes = runner.step(inputSpikes[:, i] if i < inputSteps else None)
        if i < config.WINDOW_SPAN:
            counts[:, :, i // config.WINDOW_STEPS] += stepSpikes.to(torch.int32)
    return counts.clamp(max = 255).to(torch.uint8), counts.sum((1, 2), dtype = torch.float64), runner


def planStreams(recordLength, starts, pieces = 1, warmup = 0):
    """The streams of one record of recordLength samples whose beats' windows start at `starts` (ascending).
    pieces = 1: the whole record from its first sample. pieces > 1 (chunking, 3.9): equal parts; each piece starts
    `warmup` samples early (not before the record), from rest, and runs past its part to its last beat's windows. Each
    beat belongs to the piece whose part holds its window start. Returns dicts: offset (record sample of step 0),
    length, beatIndices (into starts), starts (relative to the offset), ownFrom / ownTo (the part, relative)."""
    starts = numpy.asarray(starts, numpy.int64)
    bounds = numpy.linspace(0, recordLength, pieces + 1).round().astype(numpy.int64)
    streams = []
    for partStart, partEnd in zip(bounds[:-1], bounds[1:]):
        offset = max(0, int(partStart) - int(warmup))
        beatIndices = numpy.flatnonzero((starts >= partStart) & (starts < partEnd))
        length = int(partEnd) - offset
        if len(beatIndices):
            length = max(length, int(starts[beatIndices].max()) + config.WINDOW_SPAN - offset)
        streams.append(
            {
                "offset": offset,
                "length": length,
                "beatIndices": beatIndices,
                "starts": starts[beatIndices] - offset,
                "ownFrom": int(partStart) - offset,
                "ownTo": int(partEnd) - offset
            }
        )
    return streams


@torch.no_grad()
def runStreams(
    simulator,
    streamEncoder,
    streams,
    blockLength,
    sink,
    inputChannels = config.MULTITHRESHOLD_LEVELS,
    startVoltages = None
):
    """Every stream side by side, from rest, with no reset (3.5): streamEncoder(first, end) gives the input steps
    [first, end) of every stream (B, end - first, C) uint8. Each beat's 32 windows of 20 steps from its window start
    are cut from the running simulation and passed to sink(stream, beatIndices, windowCounts): the stream, its beats
    (into its starts), the counts (L, len(beatIndices), 32, N) uint8. Returns the spikes of every neuron over each
    stream's own steps (L, B, N) and the own steps per stream."""
    # Every stream's beats (window starts), its own part of the record, and the runner of all the streams
    streamCount = len(streams)
    totalSteps = max(int(stream["length"]) for stream in streams)
    startsOfStream = [numpy.asarray(stream["starts"], numpy.int64) for stream in streams]
    ownRanges = numpy.array([[stream["ownFrom"], stream["ownTo"]] for stream in streams])
    runner = StepRunner(simulator, streamCount, inputChannels, startVoltages = startVoltages)
    spikes = torch.zeros(
        simulator.liquidCount,
        streamCount,
        simulator.neuronCount,
        device = simulator.device,
        dtype = torch.float64
    )
    nextBeatOfStream = [0] * streamCount
    buffer, bufferStart = None, 0
    windowOffsets = torch.arange(config.WINDOW_SPAN, device = simulator.device)
    for first in range(0, totalSteps, blockLength):
        # Simulate a block of steps; count each stream's spikes over its own part
        end = min(first + blockLength, totalSteps)
        inputSpikes = streamEncoder(first, end)
        blockSpikes = torch.zeros(
            simulator.liquidCount,
            streamCount,
            end - first,
            simulator.neuronCount,
            device = simulator.device,
            dtype = torch.uint8
        )
        for i in range(end - first):
            blockSpikes[:, :, i] = runner.step(inputSpikes[:, i]).to(torch.uint8)
        for i in range(streamCount):
            ownFirst, ownEnd = max(ownRanges[i, 0], first) - first, min(ownRanges[i, 1], end) - first
            if ownEnd > ownFirst:
                spikes[:, i] += blockSpikes[:, i, ownFirst:ownEnd].sum(1, dtype = torch.float64)

        # Cut the windows of every beat whose 640 steps have ended, and hand them to the sink
        buffer = blockSpikes if buffer is None else torch.cat([buffer, blockSpikes], 2)
        for i in range(streamCount):
            beatIndices = []
            while (
                nextBeatOfStream[i] < len(startsOfStream[i])
                and startsOfStream[i][nextBeatOfStream[i]] + config.WINDOW_SPAN <= end
            ):
                beatIndices.append(nextBeatOfStream[i])
                nextBeatOfStream[i] += 1
            if beatIndices:
                windowStarts = torch.as_tensor(startsOfStream[i][beatIndices] - bufferStart, device = simulator.device)
                windows = buffer[:, i][:, windowStarts[:, None] + windowOffsets[None, :]]           # (L, K, 640, N)
                sink(
                    i,
                    numpy.array(beatIndices),
                    windows.view(
                        simulator.liquidCount,
                        len(beatIndices),
                        config.WINDOW_COUNT,
                        config.WINDOW_STEPS,
                        simulator.neuronCount
                    ).sum(3, dtype = torch.int32).clamp(max = 255).to(torch.uint8)
                    .cpu().numpy()
                )

        # Keep only the steps a beat not cut yet may still need
        keptFrom = max(bufferStart, end - config.WINDOW_SPAN)     # a beat not yet cut starts after end - 640
        buffer = buffer[:, :, keptFrom - bufferStart:]
        bufferStart = keptFrom
    if any(nextBeatOfStream[i] != len(startsOfStream[i]) for i in range(streamCount)):
        raise RuntimeError("some beats were not cut")
    return spikes.cpu().numpy(), ownRanges[:, 1] - ownRanges[:, 0]

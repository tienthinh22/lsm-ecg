"""Inputs for Maass's liquid and running them (3.4, 4.8.1): jittered spike trains, Poisson trains, starting voltages
between rest and threshold, and a stacked run of many inputs from those voltages. Shared by the calibration, the
memory test and the forgetting time."""
import numpy
import torch

from lsm_ecg.config import config
from lsm_ecg.simulate.maass_simulator import MaassSimulator
from lsm_ecg.simulate.step_runner import StepRunner

SAMPLE_MILLISECONDS = 1000.0 / config.SAMPLING_RATE


def jitter(spikes, generator, standardDeviationMilliseconds = config.JITTER_MILLISECONDS):
    """Each spike moved by a Gaussian amount (SD 4 ms), rounded to the nearest sample; moved outside: dropped."""
    stepCount, channelCount = spikes.shape
    jittered = numpy.zeros((stepCount, channelCount), numpy.uint8)
    spikeSteps, spikeChannels = numpy.nonzero(spikes)
    repeats = spikes[spikeSteps, spikeChannels].astype(int)
    spikeSteps, spikeChannels = numpy.repeat(spikeSteps, repeats), numpy.repeat(spikeChannels, repeats)
    movedSteps = spikeSteps + numpy.rint(
        generator.normal(0, standardDeviationMilliseconds / SAMPLE_MILLISECONDS, len(spikeSteps))
    ).astype(int)
    inside = (movedSteps >= 0) & (movedSteps < stepCount)
    numpy.add.at(jittered, (movedSteps[inside], spikeChannels[inside]), 1)
    return jittered


def poissonTrains(trainCount, stepCount, rateHertz, seed, stream):
    """Poisson trains of stepCount samples on one channel: spike counts per sample (Maass's own input)."""
    return numpy.random.default_rng([seed, stream]).poisson(
        rateHertz * SAMPLE_MILLISECONDS / 1000.0,
        (trainCount, stepCount, 1)
    ).astype(numpy.uint8)


def startVoltages(neuronCount, seed, stream, inputCount):
    """Starting voltages uniform between rest (0.9) and the threshold, per input, from (seed, stream, input)."""
    return numpy.stack(
        [
            numpy.random.default_rng([int(seed), int(stream), i]).uniform(config.REST_LEVEL, 1.0, neuronCount)
            for i in range(inputCount)
        ]
    )


def maassSimulator(liquids, gains, inputSize, settings, device):
    """Maass's simulator for the liquids at their gains and the input size, with the session's sub-steps."""
    return MaassSimulator(liquids, gains, inputSize, settings.subSteps, device)


@torch.no_grad()
def runInputs(simulator, inputs, voltages, stepCount, readStep = None, batchSize = 1000):
    """Each input from its starting voltages ((L, n, N)) for stepCount steps. Returns the spikes of every neuron over
    the steps (L, n, N), and the 30 ms-filtered state at the end of step readStep (L, n, N) if readStep is set."""
    liquidCount, inputCount = simulator.liquidCount, len(inputs)
    counts = numpy.zeros((liquidCount, inputCount, simulator.neuronCount))
    states = numpy.zeros((liquidCount, inputCount, simulator.neuronCount)) if readStep is not None else None
    for start in range(0, inputCount, batchSize):
        batchInputs = torch.as_tensor(inputs[start:start + batchSize], device = simulator.device)
        runner = StepRunner(
            simulator,
            len(batchInputs),
            batchInputs.shape[2],
            startVoltages = voltages[:, start:start + batchSize],
            filtered = readStep is not None
        )
        batchCounts = torch.zeros(
            liquidCount,
            len(batchInputs),
            simulator.neuronCount,
            device = simulator.device,
            dtype = torch.float64
        )
        for i in range(stepCount):
            batchCounts += runner.step(batchInputs[:, i] if i < batchInputs.shape[1] else None)
            if i == readStep:
                states[:, start:start + len(batchInputs)] = runner.state["filteredSpikes"].double().cpu().numpy()
        counts[:, start:start + len(batchInputs)] = batchCounts.cpu().numpy()
    return counts, states

"""Maass's liquid on the ECG (3.4): its input size and its gain g, set for a front end on DS1 beats without labels.

The input size makes the input-receiving neurons fire on the ECG at the rate they fire on Maass's own input; the gain
maximises the rank measure of Legenstein and Maass (kernel quality minus generalisation rank, Section 2.4.4) over a
grid of gains, the smallest gain within one standard error of the best taken."""
import math

import numpy

from lsm_ecg.config import config
from lsm_ecg.liquids import construction
from lsm_ecg.maass import stimulation


def rankSets(spikesOf, beatCount, calibrationBeatCount, generalisationCopies, seed = 1):
    """The rank measure's inputs: calibrationBeatCount different beats (kernel quality) and generalisationCopies
    jittered copies of each of 4 more beats (generalisation), drawn without labels from beatCount.
    spikesOf(rows) -> (len, T, C) uint8."""
    generator = numpy.random.default_rng([seed, 51])
    picked = numpy.sort(generator.choice(beatCount, calibrationBeatCount + config.GENERALISATION_BEATS, replace = False))
    permuted = generator.permutation(picked)
    kernelQualityRows = numpy.sort(permuted[:calibrationBeatCount])
    generalisationRows = numpy.sort(permuted[calibrationBeatCount:])
    baseSpikes = spikesOf(generalisationRows)
    generalisationSpikes = numpy.stack(
        [
            stimulation.jitter(baseSpikes[iBeat], numpy.random.default_rng([seed, 31, iBeat, iCopy]))
            for iBeat in range(config.GENERALISATION_BEATS)
            for iCopy in range(generalisationCopies)
        ]
    )
    return {
        "kernelQuality": spikesOf(kernelQualityRows),
        "generalisation": generalisationSpikes,
        "kernelQualityRows": kernelQualityRows,
        "generalisationRows": generalisationRows
    }


def inputRate(liquids, inputSize, inputs, settings, device, stream = 5):
    """Mean rate (Hz) of the input-receiving neurons with the internal connections off, over the steps of each input
    (577; 641 for latency coding), averaged over the liquids (seeds)."""
    controls = [construction.withoutConnections(liquid) for liquid in liquids]
    voltages = numpy.stack(
        [
            stimulation.startVoltages(liquid.neuronCount, liquid.metadata["seed"], stream, len(inputs))
            for liquid in liquids
        ]
    )
    stepCount = inputs.shape[1]
    counts, _ = stimulation.runInputs(
        stimulation.maassSimulator(controls, 0.0, inputSize, settings, device),
        inputs,
        voltages,
        stepCount
    )
    rates = [
        counts[i][:, liquid.inputNeuronMask].mean() / (stepCount * stimulation.SAMPLE_MILLISECONDS / 1000.0) for i,
        liquid in enumerate(liquids)
    ]
    return float(numpy.mean(rates))


def bisectInputSize(liquids, inputs, targetHertz, settings, device, log = print, iterations = 40):
    """The input size at which the input-receiving neurons fire at targetHertz (within 1%), by bisection on a log
    scale; the rate grows with the input size."""
    # Double the upper end until it fires at least at the target
    low, high = 0.0, 0.05
    highRate = inputRate(liquids, high, inputs, settings, device)
    while highRate < targetHertz:
        low, high = high, high * 2
        highRate = inputRate(liquids, high, inputs, settings, device)
        if high > 1e3:
            raise RuntimeError(f"input calibration: {highRate:.2f} Hz < {targetHertz:.2f} Hz even at input size {high}")

    # Bisect (geometric middle), keeping the size whose rate came closest
    best, bestRate = high, highRate
    for _ in range(iterations):
        middle = math.sqrt(low * high) if low > 0 else high / 2
        rate = inputRate(liquids, middle, inputs, settings, device)
        if abs(rate - targetHertz) < abs(bestRate - targetHertz):
            best, bestRate = middle, rate
        if abs(rate - targetHertz) <= config.RATE_TOLERANCE * targetHertz:
            break
        low, high = (middle, high) if rate < targetHertz else (low, middle)
    log(f"    input size {best:.5g}: input neurons {bestRate:.3f} Hz (Maass's {targetHertz:.3f} Hz)")
    return float(best), float(bestRate)


def effectiveRank(states):
    """The rank of a matrix of states (rows: inputs), as the effective rank (Roy and Vetterli): exp of the entropy
    of the normalised singular values of the centred matrix; 0 for a matrix of equal rows."""
    states = numpy.asarray(states, numpy.float64)
    singularValues = numpy.linalg.svd(states - states.mean(0, keepdims = True), compute_uv = False)
    if singularValues.sum() <= 0:
        return 0.0
    shares = singularValues / singularValues.sum()
    shares = shares[shares > 0]
    return float(numpy.exp(-(shares * numpy.log(shares)).sum()))


def rankMeasure(liquids, gains, inputSize, sets, settings, device, maximumRows = 3e7):
    """Kernel quality minus generalisation rank of every liquid at every g (Section 2.4.4): states (spikes filtered
    with 30 ms) at R + 300 ms, from starting voltages between rest and threshold. Every (liquid, g) is one block of
    one stacked run. Returns {(seed, g): {sep, gen, gap, rate_hz}}."""
    # Every (liquid, g) pair, as many per stacked run as fit in maximumRows
    pairs = [(liquid, float(gain)) for gain in gains for liquid in liquids]
    measureOfPair = {}
    pairsPerRun = max(
        1,
        int(
            maximumRows // max(
                1,
                (len(sets["kernelQuality"]) + len(sets["generalisation"]))
                * max(liquid.synapseCount for liquid in liquids)
            )
        )
    )
    for start in range(0, len(pairs), pairsPerRun):
        group = pairs[start:start + pairsPerRun]
        simulator = stimulation.maassSimulator(
            [liquid for liquid, _ in group],
            [gain for _, gain in group],
            inputSize,
            settings,
            device
        )

        # The filtered states of both sets, read at R + 300 ms
        resultOfSet = {}
        for setName, stream in (("kernelQuality", 1), ("generalisation", 2)):
            inputs = sets[setName]
            voltages = numpy.stack(
                [
                    stimulation.startVoltages(liquid.neuronCount, liquid.metadata["seed"], stream, len(inputs))
                    for liquid, _ in group
                ]
            )
            resultOfSet[setName] = stimulation.runInputs(
                simulator,
                inputs,
                voltages,
                config.STATE_READ_SAMPLE + 1,
                readStep = config.STATE_READ_SAMPLE
            )

        # Each pair's two ranks, their difference, and the liquid's rate on the kernel-quality beats
        for i, (liquid, gain) in enumerate(group):
            kernelQuality = effectiveRank(resultOfSet["kernelQuality"][1][i])
            generalisation = effectiveRank(resultOfSet["generalisation"][1][i])
            rate = resultOfSet["kernelQuality"][0][i].mean() / (
                (config.STATE_READ_SAMPLE + 1) * stimulation.SAMPLE_MILLISECONDS / 1000.0
            )
            measureOfPair[(liquid.metadata["seed"], gain)] = {
                "sep": kernelQuality,
                "gen": generalisation,
                "gap": kernelQuality - generalisation,
                "rate_hz": float(rate)
            }
    return measureOfPair


def chooseGain(gapsOfGain):
    """gapsOfGain: {g: [gap of each seed]}. Among g > 0: the largest mean gap wins; a g whose mean is at least the
    best mean minus its standard error over the seeds is tied with it (the one-standard-error rule), and the smallest
    tied g is taken (3.4). Returns (chosen, best)."""
    candidates = sorted(gain for gain in gapsOfGain if gain > 0)
    meanOfGain = {gain: float(numpy.mean(gapsOfGain[gain])) for gain in candidates}
    best = max(candidates, key = lambda gain: (meanOfGain[gain], -gain))
    bestGaps = numpy.asarray(gapsOfGain[best], numpy.float64)
    standardError = float(bestGaps.std(ddof = 1) / numpy.sqrt(len(bestGaps))) if len(bestGaps) > 1 else 0.0
    threshold = meanOfGain[best] - standardError - 1e-12 * max(1.0, abs(meanOfGain[best]))
    return min(gain for gain in candidates if meanOfGain[gain] >= threshold), best


def gainSweep(liquids, inputSize, sets, settings, device, log = print):
    """The grid 0, 0.1, 0.3, 1, 3, ..., 1000 (SMOKE: fewer), then g* x 1.4^k (k = -3..3) around the best g*."""
    rowOfGain = {}

    def measure(gains, stage):
        """Measure the gains not measured yet, and log each one's mean over the seeds."""
        newGains = [gain for gain in gains if gain not in rowOfGain]
        if not newGains:
            return
        measureOfPair = rankMeasure(liquids, newGains, inputSize, sets, settings, device)
        for gain in newGains:
            perSeed = [measureOfPair[(liquid.metadata["seed"], gain)] for liquid in liquids]
            rowOfGain[gain] = {
                "g": gain,
                "stage": stage,
                "gap_seeds": [seedMeasure["gap"] for seedMeasure in perSeed],
                **{
                    key: float(numpy.mean([seedMeasure[key] for seedMeasure in perSeed]))
                    for key in ("sep", "gen", "gap", "rate_hz")
                }
            }
            log(
                f"    g = {gain:<9.4g} kernel quality {rowOfGain[gain]['sep']:.2f}, generalisation "
                f"{rowOfGain[gain]['gen']:.2f}, difference {rowOfGain[gain]['gap']:.2f}, "
                f"{rowOfGain[gain]['rate_hz']:.2f} Hz"
            )
    measure([float(gain) for gain in settings.coarseGains], "grid")
    _, best = chooseGain({gain: row["gap_seeds"] for gain, row in rowOfGain.items()})
    measure(
        [
            best * config.FINE_GAIN_FACTOR ** power for power in range(
                -settings.fineGainSteps,
                settings.fineGainSteps + 1
            ) if power
        ],
        "fine"
    )
    chosen, best = chooseGain({gain: row["gap_seeds"] for gain, row in rowOfGain.items()})
    return chosen, best, [rowOfGain[gain] for gain in sorted(rowOfGain)]


def calibrate(beatsSpikes, beatCount, inputChannels, settings, device, log = print):
    """Maass's two numbers for one front end, from DS1 beats without labels (3.4): (1) the input size at which the
    input-receiving neurons fire on the ECG at the rate they fire on Maass's own input (20 Hz Poisson, his input size
    0.12, internal connections off); (2) the gain g by the rank measure. beatsSpikes(rows) -> the front end's encoded
    DS1 beats, inputChannels channels (the liquid's recurrent synapses do not depend on them)."""
    # The target: the input neurons' rate on Maass's own input, at his input size
    seeds = list(settings.seeds)
    oneChannelLiquids = [construction.maassLiquid(seed, inputChannels = 1) for seed in seeds]
    maassInput = stimulation.poissonTrains(
        settings.calibrationBeats,
        config.SEGMENT_LENGTH,
        config.MAASS_LIQUID["inputRateHertz"],
        1,
        61
    )
    targetRate = inputRate(oneChannelLiquids, config.MAASS_INPUT_PER_SPIKE, maassInput, settings, device)
    log(f"  Maass's input-receiving neurons on his own input: {targetRate:.3f} Hz")

    # The input size that matches it on the ECG, then the gain
    sets = rankSets(beatsSpikes, beatCount, settings.calibrationBeats, settings.generalisationCopies)
    liquids = [construction.maassLiquid(seed, inputChannels) for seed in seeds]
    rateAtMaassSize = inputRate(liquids, config.MAASS_INPUT_PER_SPIKE, sets["kernelQuality"], settings, device)
    inputSize, rate = bisectInputSize(liquids, sets["kernelQuality"], targetRate, settings, device, log)
    chosen, best, rows = gainSweep(liquids, inputSize, sets, settings, device, log)
    return {
        "input_scale": inputSize,
        "input_neuron_rate_hz": rate,
        "input_neuron_rate_maass_hz": targetRate,
        "input_neuron_rate_at_maass_size_hz": rateAtMaassSize,
        "input_scale_maass": config.MAASS_INPUT_PER_SPIKE,
        "g": {str(seed): chosen for seed in seeds},
        "best_g": best,
        "sweep": rows,
        "g_maass": {str(liquid.metadata["seed"]): liquid.metadata["maassGain"] for liquid in liquids},
        "seeds": seeds,
        "input_channels": int(inputChannels),
        "n_sub": settings.subSteps,
        "cal_beats": settings.calibrationBeats,
        "gen_copies": settings.generalisationCopies,
        "sep_rows": sets["kernelQualityRows"].tolist(),
        "gen_rows": sets["generalisationRows"].tolist()
    }

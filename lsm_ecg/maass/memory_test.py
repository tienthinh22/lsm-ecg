"""The memory test of [5, Figs. 4-5] on our build of Maass's liquid (3.4): a 1 s input of four 250 ms segments, each
one of two templates; a linear readout of the state at the end recalls which template each segment held. Run with
and without the liquid's loops, at Maass's own scaling and at M1's settings."""
import math

import numpy

from lsm_ecg.config import config
from lsm_ecg.liquids import construction
from lsm_ecg.maass import stimulation


def segmentInputs(seed, inputCount, rateHertz, channels, poissonCounts):
    """Four 250 ms segments, each one of two templates (Poisson trains on each channel), the whole input jittered by
    4 ms. Labels: which template, per segment. M1's version thins one draw (rateHertz sets the spike probability)."""
    parameters = config.MEMORY_TEST
    generator = numpy.random.default_rng([seed, 71])
    segmentSteps = int(round(parameters["segmentMilliseconds"] / stimulation.SAMPLE_MILLISECONDS))
    if poissonCounts:
        templates = generator.poisson(
            rateHertz * stimulation.SAMPLE_MILLISECONDS / 1000.0,
            (parameters["segments"], 2, segmentSteps, channels)
        ).astype(numpy.uint8)
    else:
        templates = (
            generator.random((parameters["segments"], 2, segmentSteps, channels))
            < rateHertz * stimulation.SAMPLE_MILLISECONDS / 1000.0
        ).astype(numpy.uint8)
    labels = numpy.random.default_rng([seed, 73]).integers(0, 2, (inputCount, parameters["segments"]))
    inputs = numpy.zeros((inputCount, parameters["segments"] * segmentSteps, channels), numpy.uint8)
    for i in range(inputCount):
        inputs[i] = stimulation.jitter(
            numpy.concatenate([templates[segment, labels[i, segment]] for segment in range(parameters["segments"])]),
            numpy.random.default_rng([seed, 72, i])
        )
    return inputs, labels


def segmentTask(liquid, gain, inputSize, inputs, labels, trainingCount, settings, device):
    """With and without the liquid's loops ("on", and "off": construction.withoutLoops, as the controls): a
    least-squares readout (+-1 targets) of the 30 ms-filtered state at the end of the input, per segment, trained on
    the first trainingCount inputs; accuracy on the rest (oldest segment first) and the liquid's mean rate."""
    resultOfVersion = {}
    stepCount = inputs.shape[1]
    voltages = stimulation.startVoltages(liquid.neuronCount, liquid.metadata["seed"], 4, len(inputs))[None]
    for versionName, version in (("on", liquid), ("off", construction.withoutLoops(liquid))):
        # The filtered state at the end of every input
        counts, states = stimulation.runInputs(
            stimulation.maassSimulator([version], gain, inputSize, settings, device),
            inputs,
            voltages,
            stepCount,
            readStep = stepCount - 1
        )

        # Per segment: a least-squares readout on the training inputs, scored on the rest
        statesWithBias = numpy.hstack([states[0], numpy.ones((len(inputs), 1))])
        accuracies = []
        for segment in range(labels.shape[1]):
            readoutWeights = numpy.linalg.lstsq(
                statesWithBias[:trainingCount],
                2.0 * labels[:trainingCount, segment] - 1,
                rcond = None
            )[0]
            accuracies.append(
                float(
                    (
                        (statesWithBias[trainingCount:] @ readoutWeights >= 0) == (labels[trainingCount:, segment] == 1)
                    ).mean()
                )
            )
        resultOfVersion[versionName] = {
            "accuracy_per_segment_oldest_first": accuracies,
            "rate_hz": float(
                counts.sum()
                / (len(inputs) * version.neuronCount * stepCount * stimulation.SAMPLE_MILLISECONDS / 1000.0)
            )
        }
    return resultOfVersion


def templateRate(liquid, gain, inputSize, targetHertz, settings, device, inputCount = 200, iterations = 14):
    """The template rate (Hz per channel) at which the liquid, with its connections, fires at targetHertz: bisection
    on a log scale over 0.05 .. 200 Hz."""
    low, high, best = math.log(0.05), math.log(200.0), None
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        inputs, _ = segmentInputs(
            liquid.metadata["seed"],
            inputCount,
            math.exp(middle),
            config.MEMORY_TEST["channels"],
            False
        )
        counts, _ = stimulation.runInputs(
            stimulation.maassSimulator([liquid], gain, inputSize, settings, device),
            inputs,
            stimulation.startVoltages(liquid.neuronCount, liquid.metadata["seed"], 4, inputCount)[None],
            inputs.shape[1]
        )
        rate = float(
            counts.sum()
            / (inputCount * liquid.neuronCount * inputs.shape[1] * stimulation.SAMPLE_MILLISECONDS / 1000.0)
        )
        if best is None or abs(rate - targetHertz) < abs(best[1] - targetHertz):
            best = (math.exp(middle), rate)
        if abs(rate - targetHertz) <= 0.02 * targetHertz:
            break
        low, high = (middle, high) if rate < targetHertz else (low, middle)
    return best


def memoryTest(calibration, m1Rates, settings, device, log = print):
    """The task of [5, Figs. 4-5] on our build of Maass's liquid, every seed, with and without its loops (the
    controls' version): at Maass's own scaling (his gain per seed, input size 0.12, one 20 Hz Poisson channel), and at M1's
    settings (the calibrated g and input size, 200 channels, template rate giving the liquid its DS1 rate in M1)."""
    trainingCount, testCount = settings.memoryTestSizes
    result = {
        "segments": config.MEMORY_TEST["segments"],
        "segment_ms": config.MEMORY_TEST["segmentMilliseconds"],
        "train": trainingCount,
        "test": testCount,
        "seeds": {},
        "maass_scale": {}
    }
    for seed in settings.seeds:
        # At Maass's own scaling: his gain, his input size, one 20 Hz Poisson channel
        oneChannelLiquid = construction.maassLiquid(seed, inputChannels = 1)
        inputs, labels = segmentInputs(seed, trainingCount + testCount, config.MAASS_LIQUID["inputRateHertz"], 1, True)
        taskResult = segmentTask(
            oneChannelLiquid,
            oneChannelLiquid.metadata["maassGain"],
            config.MAASS_INPUT_PER_SPIKE,
            inputs,
            labels,
            trainingCount,
            settings,
            device
        )
        result["maass_scale"][str(seed)] = {
            "g": oneChannelLiquid.metadata["maassGain"],
            "input_size": config.MAASS_INPUT_PER_SPIKE,
            **taskResult
        }

        # At M1's settings: the calibrated gain and input size, 200 channels, templates at the rate that gives the
        # liquid its rate in M1
        liquid = construction.maassLiquid(seed)
        gain, inputSize = float(calibration["g"][str(seed)]), float(calibration["input_scale"])
        rate, bisectionRate = templateRate(
            liquid,
            gain,
            inputSize,
            m1Rates[str(seed)],
            settings,
            device,
            inputCount = 16 if settings.smoke else 200
        )
        inputs, labels = segmentInputs(seed, trainingCount + testCount, rate, config.MEMORY_TEST["channels"], False)
        taskResult = segmentTask(liquid, gain, inputSize, inputs, labels, trainingCount, settings, device)
        result["seeds"][str(seed)] = {"on": taskResult["on"], "off": taskResult["off"]}
        result["m1_settings"] = result.get("m1_settings", {})
        result["m1_settings"][str(seed)] = {
            "g": gain,
            "input_size": inputSize,
            "target_rate_hz": m1Rates[str(seed)],
            "template_rate_hz": rate,
            "bisection_rate_hz": bisectionRate
        }
        maassScale = result["maass_scale"][str(seed)]
        log(
            f"  memory test seed {seed}: Maass's scale on "
            f"{numpy.round(maassScale['on']['accuracy_per_segment_oldest_first'], 3).tolist()}"
            f" off {numpy.round(maassScale['off']['accuracy_per_segment_oldest_first'], 3).tolist()}; "
            f"M1's settings on {numpy.round(taskResult['on']['accuracy_per_segment_oldest_first'], 3).tolist()} "
            f"off {numpy.round(taskResult['off']['accuracy_per_segment_oldest_first'], 3).tolist()}"
        )
    return result

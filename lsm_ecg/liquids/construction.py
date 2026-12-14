"""The two liquids (3.4, Table 3.5) and their controls (3.7).

The liquid of [1] is built by the authors' own class with corrections 1 and 2 (paperLiquid); Maass's liquid is built
here from his parameters (maassLiquid). A control keeps a liquid's neurons and input and removes either its loops
(withoutLoops: the controls B2, P2, M2, Q2 and the memory test's version without them) or every internal synapse
(withoutConnections: the input-size calibration, which measures the input neurons on their own)."""
import contextlib
import dataclasses

import numpy
import torch

from lsm_ecg.config import config
from lsm_ecg import utilities
from lsm_ecg.liquids.gamma_shape_scale import GammaShapeScale
from lsm_ecg.liquids import loops
from lsm_ecg.liquids.liquid import Liquid


def synapseTypesOf(isExcitatory):
    """The type of every (pre, post) pair of neurons: 0 E->E, 1 E->I, 2 I->E, 3 I->I."""
    presynapticExcitatory, postsynapticExcitatory = isExcitatory[:, None], isExcitatory[None, :]
    return numpy.where(
        presynapticExcitatory & postsynapticExcitatory,
        0,
        numpy.where(
            presynapticExcitatory & ~postsynapticExcitatory,
            1,
            numpy.where(~presynapticExcitatory & postsynapticExcitatory, 2, 3)
        )
    )


def sortedSynapses(weightsOrConnections, types):
    """Indices of the nonzero entries, sorted by type, then presynaptic, then postsynaptic neuron."""
    presynapticNeurons, postsynapticNeurons = numpy.nonzero(weightsOrConnections)
    order = numpy.lexsort((postsynapticNeurons, presynapticNeurons, types[presynapticNeurons, postsynapticNeurons]))
    return presynapticNeurons[order], postsynapticNeurons[order]


def withoutConnections(liquid):
    """The same liquid with all its internal connections removed: same neurons, input wiring and weights (the
    input-size calibration; the controls and the memory test use withoutLoops)."""
    noIndices = numpy.zeros(0, numpy.int64)
    noValues = numpy.zeros(0)
    dynamic = liquid.utilisations is not None
    return dataclasses.replace(
        liquid,
        presynapticNeurons = noIndices,
        postsynapticNeurons = noIndices.copy(),
        synapseTypes = noIndices.copy(),
        weights = noValues,
        utilisations = noValues.copy() if dynamic else None,
        depressionMilliseconds = noValues.copy() if dynamic else None,
        facilitationMilliseconds = noValues.copy() if dynamic else None,
        metadata = {**liquid.metadata, "connections": False}
    )


def withoutLoops(liquid):
    """A control (3.7): the same liquid without its loops. The fewest internal synapses are removed so that no chain
    of synapses leads from a neuron back to itself (loops.py): activity still spreads through the liquid, but passes
    through once and never comes back. Same neurons, input wiring, and the kept synapses' types, weights and dynamics.
    Its metadata says how many synapses were removed, and how they were chosen."""
    keep, method = loops.keptSynapses(liquid.neuronCount, liquid.presynapticNeurons, liquid.postsynapticNeurons)
    dynamic = liquid.utilisations is not None
    return dataclasses.replace(
        liquid,
        presynapticNeurons = liquid.presynapticNeurons[keep],
        postsynapticNeurons = liquid.postsynapticNeurons[keep],
        synapseTypes = liquid.synapseTypes[keep],
        weights = liquid.weights[keep],
        utilisations = liquid.utilisations[keep] if dynamic else None,
        depressionMilliseconds = liquid.depressionMilliseconds[keep] if dynamic else None,
        facilitationMilliseconds = liquid.facilitationMilliseconds[keep] if dynamic else None,
        metadata = {
            **liquid.metadata,
            "connections": "without loops",
            "removedSynapses": int((~keep).sum()),
            "loopRemoval": method
        }
    )


@contextlib.contextmanager
def gammaAsDescribed():
    """Correction 1 (3.4) while the authors' class builds a liquid: their Gamma read with a scale, mean mu."""
    original = torch.distributions.Gamma
    torch.distributions.Gamma = GammaShapeScale
    try:
        yield
    finally:
        torch.distributions.Gamma = original


def paperLiquid(authorsCode, inputChannels, inputActivity, seed):
    """The liquid of [1], built by the authors' class (LiquidStateMachine3D, commit 02e45c4) on the CPU with
    corrections 1 and 2 (3.4, 3.9): recurrent weights Gamma with mean mu (type means 0.020, 0.025, 0.050, 0.040),
    and the input size mu_in = I_target / (A_in P_in) with A_in measured on the split's training beats."""
    # The authors' class, seeded, with its Gamma read as a scale (correction 1)
    parameters = config.PAPER_LIQUID
    inputWeightMean = config.TARGET_INPUT / (inputActivity * parameters["inputProbability"])
    authorsCode.seedEverything(seed, deterministic = False)
    with gammaAsDescribed():
        authorsLiquid = authorsCode.crossValidationScript.LiquidStateMachine3D(
            inputChannels,
            parameters["inputProbability"],
            inputWeightMean,
            parameters["betaExcitatory"],
            parameters["betaInhibitory"],
            list(parameters["dimensions"]),
            parameters["excitatoryFraction"],
            1.0,
            config.PER_BEAT_STEPS,
            {
                "exc_exc": parameters["connectionScale"]["EE"],
                "exc_inh": parameters["connectionScale"]["EI"],
                "inh_exc": parameters["connectionScale"]["IE"],
                "inh_inh": parameters["connectionScale"]["II"]
            },
            parameters["lambda"],
            1,
            numpy.array([parameters["meanWeight"][synapseType] for synapseType in config.SYNAPSE_TYPES]),
            1,
            0.01,
            torch.device("cpu")
        )

    # Its network in our form: the synapses sorted by type, then presynaptic, then postsynaptic neuron
    recurrentWeights = authorsLiquid.rsv_weights.double().numpy()
    isExcitatory = authorsLiquid.is_excit.numpy().astype(bool)
    types = synapseTypesOf(isExcitatory)
    presynapticNeurons, postsynapticNeurons = sortedSynapses(recurrentWeights, types)
    return Liquid(
        kind = "paper",
        isExcitatory = isExcitatory,
        positions = authorsLiquid.coords.numpy().astype(numpy.float64),
        inputWeights = authorsLiquid.input_rsv_weights.double().numpy(),
        presynapticNeurons = presynapticNeurons,
        postsynapticNeurons = postsynapticNeurons,
        synapseTypes = types[presynapticNeurons, postsynapticNeurons],
        weights = recurrentWeights[presynapticNeurons, postsynapticNeurons],
        metadata = {"seed": int(seed), "inputActivity": float(inputActivity), "inputWeightMean": float(inputWeightMean)}
    )


def paperBeta(liquid):
    """Each neuron's leak per step in the liquid of [1]: 0.95 for excitatory, 0.80 for inhibitory neurons."""
    return numpy.where(
        liquid.isExcitatory,
        config.PAPER_LIQUID["betaExcitatory"],
        config.PAPER_LIQUID["betaInhibitory"]
    )


def paperDenseWeights(liquid):
    """The recurrent weights as a dense (pre, post) matrix."""
    recurrentWeights = numpy.zeros((liquid.neuronCount, liquid.neuronCount))
    recurrentWeights[liquid.presynapticNeurons, liquid.postsynapticNeurons] = liquid.weights
    return recurrentWeights


def dynamicParameter(normalGenerator, uniformGenerator, types, meanOfType, capAtOne):
    """U, D or F for every pair: Normal(mean, 0.5 mean); a draw at or below 0 is redrawn uniformly on (0, 2 mean);
    U at most 1."""
    means = numpy.array([meanOfType[synapseType] for synapseType in config.SYNAPSE_TYPES])[types]
    values = means + config.MAASS_LIQUID["dynamicSpread"] * means * normalGenerator.standard_normal(types.shape)
    values = numpy.where(values <= 0, uniformGenerator.random(types.shape) * 2 * means, values)
    return numpy.minimum(values, 1.0) if capAtOne else values


def maassLiquid(seed, inputChannels = config.MULTITHRESHOLD_LEVELS):
    """Maass's liquid (Table 3.5, [5]), on the CPU from the seed (independent random streams, so the 1-channel and
    the 200-channel version of a seed share every recurrent synapse). 135 neurons on 15 x 3 x 3, 80% excitatory;
    connections C exp(-(d / 2)^2), no self-connections; weights Gamma(shape 1) around Maass's type values, with
    E->E at 0.020 at g = 1 (config.MAASS_BASE_WEIGHT); U, D, F with a 50% spread; 30% of the neurons receive every
    input channel (base weights Gamma(shape 1), mean 1 onto E and 0.5 onto I neurons, Maass's 18 / 9 nA)."""
    # Neurons: types and grid positions
    parameters = config.MAASS_LIQUID
    neuronCount = int(numpy.prod(parameters["dimensions"]))
    generatorOfStream = {stream: numpy.random.default_rng([seed, stream]) for stream in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12)}
    isExcitatory = numpy.zeros(neuronCount, bool)
    isExcitatory[generatorOfStream[1].permutation(neuronCount)[:int(neuronCount * parameters["excitatoryFraction"])]] = True
    positions = numpy.stack(
        numpy.meshgrid(*[numpy.arange(size) for size in parameters["dimensions"]], indexing = "ij"),
        -1
    ).reshape(-1, 3).astype(numpy.float64)

    # Connections C exp(-(d / lambda)^2) without self-connections, weights Gamma(shape 1) around the type's base
    types = synapseTypesOf(isExcitatory)
    distances = numpy.sqrt(((positions[:, None, :] - positions[None, :, :]) ** 2).sum(-1))
    probabilities = numpy.clip(
        numpy.array([parameters["connectionScale"][synapseType] for synapseType in config.SYNAPSE_TYPES])[types]
        * numpy.exp(-(distances / parameters["lambda"]) ** 2),
        0,
        1
    )
    connections = generatorOfStream[2].random((neuronCount, neuronCount)) < probabilities
    numpy.fill_diagonal(connections, False)
    weightMagnitudes = (
        generatorOfStream[3].standard_exponential((neuronCount, neuronCount))
        * numpy.array([config.MAASS_BASE_WEIGHT[synapseType] for synapseType in config.SYNAPSE_TYPES])[types]
    )
    signedWeights = numpy.where(isExcitatory[:, None], weightMagnitudes, -weightMagnitudes)
    presynapticNeurons, postsynapticNeurons = sortedSynapses(connections, types)

    # Dynamic synapses: U, D, F around the type's means
    utilisations = dynamicParameter(generatorOfStream[4], generatorOfStream[5], types, parameters["utilisation"], True)
    depressionMilliseconds = dynamicParameter(
        generatorOfStream[6],
        generatorOfStream[7],
        types,
        {synapseType: value * 1000 for synapseType, value in parameters["depressionSeconds"].items()},
        False
    )
    facilitationMilliseconds = dynamicParameter(
        generatorOfStream[8],
        generatorOfStream[9],
        types,
        {synapseType: value * 1000 for synapseType, value in parameters["facilitationSeconds"].items()},
        False
    )

    # Input: 30% of the neurons get every channel; inhibitory neurons get half the weight
    inputNeuronCount = utilities.roundHalfUp(parameters["inputFraction"] * neuronCount)
    isInputNeuron = numpy.zeros(neuronCount, bool)
    isInputNeuron[generatorOfStream[12].permutation(neuronCount)[:inputNeuronCount]] = True
    inputWeightMeans = numpy.where(isExcitatory, 1.0, config.MAASS_INHIBITORY_INPUT_RATIO)
    inputWeights = (
        generatorOfStream[11].standard_exponential((inputChannels, neuronCount))
        * inputWeightMeans[None, :] * isInputNeuron[None, :]
    )
    weights = signedWeights[presynapticNeurons, postsynapticNeurons]
    isExcitatoryToExcitatory = types[presynapticNeurons, postsynapticNeurons] == 0
    return Liquid(
        kind = "maass",
        isExcitatory = isExcitatory,
        positions = positions,
        inputWeights = inputWeights,
        presynapticNeurons = presynapticNeurons,
        postsynapticNeurons = postsynapticNeurons,
        synapseTypes = types[presynapticNeurons, postsynapticNeurons],
        weights = weights,
        utilisations = utilisations[presynapticNeurons, postsynapticNeurons],
        depressionMilliseconds = depressionMilliseconds[presynapticNeurons, postsynapticNeurons],
        facilitationMilliseconds = facilitationMilliseconds[presynapticNeurons, postsynapticNeurons],
        metadata = {
            "seed": int(seed),
            "maassGain": float(
                config.MAASS_FIRST_SPIKE_PUSH["EE"] / numpy.abs(weights[isExcitatoryToExcitatory]).mean()
            )
        }
    )

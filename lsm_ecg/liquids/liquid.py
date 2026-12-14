"""A realised liquid (3.4, Table 3.5)."""
import dataclasses

import numpy


@dataclasses.dataclass
class Liquid:
    """A realised liquid: neuron types and positions, input weights at their size, and the recurrent synapses.

    Made by construction.paperLiquid or construction.maassLiquid, and turned into a control by
    construction.withoutLoops or construction.withoutConnections. The simulators read it; the work plan pickles it
    (liquids/), so a control can take its parent's exact network.

    Contract:
        Invariants: the synapse arrays (presynapticNeurons, postsynapticNeurons, synapseTypes, weights, and for
            Maass's liquid utilisations, depressionMilliseconds, facilitationMilliseconds) all have one entry per
            synapse, in the same order: by type (EE, EI, IE, II), then presynaptic, then postsynaptic neuron. The
            dynamic arrays are None for the liquid of [1], whose synapses are static.
        Units: weights in thresholds (one spike's push; Maass's at g = 1 and U = U-bar); times in ms, which the
            simulator turns into factors for its own time grid.
        Treat it as immutable: the controls are made with dataclasses.replace, never by changing a liquid in place.
        Pickled: its class and module path must stay lsm_ecg.liquids.liquid.Liquid, or saved liquids cannot load."""
    kind: str                         # "paper" or "maass"
    isExcitatory: numpy.ndarray       # (N,) bool
    positions: numpy.ndarray          # (N, 3) grid positions
    inputWeights: numpy.ndarray       # (channels, N) input weights at their size, >= 0
    presynapticNeurons: numpy.ndarray   # (S,) recurrent synapses, sorted by type (EE, EI, IE, II), then pre, then post
    postsynapticNeurons: numpy.ndarray
    synapseTypes: numpy.ndarray       # (S,) 0..3
    weights: numpy.ndarray            # (S,) signed weight: the push of one spike, in thresholds (Maass: at g = 1, U = U-bar)
    utilisations: numpy.ndarray = None            # (S,) dynamic synapses (Maass only)
    depressionMilliseconds: numpy.ndarray = None
    facilitationMilliseconds: numpy.ndarray = None
    metadata: dict = dataclasses.field(default_factory = dict)

    @property
    def neuronCount(self):
        """The number of neurons."""
        return len(self.isExcitatory)

    @property
    def synapseCount(self):
        """The number of recurrent synapses."""
        return len(self.presynapticNeurons)

    @property
    def inputNeuronMask(self):
        """Which neurons receive input from at least one channel."""
        return (self.inputWeights != 0).any(0)

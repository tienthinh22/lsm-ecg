"""The liquid of [1] in our simulator (3.9): one step per ECG sample, Eqs. 16-19 of [1] (the update as described,
correction 3):
    i[t] = x[t] W_in + s[t-1] W_rec,  u~ = beta u + i,  s[t] = [u~ >= 1],  u = u~ - s[t]
Several liquids run side by side as a leading dimension of every tensor; the beats or streams are the batch
dimension."""
import numpy
import torch

from lsm_ecg.liquids import construction
from lsm_ecg import utilities


class PaperSimulator:
    """The liquid of [1] in our simulator: one step per ECG sample, the update of Eqs. 16-19 (correction 3).

    Several liquids run side by side: every tensor has the liquids as its first dimension and the rows (beats or
    streams) as its second.

    Use it through simulate.makeSimulator and StepRunner.

    Contract:
        Requires: liquids of kind "paper" with the same neuron count; a state from initialState.
        Guarantees: step() changes only the state it is given; it has one phase (phases = 1).
        Thread safety: one thread per state."""
    kind = "paper"

    def __init__(self, liquids, device, dataType = torch.float32):
        """The liquids' input weights, dense recurrent weights and leaks, stacked, on the device."""
        self.device, self.dataType, self.liquidCount, self.neuronCount = (
            device,
            dataType,
            len(liquids),
            liquids[0].neuronCount
        )
        self.inputWeights = utilities.asTensor(
            numpy.stack([liquid.inputWeights for liquid in liquids]),
            device,
            dataType
        )                                          # (L, C, N)
        self.recurrentWeights = utilities.asTensor(
            numpy.stack([construction.paperDenseWeights(liquid) for liquid in liquids]),
            device,
            dataType
        )   # (L, N, N): pre x post
        self.membraneDecay = utilities.asTensor(
            numpy.stack([construction.paperBeta(liquid) for liquid in liquids])[:, None, :],
            device,
            dataType
        )
        self.subSteps, self.phases = 1, 1

    def initialState(self, rowCount, startVoltages = None):
        """The state of rowCount rows at rest (voltage 0, or startVoltages), no spikes."""
        zeros = torch.zeros(self.liquidCount, rowCount, self.neuronCount, device = self.device, dtype = self.dataType)
        return {
            "voltage": zeros.clone() if startVoltages is None
            else utilities.asTensor(startVoltages, self.device, self.dataType).expand_as(zeros).clone(),
            "spikes": zeros
        }

    def step(self, state, inputSpikes, phase = 0, forcedSpikes = None, trace = None):
        """One input step of the rows in state (from initialState). One phase only: phase is ignored."""
        current = torch.matmul(inputSpikes, self.inputWeights) + torch.bmm(state["spikes"], self.recurrentWeights)
        voltage = self.membraneDecay * state["voltage"] + current
        spikes = (voltage >= 1.0).to(self.dataType)
        if forcedSpikes is not None:
            state["forcedFlips"] = state.get("forcedFlips", 0) + int((spikes != forcedSpikes[0]).sum())
            spikes = forcedSpikes[0].to(self.dataType)
        state["voltage"].copy_(voltage - spikes)
        state["spikes"].copy_(spikes)
        if trace is not None:
            trace.append({"voltage": state["voltage"].clone(), "voltageBeforeReset": voltage, "current": current})
        return spikes

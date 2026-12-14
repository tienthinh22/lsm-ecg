"""What the liquid units have in common, fed per beat or streamed (3.5, 3.7): which seeds a unit must run and simulate,
the controls without loops, the settings of Maass's liquid from its calibration, and the firing statistics."""
import os

from lsm_ecg.config import config
from lsm_ecg.environment import environment
from lsm_ecg.liquids import construction


class LiquidUnits:
    """The parts of a liquid unit (a liquid row on one front end and one split) shared by both ways of feeding.

    One part of WorkPlan (plan/work_plan.py). A unit runs the seeds that still miss a fit, a state or a liquid it
    keeps; of those it simulates only the seeds whose states are not saved yet, so a unit restarted after its
    simulation only redoes its fits.

    Contract:
        Requires: the composite sets self.context, self.settings, and has the paths and fits parts.
        Guarantees: seedsToRun and mustSimulate only read the disk; controlOf takes the parent's saved liquid, so a
            control and its parent always share neurons, input and the kept synapses.
        Raises: controlOf raises FileNotFoundError when the parent's liquid is not saved on this machine;
            maassSettings when the front end's calibration is missing."""

    def seedsToRun(self, row, frontEnd, split, configurations, keepLiquid):
        """The seeds a unit must still work on: a fit missing, on the final split a state missing, or a liquid it
        keeps missing."""
        resultStore, training = self.context.resultStore, self.trainingOf(split)
        return [
            seed for seed in self.settings.seeds
            if not all(
                resultStore.fitDone(resultStore.fitIdentifier(row, configuration, seed, training))
                for configuration in configurations
            )
            or (
                split == "final" and not all(
                    os.path.exists(self.statePath(row, frontEnd, seed, setName)) for setName in ("DS1", "DS2")
                )
            )
            or (keepLiquid and not os.path.exists(self.liquidPath(row, frontEnd, split, seed)))
        ]

    def mustSimulate(self, row, frontEnd, split, seed, keepLiquid):
        """Whether a seed of a liquid unit must be simulated (again): a liquid it keeps is missing, or its states are
        (on the final split: DS1's and DS2's, and the firing statistics; on a CV run: its cv_states file). Saved
        states are never simulated again: a unit restarted after its simulation only redoes its fits."""
        if (keepLiquid and not os.path.exists(self.liquidPath(row, frontEnd, split, seed))):
            return True
        if (split == "final"):
            return not (
                all(os.path.exists(self.statePath(row, frontEnd, seed, setName)) for setName in ("DS1", "DS2"))
                and os.path.exists(self.statsPath(row, frontEnd, seed))
            )
        return not os.path.exists(self.crossValidationStatePath(row, frontEnd, seed, split))

    def controlOf(self, row, frontEnd, split, seed):
        """A control: its parent's saved liquid without loops (3.7); M1's and Q1's is the same on every split."""
        parent = self.loadLiquid(self.liquidPath(config.PARENT_OF_ROW[row], frontEnd, split, seed))
        control = construction.withoutLoops(parent)
        environment.log(
            f"    {row} {config.frontEndTag(frontEnd)} {split} seed {seed}: without loops, "
            f"{control.metadata['removedSynapses']} of {parent.synapseCount} synapses removed "
            f"({control.metadata['loopRemoval']})"
        )
        return control

    def maassSettings(self, frontEnd, seeds):
        """Maass's liquid at the front end's calibration (3.4): the gain of each seed, the input size for each seed,
        and the information logged and saved per liquid."""
        calibration = self.requiredJSON(self.calibrationPath(frontEnd))
        gains = [float(calibration["g"][str(seed)]) for seed in seeds]
        inputSize = float(calibration["input_scale"])
        return gains, [inputSize] * len(seeds), [{"g": gain, "input_size": inputSize} for gain in gains]

    @staticmethod
    def paperInformation(liquids):
        """The information saved per liquid of [1]: A_in and the input weights' mean mu_in (3.4, correction 2)."""
        return [
            {"A_in": liquid.metadata.get("inputActivity"), "mu_in": liquid.metadata.get("inputWeightMean")}
            for liquid in liquids
        ]

    def firingStats(self, liquids, spikes, seconds, extra):
        """Per liquid: mean rate (Hz) over all neurons and by type, share of silent neurons; spikes (L, N) summed."""
        statistics = []
        for i, liquid in enumerate(liquids):
            rates = spikes[i] / seconds
            statistics.append(
                {
                    "rate_hz": float(rates.mean()),
                    "rate_E_hz": float(rates[liquid.isExcitatory].mean()),
                    "rate_I_hz": float(rates[~liquid.isExcitatory].mean()),
                    "silent_share": float((spikes[i] == 0).mean()),
                    "neurons": int(liquid.neuronCount),
                    "synapses": int(liquid.synapseCount),
                    "seconds_of_input": float(seconds),
                    **extra[i]
                }
            )
        return statistics

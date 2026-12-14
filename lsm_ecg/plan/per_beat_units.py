"""The units fed per beat (3.5): A1 (no liquid), and B1, B2, Q1, Q2, whose liquids start from rest at every beat."""
import time

import numpy

from lsm_ecg.config import config
from lsm_ecg.encode import encode
from lsm_ecg.environment import environment
from lsm_ecg.liquids import construction
from lsm_ecg.simulate import simulate


class PerBeatUnits:
    """Units fed one beat at a time: each beat's segment is encoded and simulated on its own from rest for 650 steps,
    its input silent after the segment (3.5); the readout gets the 32 windows of counts (3.6).

    One part of WorkPlan (plan/work_plan.py). A1 has no liquid: its features are the encoded input's own window
    counts. B1 is the liquid of [1] (A_in from the split's training beats), Q1 Maass's liquid at its front end's
    calibration; B2 and Q2 are their controls without loops.

    Contract:
        Requires: the composite's paths, front ends, fits and liquid-unit parts; Q1 and Q2 need the front end's
            calibration, B2 and Q2 their parent's saved liquid.
        Guarantees: the states and liquids are written before the unit's fits are queued; the unit's marker is
            written by the fit pool once every fit and file is there (Fits.unitCheck).
        Raises: whatever the simulation or a missing input file raises; the job loop records the failure."""

    def runA1(self, frontEnd, split):
        """A1's unit: the encoded beats' window counts as features, and their fits."""
        job = f"A1/{config.frontEndTag(frontEnd)}/{split}"
        configurations = config.configurationsAt(self.configurationsOf("A1", split), frontEnd)
        training = self.trainingOf(split)
        if not self.fitsDone("A1", configurations, training):
            normalisedDS1, normalisedDS2, _ = self.normalised(frontEnd[0], frontEnd[1], split)
            featuresDS1 = self.encoderCounts(normalisedDS1, frontEnd, split, "DS1")
            featuresDS2 = (
                self.encoderCounts(normalisedDS2, frontEnd, split, "DS2") if normalisedDS2 is not None else None
            )
            self.submitFits(job, "A1", frontEnd, None, training, configurations, featuresDS1, featuresDS2)
        self.context.fitPool.close(job, self.unitCheck("A1", frontEnd, split, configurations))

    def runPerBeat(self, row, frontEnd, split):
        """A per-beat liquid unit (B1, B2, Q1, Q2): simulate the seeds whose states are missing, save their states,
        statistics and liquids, then queue every needed seed's fits."""
        job = f"{row}/{config.frontEndTag(frontEnd)}/{split}"
        configurations = config.configurationsAt(self.configurationsOf(row, split), frontEnd)
        isFinal = split == "final"
        keepLiquid = self.keepsLiquid(row, split)
        neededSeeds = self.seedsToRun(row, frontEnd, split, configurations, keepLiquid)
        simulatedSeeds = [seed for seed in neededSeeds if self.mustSimulate(row, frontEnd, split, seed, keepLiquid)]
        if simulatedSeeds:
            normalisedDS1, normalisedDS2, percentiles = self.normalised(frontEnd[0], frontEnd[1], split)
            liquids, gains, inputSizes, informationOfLiquid = self.perBeatLiquids(
                row,
                frontEnd,
                split,
                simulatedSeeds,
                normalisedDS1
            )

            # Simulate every set's beats in batches, the seeds stacked or one at a time; keep each liquid's window
            # counts per set and its spikes over DS1
            startTime = time.time()
            windowCountsOfSet = {
                setName: [
                    numpy.zeros((len(normalisedBeats), config.WINDOW_COUNT * liquid.neuronCount), numpy.uint8)
                    for liquid in liquids
                ]
                for setName,
                normalisedBeats in (("DS1", normalisedDS1), ("DS2", normalisedDS2)) if normalisedBeats is not None
            }
            spikes = numpy.zeros((len(liquids), liquids[0].neuronCount))
            for setName, normalisedBeats in (("DS1", normalisedDS1), ("DS2", normalisedDS2)):
                if normalisedBeats is None:
                    continue
                for group in self.stackGroups(liquids, row):
                    simulator = simulate.makeSimulator(
                        [liquids[i] for i in group],
                        self.context.device,
                        gains = [gains[i] for i in group],
                        inputSizes = [inputSizes[i] for i in group],
                        subSteps = self.settings.subSteps
                    )
                    runner = None
                    for start, inputSpikes in encode.batches(
                        self.context.authorsCode,
                        normalisedBeats,
                        frontEnd[2],
                        self.context.device,
                        self.settings.simulationBatchCount,
                        (config.frontEndTag(frontEnd), split, setName)
                    ):
                        windowCounts, neuronSpikes, runner = simulate.runBeats(simulator, inputSpikes, runner = runner)
                        windowCounts = windowCounts.cpu().numpy()
                        for iStacked, iLiquid in enumerate(group):
                            windowCountsOfSet[setName][iLiquid][start:start + len(inputSpikes)] = (
                                windowCounts[iStacked].reshape(len(inputSpikes), -1)
                            )
                        if setName == "DS1":
                            spikes[group] += neuronSpikes.cpu().numpy()
                    del simulator, runner
            seconds = time.time() - startTime

            # Timings and firing statistics
            self.context.timings.setdefault(f"{row}_sim", []).append(
                {
                    "front_end": config.frontEndTag(frontEnd),
                    "split": split,
                    "seeds": simulatedSeeds,
                    "seconds": seconds,
                    "beats": int(len(normalisedDS1) + (len(normalisedDS2) if isFinal else 0))
                }
            )
            statistics = self.firingStats(
                liquids,
                spikes,
                len(normalisedDS1) * config.WINDOW_SPAN / config.SAMPLING_RATE,
                [
                    {
                        "split": split,
                        "seed": seed,
                        "front_end": config.frontEndTag(frontEnd),
                        "percentiles": percentiles,
                        **informationOfLiquid[i]
                    }
                    for i,
                    seed in enumerate(simulatedSeeds)
                ]
            )

            # Save each seed's liquid, statistics and states (a CV split's states go to the scratch folder)
            for i, seed in enumerate(simulatedSeeds):
                environment.log(
                    f"    {row} {config.frontEndTag(frontEnd)} {split} seed {seed}: "
                    f"{statistics[i]['rate_hz']:.2f} Hz, {informationOfLiquid[i]}, {seconds:.0f} s"
                )
                if keepLiquid:
                    self.saveLiquid(liquids[i], self.liquidPath(row, frontEnd, split, seed))
                if isFinal:
                    environment.saveJSON(statistics[i], self.statsPath(row, frontEnd, seed))
                    for setName in ("DS1", "DS2"):
                        environment.saveNPY(self.statePath(row, frontEnd, seed, setName), windowCountsOfSet[setName][i])
                else:
                    environment.saveNPY(
                        self.crossValidationStatePath(row, frontEnd, seed, split),
                        windowCountsOfSet["DS1"][i]
                    )
            del windowCountsOfSet
        for seed in neededSeeds:
            self.fitFromStates(job, row, frontEnd, split, seed, configurations)
        self.context.fitPool.close(job, self.unitCheck(row, frontEnd, split, configurations))

    def perBeatLiquids(self, row, frontEnd, split, seeds, normalisedDS1):
        """(liquids, g, input size, information) of a per-beat row: B1 the liquid of [1] (A_in from the split's
        training beats), B2 its control; Q1 Maass's liquid of the seed with the encoding's input channels (M1's
        network) at its front end's calibrated g and input size, Q2 Q1's saved liquid without loops."""
        if row in ("Q1", "Q2"):
            gains, inputSizes, information = self.maassSettings(frontEnd, seeds)
            liquids = [
                construction.maassLiquid(seed, config.INPUT_CHANNELS_OF_ENCODING[frontEnd[2]]) if row == "Q1"
                else self.controlOf(row, frontEnd, split, seed) for seed in seeds
            ]
            return liquids, gains, inputSizes, information
        if row == "B1":
            inputActivity = self.inputActivity(normalisedDS1, frontEnd, split)
            liquids = [
                construction.paperLiquid(
                    self.context.authorsCode,
                    config.INPUT_CHANNELS_OF_ENCODING[frontEnd[2]],
                    inputActivity,
                    seed
                )
                for seed in seeds
            ]
        else:
            liquids = [self.controlOf(row, frontEnd, split, seed) for seed in seeds]
        ones = [1.0] * len(seeds)
        return liquids, ones, ones, self.paperInformation(liquids)

    def stackGroups(self, liquids, row):
        """Seeds side by side (stacked) or one at a time (STACK_SEEDS; "AUTO": the benchmark's choice on this
        machine)."""
        stackSeeds, _ = self.context.streamingSwitches(row, None)
        return [list(range(len(liquids)))] if stackSeeds else [[i] for i in range(len(liquids))]

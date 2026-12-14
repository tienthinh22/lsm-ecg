"""The jobs on Maass's liquid outside the units (3.4, 4.8.1): its calibration for a front end, the memory test, and
M1's forgetting time."""
import dataclasses
import time

from lsm_ecg.config import config
from lsm_ecg.encode import normalisation
from lsm_ecg.environment import environment
from lsm_ecg.liquids import construction
from lsm_ecg.maass import calibrate, forgetting_time, memory_test


class MaassJobs:
    """The calibration (cal/<front end>), the memory test (memtest/<front end>) and the forgetting time
    (forget/<front end>).

    One part of WorkPlan (plan/work_plan.py). Each job writes one JSON file into liquids/ and closes itself in the
    fit pool (it has no fits), which writes its marker.

    Contract:
        Requires: the composite's paths and front-end parts; the memory test needs the front end's calibration and
            M1's statistics on the final split, the forgetting time the calibration.
        Guarantees: the results depend only on the data, the settings and the seeds (every random draw is seeded).
        Raises: FileNotFoundError when a file it needs is missing; RuntimeError from the forgetting time when no record
            is long enough."""

    def runCalibration(self, frontEnd):
        """Maass's input size and gain for the front end (3.4), from its DS1 beats; saved and logged."""
        startTime, frontEndTag = time.time(), config.frontEndTag(frontEnd)
        normalisedDS1, _, percentiles = self.normalised(frontEnd[0], frontEnd[1], "final")
        calibration = calibrate.calibrate(
            self.calibrationBeats(frontEnd),
            len(normalisedDS1),
            config.INPUT_CHANNELS_OF_ENCODING[frontEnd[2]],
            self.settings,
            self.context.device
        )
        calibration.update(
            front_end = frontEndTag,
            percentiles = list(percentiles) if percentiles else None,
            seconds = time.time() - startTime
        )
        environment.saveJSON(calibration, self.calibrationPath(frontEnd))
        environment.log(
            f"Maass's calibration ({frontEndTag}): input size {calibration['input_scale']:.4g} (input neurons "
            f"{calibration['input_neuron_rate_hz']:.2f} Hz, Maass's "
            f"{calibration['input_neuron_rate_maass_hz']:.2f} Hz), g {calibration['best_g']:.4g} best, "
            f"{list(calibration['g'].values())[0]:.4g} chosen ({time.time() - startTime:.0f} s)"
        )
        self.context.fitPool.close(f"cal/{frontEndTag}")

    def runMemoryTest(self, frontEnd):
        """The memory test at Maass's scaling and at M1's settings at one of M1's picked front ends."""
        frontEndTag = config.frontEndTag(frontEnd)
        calibration = self.requiredJSON(self.calibrationPath(frontEnd))
        m1Rates = {
            str(seed): self.requiredJSON(self.statsPath("M1", frontEnd, seed))["rate_hz"]
            for seed in self.settings.seeds
        }
        result = memory_test.memoryTest(calibration, m1Rates, self.settings, self.context.device)
        environment.saveJSON(
            {**result, "front_end": frontEndTag},
            self.path("liquids", f"memory_test__{frontEndTag}.json")
        )
        self.context.fitPool.close(f"memtest/{frontEndTag}")

    def runForgettingTime(self, frontEnd):
        """M1's forgetting time (4.8.1) at one of M1's picked front ends."""
        frontEndTag = config.frontEndTag(frontEnd)
        calibration = self.requiredJSON(self.calibrationPath(frontEnd))
        _, _, percentiles = self.normalised(frontEnd[0], "robust", "final")
        signals = [
            normalisation.normalise(
                self.context.authorsCode,
                self.heartbeatData.filteredSignals[frontEnd[0]][record],
                "robust",
                percentiles
            )
            for record in self.heartbeatData.recordsOfSet["DS1"]
        ]
        liquids = [construction.maassLiquid(seed) for seed in self.settings.seeds]
        settings = self.settings
        if settings.smoke:                                  # SMOKE's short records: one start, a quarter each side
            seconds = int(self.heartbeatData.smokeSeconds)
            settings = dataclasses.replace(
                settings,
                forgettingTime = {
                    "startSeconds": (seconds // 2,),
                    "warmSeconds": max(1, seconds // 4),
                    "testSeconds": max(1, seconds // 4)
                }
            )
        result = forgetting_time.forgettingTime(
            liquids,
            [float(calibration["g"][str(seed)]) for seed in self.settings.seeds],
            float(calibration["input_scale"]),
            signals,
            settings,
            self.context.device
        )
        environment.saveJSON(
            {**result, "front_end": frontEndTag, "records": self.heartbeatData.recordsOfSet["DS1"]},
            self.path("liquids", f"forgetting_time__{frontEndTag}.json")
        )
        self.context.fitPool.close(f"forget/{frontEndTag}")

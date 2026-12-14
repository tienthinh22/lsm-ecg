"""The front ends as the work plan uses them (3.3, 3.6): the beats normalised for a split, A1's encoder counts, the
input activity A_in, and the encoded beats of Maass's calibration."""
import numpy
import torch

from lsm_ecg import utilities
from lsm_ecg.config import config
from lsm_ecg.encode import encode, normalisation


class FrontEnds:
    """The beats of a split through a front end (filter, normalisation, encoding).

    One part of WorkPlan (plan/work_plan.py). The robust normalisation of a split takes its percentiles from the
    split's training beats only (3.6), so the same beats are normalised differently on each split; normalised() keeps
    the last two splits' results, which is all one unit needs (a unit works on one split, a check on two).

    Contract:
        Requires: the composite sets self.context (authorsCode, device), self.settings, self.heartbeatData and
            self.frontEndCache (a dict, empty at first).
        Guarantees: the same arguments give the same arrays, bit for bit (rate coding draws with a seed made from the
            front end, the split, the set and the rows).
        Thread safety: one thread at a time (the cache is not locked)."""

    def normalised(self, filterName, normalisationName, split):
        """DS1 beats (and DS2's, for the final split) normalised as the split's front end: robust with the
        percentiles of the split's training beats (3.6). The last two are kept."""
        cacheKey = (filterName, normalisationName, split)
        if cacheKey not in self.frontEndCache:
            while len(self.frontEndCache) >= 2:
                self.frontEndCache.pop(next(iter(self.frontEndCache)))
            authorsCode, beatsOfSet = self.context.authorsCode, self.heartbeatData.beatsOfSet
            segmentsDS1 = beatsOfSet["DS1"]["segments"][filterName]
            percentiles = (
                normalisation.robustPercentiles(authorsCode, segmentsDS1[self.heartbeatData.splitTrainingRows(split)])
                if normalisationName == "robust" else None
            )
            normalisedDS2 = (
                normalisation.normalise(
                    authorsCode,
                    beatsOfSet["DS2"]["segments"][filterName],
                    normalisationName,
                    percentiles
                ) if split == "final" else None
            )
            self.frontEndCache[cacheKey] = (
                normalisation.normalise(authorsCode, segmentsDS1, normalisationName, percentiles),
                normalisedDS2,
                percentiles
            )
        return self.frontEndCache[cacheKey]

    def encoderCounts(self, normalisedBeats, frontEnd, split, setName):
        """A1's features: the encoded input counted in the same 32 windows of 20 steps, (n, 32 x channels) uint8."""
        counts = numpy.zeros(
            (len(normalisedBeats), config.WINDOW_COUNT * config.INPUT_CHANNELS_OF_ENCODING[frontEnd[2]]),
            numpy.uint8
        )
        for start, spikes in encode.batches(
            self.context.authorsCode,
            normalisedBeats,
            frontEnd[2],
            self.context.device,
            self.settings.simulationBatchCount,
            (config.frontEndTag(frontEnd), split, setName)
        ):
            counts[start:start + len(spikes)] = encode.windowCounts(spikes).reshape(len(spikes), -1).cpu().numpy()
        return counts

    def inputActivity(self, normalisedDS1, frontEnd, split):
        """A_in of the split (3.4, Eqs. 12-13 of [1]): input spikes per step over the split's training beats."""
        return encode.inputActivity(
            self.context.authorsCode,
            normalisedDS1,
            self.heartbeatData.splitTrainingRows(split),
            frontEnd[2],
            self.context.device,
            self.settings.simulationBatchCount,
            (config.frontEndTag(frontEnd), split, "DS1")
        )

    def calibrationBeats(self, frontEnd):
        """The front end's DS1 beats (robust: all DS1's percentiles), encoded on the CPU; labels unused. Rate coding
        draws its spikes with a seed from the front end and the rows, so the same rows always get the same spikes."""
        normalisedDS1, _, _ = self.normalised(frontEnd[0], frontEnd[1], "final")

        def spikesOf(rows):
            """The rows' input spikes, on the CPU."""
            rows = numpy.asarray(rows)
            if frontEnd[2] == "rate":
                torch.manual_seed(utilities.seedOf(config.frontEndTag(frontEnd), "calibration", rows.tolist()))
            return encode.encode(
                self.context.authorsCode,
                normalisedDS1[rows],
                frontEnd[2],
                torch.device("cpu")
            ).numpy()
        return spikesOf

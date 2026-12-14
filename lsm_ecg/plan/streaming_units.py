"""The streaming units (3.5): P1, P2, M1, M2, whose liquids run through whole records with no reset, each beat's 32
windows cut out of the running simulation."""
import os
import time

import numpy

from lsm_ecg.config import config
from lsm_ecg.encode import normalisation
from lsm_ecg.encode.stream_encoder import StreamEncoder
from lsm_ecg.environment import environment
from lsm_ecg.liquids import construction
from lsm_ecg.simulate import simulate


class StreamingUnits:
    """Units that stream: each record is one continuous input, normalised with the split's robust percentiles and
    encoded with 200 thresholds; the liquid starts from rest at the record's first sample and runs to its end, and
    each beat's windows (from R - 288) are cut out of the run (3.5). Chunking (3.9) runs a record as pieces side by
    side, each from rest a warm-up early.

    One part of WorkPlan (plan/work_plan.py). P1 is the liquid of [1], M1 Maass's liquid at its front end's
    calibration; P2 and M2 are their controls without loops.

    Contract:
        Requires: the composite's paths, front ends, fits and liquid-unit parts; M1 and M2 need the front end's
            calibration, P2 and M2 their parent's saved liquid.
        Guarantees: a state file appears only complete (it is written as a temporary file, every beat checked
            written, then renamed): its presence marks the simulation finished.
        Raises: RuntimeError when a beat's windows were not written; whatever the simulation raises."""

    def streamLiquids(self, row, frontEnd, split, seeds):
        """(liquids, g, input size, information per liquid) of a streaming row on a split."""
        if row in ("M1", "M2"):                             # (Q1 and Q2 are per beat: perBeatLiquids)
            gains, inputSizes, information = self.maassSettings(frontEnd, seeds)
            liquids = [
                construction.maassLiquid(seed) if row == "M1" else self.controlOf(row, frontEnd, split, seed)
                for seed in seeds
            ]
            return liquids, gains, inputSizes, information
        if row == "P1":
            normalisedDS1, _, _ = self.normalised(frontEnd[0], "robust", split)
            inputActivity = self.inputActivity(normalisedDS1, frontEnd, split)
            liquids = [
                construction.paperLiquid(
                    self.context.authorsCode,
                    config.MULTITHRESHOLD_LEVELS,
                    inputActivity,
                    seed
                ) for seed in seeds
            ]
        else:
            liquids = [self.controlOf(row, frontEnd, split, seed) for seed in seeds]
        return liquids, [1.0] * len(seeds), [1.0] * len(seeds), self.paperInformation(liquids)

    def streams(self, filterName, split, setNames, pieces = 1, warmupSeconds = 0.0, seconds = None):
        """The normalised records of the sets (robust, the split's percentiles) and their streams: per stream its
        record (index into the signals), set, offset, length, beat rows (data order) and their window starts
        (R - 288)."""
        _, _, percentiles = self.normalised(filterName, "robust", split)
        signals, streams = [], []
        for setName in setNames:
            beats = self.heartbeatData.beatsOfSet[setName]
            for record in self.heartbeatData.recordsOfSet[setName]:
                # The record (cut to `seconds` for the benchmark) and its beats in time order
                signal = (
                    self.heartbeatData.filteredSignals[filterName][record] if seconds is None
                    else self.heartbeatData.filteredSignals[filterName][record][:int(seconds * config.SAMPLING_RATE)]
                )
                rows = numpy.flatnonzero(beats["record"] == record)
                windowStarts = beats["rPeak"][rows].astype(numpy.int64) - config.HALF_SEGMENT
                keep = (
                    numpy.ones(len(windowStarts), bool) if seconds is None
                    else windowStarts + config.SEGMENT_LENGTH <= len(signal)
                )                    # (benchmark: cut)
                rows, windowStarts = rows[keep], windowStarts[keep]
                order = numpy.argsort(windowStarts, kind = "stable")
                rows, windowStarts = rows[order], windowStarts[order]

                # The normalised record, and its stream (or its pieces, chunked)
                recordIndex = len(signals)
                signals.append(normalisation.normalise(self.context.authorsCode, signal, "robust", percentiles))
                for stream in simulate.planStreams(
                    len(signal),
                    windowStarts,
                    pieces,
                    int(round(warmupSeconds * config.SAMPLING_RATE))
                ):
                    stream.update(
                        recordIndex = recordIndex,
                        setName = setName,
                        record = record,
                        rows = rows[stream["beatIndices"]]
                    )
                    streams.append(stream)
        return signals, streams

    def runLiquidsStreaming(
        self,
        liquids,
        gains,
        inputSizes,
        filterName,
        split,
        setNames,
        sink,
        pieces = 1,
        warmupSeconds = 0.0,
        stackSeeds = True,
        seconds = None
    ):
        """Stream the records of the sets through the liquids (stacked or one at a time); sink(liquid index, set,
        rows, window counts (K, 32 N)). Returns spikes per liquid and neuron over the DS1 streams' own steps, those
        steps, the seconds taken and the number of streams."""
        signals, streams = self.streams(filterName, split, setNames, pieces, warmupSeconds, seconds)
        streamEncoder = StreamEncoder(
            signals,
            [stream["recordIndex"] for stream in streams],
            [stream["offset"] for stream in streams],
            self.context.device
        )
        groups = [list(range(len(liquids)))] if stackSeeds else [[i] for i in range(len(liquids))]
        spikes = numpy.zeros((len(liquids), liquids[0].neuronCount))
        isDS1Stream = numpy.array([stream["setName"] == "DS1" for stream in streams])
        startTime = time.time()
        for group in groups:
            simulator = simulate.makeSimulator(
                [liquids[i] for i in group],
                self.context.device,
                gains = [gains[i] for i in group],
                inputSizes = [inputSizes[i] for i in group],
                subSteps = self.settings.subSteps
            )

            # Hand each stream's cut windows to the sink, split by liquid of the group
            def streamSink(streamIndex, beatIndices, windowCounts, group = group):
                """Give the sink each liquid's windows of the stream's cut beats, as (set, rows)."""
                stream = streams[streamIndex]
                for iStacked, iLiquid in enumerate(group):
                    sink(
                        iLiquid,
                        stream["setName"],
                        stream["rows"][beatIndices],
                        windowCounts[iStacked].reshape(len(beatIndices), -1)
                    )

            # Steps per block: at most about 2^28 spike values held at once
            blockLength = max(
                config.WINDOW_SPAN,
                min(
                    self.settings.streamBlockSteps,
                    (2 ** 28) // max(1, len(streams) * len(group) * simulator.neuronCount)
                )
            )
            streamSpikes, _ = simulate.runStreams(simulator, streamEncoder, streams, blockLength, streamSink)
            spikes[group] = streamSpikes[:, isDS1Stream].sum(1)
            del simulator
        steps = int(
            numpy.sum([stream["ownTo"] - stream["ownFrom"] for stream, isDS1 in zip(streams, isDS1Stream) if isDS1])
        )
        return spikes, steps, time.time() - startTime, len(streams)

    def runStream(self, row, frontEnd, split):
        """A streaming unit (P1, P2, M1, M2): stream the seeds whose states are missing, write their states,
        statistics and liquids, then queue every needed seed's fits (and, on the final split, its activity)."""
        job = f"{row}/{config.frontEndTag(frontEnd)}/{split}"
        configurations = config.configurationsAt(self.configurationsOf(row, split), frontEnd)
        isFinal = split == "final"
        keepLiquid = self.keepsLiquid(row, split)
        neededSeeds = self.seedsToRun(row, frontEnd, split, configurations, keepLiquid)
        simulatedSeeds = [seed for seed in neededSeeds if self.mustSimulate(row, frontEnd, split, seed, keepLiquid)]
        if simulatedSeeds:
            liquids, gains, inputSizes, informationOfLiquid = self.streamLiquids(row, frontEnd, split, simulatedSeeds)
            setNames = ("DS1", "DS2") if isFinal else ("DS1",)
            stackSeeds, (pieces, warmupSeconds) = self.context.streamingSwitches(row, frontEnd[0])

            # One memory-mapped temporary state file per (liquid, set), filled beat by beat by the sink
            pathOfOutput = {
                (i, setName): (
                    self.statePath(row, frontEnd, seed, setName) if isFinal
                    else self.crossValidationStatePath(row, frontEnd, seed, split)
                )
                for i,
                seed in enumerate(simulatedSeeds) for setName in setNames
            }
            arrayOfOutput = {
                outputKey: numpy.lib.format.open_memmap(
                    path + ".tmp.npy",
                    mode = "w+",
                    dtype = numpy.uint8,
                    shape = (
                        len(self.heartbeatData.beatsOfSet[outputKey[1]]["label"]),
                        config.WINDOW_COUNT * liquids[0].neuronCount
                    )
                )
                for outputKey,
                path in pathOfOutput.items()
            }
            filledOfOutput = {outputKey: numpy.zeros(len(array), bool) for outputKey, array in arrayOfOutput.items()}

            def sink(liquidIndex, setName, rows, windowCounts):
                """Write the beats' windows into the liquid's array for the set, and note them as filled."""
                arrayOfOutput[(liquidIndex, setName)][rows] = windowCounts
                filledOfOutput[(liquidIndex, setName)][rows] = True

            # Stream the records
            environment.log(
                f"    {row} {config.frontEndTag(frontEnd)} {split}: seeds {simulatedSeeds}, stacked "
                f"{stackSeeds and len(simulatedSeeds) > 1}, pieces {pieces}"
            )
            spikes, steps, seconds, streamCount = self.runLiquidsStreaming(
                liquids,
                gains,
                inputSizes,
                frontEnd[0],
                split,
                setNames,
                sink,
                pieces,
                warmupSeconds,
                stackSeeds
            )

            # Timings and firing statistics, the liquids and statistics saved
            self.context.timings.setdefault(f"{row}_stream", []).append(
                {
                    "front_end": config.frontEndTag(frontEnd),
                    "split": split,
                    "seeds": simulatedSeeds,
                    "stacked": stackSeeds,
                    "pieces": pieces,
                    "seconds": seconds
                }
            )
            statistics = self.firingStats(
                liquids,
                spikes,
                steps / config.SAMPLING_RATE,
                [
                    {
                        "split": split,
                        "seed": seed,
                        "front_end": config.frontEndTag(frontEnd),
                        **informationOfLiquid[i],
                        "pieces": pieces,
                        "warmup_s": warmupSeconds,
                        "stacked_with": len(simulatedSeeds) if stackSeeds else 1
                    }
                    for i,
                    seed in enumerate(simulatedSeeds)
                ]
            )
            for i, seed in enumerate(simulatedSeeds):
                environment.log(
                    f"    {row} {config.frontEndTag(frontEnd)} {split} seed {seed}: "
                    f"{statistics[i]['rate_hz']:.2f} Hz on DS1, silent {statistics[i]['silent_share']:.2f}, "
                    f"{seconds:.0f} s"
                )
                if keepLiquid:
                    self.saveLiquid(liquids[i], self.liquidPath(row, frontEnd, split, seed))
                if isFinal:
                    environment.saveJSON(statistics[i], self.statsPath(row, frontEnd, seed))

            # The state files: every beat written, flushed, then renamed into place
            for outputKey, array in arrayOfOutput.items():
                if not filledOfOutput[outputKey].all():
                    raise RuntimeError(
                        f"{pathOfOutput[outputKey]}: {int((~filledOfOutput[outputKey]).sum())} beats "
                        "were not written"
                    )
                array.flush()
            arrayOfOutput.clear()
            for path in pathOfOutput.values():                # the states last: their presence marks a pass finished
                os.replace(path + ".tmp.npy", path)
        for seed in neededSeeds:
            if isFinal:
                self.ensureActivity(row, frontEnd, seed)
            self.fitFromStates(job, row, frontEnd, split, seed, configurations)
        self.context.fitPool.close(job, self.unitCheck(row, frontEnd, split, configurations))

    def ensureActivity(self, row, frontEnd, seed):
        """Each beat's total spike count over its 32 windows (3.8), DS1 and DS2, from the states."""
        path = self.activityPath(row, frontEnd, seed)
        if os.path.exists(path):
            return
        activityOfSet = {}
        for setName in ("DS1", "DS2"):
            states = numpy.load(self.statePath(row, frontEnd, seed, setName), mmap_mode = "r")
            activityOfSet[setName] = numpy.concatenate(
                [numpy.asarray(states[i:i + 4096]).sum(1, dtype = numpy.int64) for i in range(0, len(states), 4096)]
            ).astype(numpy.int32)
        environment.saveNPZ(path, **activityOfSet)

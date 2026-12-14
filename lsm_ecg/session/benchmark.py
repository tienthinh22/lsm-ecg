"""The benchmark (BENCHMARK): stacking and chunking checked against plain runs (Table 3.9) and timed on
this GPU, the choice used by STACK_SEEDS / CHUNK_RECORDS = "AUTO", and the projected time of FULL on 1, 2, ... GPUs."""
import glob
import time

import numpy
import torch

from lsm_ecg.checks import checks
from lsm_ecg.config import config
from lsm_ecg.encode import encode
from lsm_ecg.environment import environment
from lsm_ecg.jobs import scheduling
from lsm_ecg.liquids import construction
from lsm_ecg.simulate import simulate


def streamed(context, liquids, gains, inputSizes, seconds, stackSeeds, pieces = 1, warmupSeconds = 0.0):
    """Every record's first `seconds` (DS1 and DS2) through the liquids: windows per (liquid, set, row) and the
    seconds taken."""
    windowsOfBeat = {}

    def sink(liquidIndex, setName, rows, windowCounts):
        """Keep every beat's window counts, by (liquid, set, row)."""
        for row, windows in zip(rows, windowCounts):
            windowsOfBeat[(liquidIndex, setName, int(row))] = windows
    _, _, runSeconds, _ = context.workPlan.runLiquidsStreaming(
        liquids,
        gains,
        inputSizes,
        "morph",
        "final",
        ("DS1", "DS2"),
        sink,
        pieces,
        warmupSeconds,
        stackSeeds,
        seconds = seconds
    )
    return windowsOfBeat, runSeconds


def countDifferences(first, second):
    """(beats whose window counts differ or are missing in one run, beats in either run)."""
    keySet = set(first) | set(second)
    return sum(
        1 for key in keySet if key not in first or key not in second or not numpy.array_equal(first[key], second[key])
    ), len(keySet)


def run(context):
    """Check and time stacking and chunking on both streamed liquids, time the per-beat runs, choose, and project
    FULL's time; saved as benchmark/benchmark_<share>.json and .md. Returns the results."""
    settings, workPlan = context.settings, context.workPlan
    seconds = settings.benchmarkSeconds
    results = {
        "device": context.information.get("gpu", str(context.device)),
        "seconds_of_each_record": seconds,
        "checks": {},
        "timings": {},
        "choice": {"stack": {}, "chunks": {}}
    }
    seeds = list(settings.seeds)
    # The liquid of [1] streamed (P1): stacked against one at a time; chunked against unbroken (reported)
    paperLiquids = [checks.paperFinal(context, seed) for seed in seeds]
    ones = [1.0] * len(seeds)
    plain, plainSeconds = streamed(context, paperLiquids, ones, ones, seconds, False)
    stacked, stackedSeconds = streamed(context, paperLiquids, ones, ones, seconds, True)
    chunked, chunkedSeconds = streamed(
        context,
        paperLiquids,
        ones,
        ones,
        seconds,
        True,
        settings.chunkPieceCount,
        min(settings.chunkWarmupSeconds, seconds / settings.chunkPieceCount)
    )
    stackedDiffer, beatCount = countDifferences(plain, stacked)
    chunkedDiffer, _ = countDifferences(plain, chunked)
    results["checks"]["paper"] = {"beats": beatCount, "stacked_differ": stackedDiffer, "chunked_differ": chunkedDiffer}
    results["timings"]["paper_stream"] = {
        "plain_s": plainSeconds,
        "stacked_s": stackedSeconds,
        "chunked_s": chunkedSeconds
    }
    results["choice"]["stack"]["paper"] = stackedDiffer == 0 and stackedSeconds <= plainSeconds
    results["choice"]["chunks"]["paper"] = False                     # never: its records always run unbroken (3.9)

    # Maass's liquid streamed (M1): stacked against one at a time; chunked against stacked
    maassSettings = [checks.maassAtM1(context, seed) for seed in seeds]
    maassLiquids = [liquidSettings[0] for liquidSettings in maassSettings]
    gains = [liquidSettings[1] for liquidSettings in maassSettings]
    inputSizes = [liquidSettings[2] for liquidSettings in maassSettings]
    plain, plainSeconds = streamed(context, maassLiquids, gains, inputSizes, seconds, False)
    stacked, stackedSeconds = streamed(context, maassLiquids, gains, inputSizes, seconds, True)
    warmupSeconds = settings.chunkWarmupSeconds
    chunked, chunkedSeconds = streamed(
        context,
        maassLiquids,
        gains,
        inputSizes,
        seconds,
        True,
        settings.chunkPieceCount,
        warmupSeconds
    )
    stackedDiffer, beatCount = countDifferences(plain, stacked)
    chunkedDiffer, _ = countDifferences(stacked, chunked)
    results["checks"]["maass"] = {
        "beats": beatCount,
        "stacked_differ": stackedDiffer,
        "chunked_differ": chunkedDiffer,
        "warmup_s": warmupSeconds
    }
    results["timings"]["maass_stream"] = {
        "plain_s": plainSeconds,
        "stacked_s": stackedSeconds,
        "chunked_s": chunkedSeconds
    }
    results["choice"]["stack"]["maass"] = stackedDiffer == 0 and stackedSeconds <= plainSeconds
    results["choice"]["chunks"]["maass"] = chunkedDiffer == 0

    # Per beat (B1): one batch of each encoding, the seeds stacked
    normalisedDS1, _, _ = workPlan.normalised("morph", "robust", "final")
    batchSize = min(settings.simulationBatchCount, len(normalisedDS1))
    for encoding in ("multi", "rate", "latency"):
        liquids = [
            construction.paperLiquid(context.authorsCode, config.INPUT_CHANNELS_OF_ENCODING[encoding], 1.0, seed)
            for seed in seeds
        ]
        simulator = simulate.makeSimulator(liquids, context.device)
        inputSpikes = encode.encode(context.authorsCode, normalisedDS1[:batchSize], encoding, context.device)
        simulate.runBeats(simulator, inputSpikes[:8], steps = 20)
        synchronise(context)
        startTime = time.time()
        simulate.runBeats(simulator, inputSpikes)
        synchronise(context)
        results["timings"][f"per_beat_{encoding}"] = {
            "beats": batchSize,
            "liquids": len(liquids),
            "seconds": time.time() - startTime
        }

    # Per beat, Maass's liquid at M1's settings (Q1; Q2 is taken as costing the same): one batch, the seeds stacked
    inputSpikes = encode.encode(context.authorsCode, normalisedDS1[:batchSize], "multi", context.device)
    simulator = simulate.makeSimulator(
        maassLiquids,
        context.device,
        gains = gains,
        inputSizes = inputSizes,
        subSteps = settings.subSteps
    )
    simulate.runBeats(simulator, inputSpikes[:8], steps = 20)
    synchronise(context)
    startTime = time.time()
    simulate.runBeats(simulator, inputSpikes)
    synchronise(context)
    results["timings"]["per_beat_maass"] = {
        "beats": batchSize,
        "liquids": len(maassLiquids),
        "seconds": time.time() - startTime
    }

    # The projection, saved with the rest
    results["projection"] = projection(context, results)
    environment.saveJSON(results, settings.path("benchmark", f"benchmark_{settings.shareTag}.json"))
    environment.writeText(settings.path("benchmark", f"benchmark_{settings.shareTag}.md"), report(results))
    environment.log(
        f"benchmark: stacking {results['choice']['stack']}, chunking {results['choice']['chunks']}; "
        f"checks {results['checks']}; projected FULL: "
        + ", ".join(f"{gpuCount} GPU(s) {hours:.1f} h" for gpuCount, hours in results["projection"]["hours"].items())
    )
    return results


def synchronise(context):
    """Wait for the GPU to finish its queued work (for timing)."""
    if context.device.type == "cuda":
        torch.cuda.synchronize()


def projection(context, benchmarkResults):
    """Rough GPU hours of FULL from the timings, spread over 1..8 GPUs (largest unit first, each to the least loaded
    GPU), with the calibrations not made yet in this folder at the time of those made here. Per beat: seconds per beat
    and liquid. Streaming: the records run side by side, so a unit costs about its
    sequential steps (a record's length, or a piece's with its warm-up) times the seconds per step measured here."""
    # Seconds per beat and liquid (per beat), and per record (streamed: chunked, when chosen, or the faster run)
    settings, heartbeatData = context.settings, context.heartbeatData
    beatsDS1, beatsDS2 = (len(heartbeatData.beatsOfSet[setName]["label"]) for setName in ("DS1", "DS2"))
    recordSeconds = (
        float(numpy.mean([len(signal) for signal in heartbeatData.filteredSignals["morph"].values()]))
        / config.SAMPLING_RATE
    )
    measuredSeconds, timings = benchmarkResults["seconds_of_each_record"], benchmarkResults["timings"]
    sequentialSeconds = lambda length, pieces, warmup: length / pieces + (warmup if pieces > 1 else 0.0)
    perBeat = float(
        numpy.mean(
            [
                timing["seconds"] / (timing["beats"] * timing["liquids"]) for key,
                timing in timings.items() if key.startswith("per_beat") and key != "per_beat_maass"
            ]
        )
    )
    maassTiming = timings["per_beat_maass"]
    perBeatMaass = maassTiming["seconds"] / (maassTiming["beats"] * maassTiming["liquids"])
    unitSecondsOfKind = {
        "paper": min(timings["paper_stream"]["plain_s"], timings["paper_stream"]["stacked_s"])
        / measuredSeconds * recordSeconds
    }
    if benchmarkResults["choice"]["chunks"]["maass"]:
        warmup = benchmarkResults["checks"]["maass"]["warmup_s"]
        unitSecondsOfKind["maass"] = (
            timings["maass_stream"]["chunked_s"]
            / sequentialSeconds(measuredSeconds, settings.chunkPieceCount, warmup)
            * sequentialSeconds(recordSeconds, settings.chunkPieceCount, settings.chunkWarmupSeconds)
        )
    else:
        unitSecondsOfKind["maass"] = (
            min(timings["maass_stream"]["plain_s"], timings["maass_stream"]["stacked_s"])
            / measuredSeconds * recordSeconds
        )

    # Every unit of FULL with its cost
    seedCount = len(settings.seeds)
    perBeatFrontEndCount = len(config.frontEndsOf(config.CONFIGURATIONS))
    streamFrontEndCount = len(config.frontEndsOf(config.STREAM_CONFIGURATIONS))
    units = []
    for row, kind, gridFrontEndCount in (
        ("B1", "beat", perBeatFrontEndCount),
        ("B2", "beat", 0),
        ("P1", "paper", streamFrontEndCount),
        ("P2", "paper", 0),
        ("M1", "maass", streamFrontEndCount),
        ("M2", "maass", 0),
        ("Q1", "beat_m", perBeatFrontEndCount),
        ("Q2", "beat_m", 0)
    ):
        for split in range(13):        # 12 CV splits, then the final one (DS1 -> DS2)
            isFinal = split == 12
            beatCount = beatsDS1 + (beatsDS2 if isFinal else 0)
            cost = (
                {"beat": perBeat * seedCount * beatCount, "beat_m": perBeatMaass * seedCount * beatCount}.get(kind)
                or unitSecondsOfKind[kind] * (1.5 if isFinal else 1.0)
            )
            # stage 1: the grid's front ends on the CV splits, the final split at the picks (taken as one front end);
            # stage 2 (gridFrontEndCount 0): every split at the picks
            frontEndCount = 1 if (isFinal or not gridFrontEndCount) else gridFrontEndCount
            units += [(cost, (row, frontEnd, split)) for frontEnd in range(frontEndCount)]
    calibrationSeconds = [
        calibration["seconds"] for calibration in (
            environment.loadJSON(path) for path in glob.glob(settings.path("liquids", "maass_calibration__*.json"))
        ) if calibration and "seconds" in calibration
    ]
    if calibrationSeconds:       # the calibrations FULL still has to make, at the mean time of those made here
        calibrationCount = len(config.frontEndsOf(set(config.CONFIGURATIONS) | set(config.STREAM_CONFIGURATIONS)))
        units += [
            (float(numpy.mean(calibrationSeconds)), ("cal", i))
            for i in range(calibrationCount - len(calibrationSeconds))
        ]

    # The units spread over 1..8 GPUs as the shares are: the most loaded GPU sets the time
    hoursOfGpuCount = {}
    for gpuCount in range(1, 9):
        shareOfUnit, loadOfShare = scheduling.longestFirstShares(units, gpuCount), {}
        for cost, key in units:
            loadOfShare[shareOfUnit[key]] = loadOfShare.get(shareOfUnit[key], 0.0) + cost
        hoursOfGpuCount[gpuCount] = max(loadOfShare.values()) / 3600
    return {
        "gpu_hours_total": sum(cost for cost, _ in units) / 3600,
        "hours": hoursOfGpuCount,
        "note": "simulation and the calibrations still to make, rough; the readouts are fitted on the CPU alongside"
    }


def report(benchmarkResults):
    """The benchmark as a short Markdown page: checks, timings, choice and projection."""
    lines = [
        "# Benchmark",
        "",
        f"Device: {benchmarkResults['device']}; {benchmarkResults['seconds_of_each_record']:.0f} s of every record.",
        "",
        "| liquid | beats | stacked differ | chunked differ | plain s | stacked s | chunked s |",
        "|---|---|---|---|---|---|---|"
    ]
    for kind in ("paper", "maass"):
        checkResult, timing = benchmarkResults["checks"][kind], benchmarkResults["timings"][f"{kind}_stream"]
        lines.append(
            f"| {kind} | {checkResult['beats']} | {checkResult['stacked_differ']} | "
            f"{checkResult['chunked_differ']} | {timing['plain_s']:.1f} | {timing['stacked_s']:.1f} | "
            f"{timing['chunked_s']:.1f} |"
        )
    lines += [
        "",
        f"Choice (STACK_SEEDS / CHUNK_RECORDS = \"auto\"): stacking {benchmarkResults['choice']['stack']}, "
        f"chunking {benchmarkResults['choice']['chunks']}.",
        "",
        "Projected FULL (simulation): " + ", ".join(
            f"{gpuCount} GPU(s) {hours:.1f} h" for gpuCount,
            hours in benchmarkResults["projection"]["hours"].items()
        )
    ]
    return "\n".join(lines) + "\n"

"""The checks the thesis reports (3.9, Tables 3.10 and 3.11), run on the session's own data and device, and the
self-test."""
import dataclasses
import traceback

import numpy
import torch

from lsm_ecg.checks import brian2_check
from lsm_ecg.checks.check_results import CheckResults
from lsm_ecg.config import config
from lsm_ecg.encode import encode, normalisation
from lsm_ecg.encode.stream_encoder import StreamEncoder
from lsm_ecg.environment import environment
from lsm_ecg.liquids import construction, loops
from lsm_ecg.plan import plan
from lsm_ecg.simulate import simulate
from lsm_ecg.simulate.step_runner import StepRunner

PICKS_EXAMPLE = {
    "configurations": [3, 7, 11],
    "macroF1": [[0.60, 0.62, 0.62], [0.70, 0.65, 0.66], [0.50, 0.55, 0.545]],
    "svebF1": [[0.20, 0.25, 0.10], [0.30, 0.15, 0.20], [0.10, 0.20, 0.15]],
    "expectedPicks": (11, 3)
}


def paperFinal(context, seed, filterName = "morph"):
    """The liquid of [1] at configuration 11 (or 23) on the final split: A_in on all DS1 beats."""
    workPlan = context.workPlan
    normalisedDS1, _, _ = workPlan.normalised(filterName, "robust", "final")
    return construction.paperLiquid(
        context.authorsCode,
        config.MULTITHRESHOLD_LEVELS,
        workPlan.inputActivity(normalisedDS1, (filterName, "robust", "multi"), "final"),
        seed
    )


def maassAtM1(context, seed, filterName = "morph"):
    """Maass's liquid at M1's settings, the streaming front end of the filter (its calibration on this machine; else
    Maass's own scale)."""
    calibration = environment.loadJSON(context.workPlan.calibrationPath((filterName, "robust", "multi")))
    liquid = construction.maassLiquid(seed)
    if calibration:
        return liquid, float(calibration["g"][str(seed)]), float(calibration["input_scale"]), True
    return liquid, liquid.metadata["maassGain"], config.MAASS_INPUT_PER_SPIKE, False


def classBeats(context, perClass, filterName = "morph"):
    """perClass DS2 beats of each class, encoded at the streaming front end (final split)."""
    beats = context.heartbeatData.beatsOfSet["DS2"]
    pickedRows = numpy.concatenate([numpy.flatnonzero(beats["label"] == label)[:perClass] for label in range(3)])
    _, normalisedDS2, _ = context.workPlan.normalised(filterName, "robust", "final")
    return pickedRows, encode.encode(
        context.authorsCode,
        normalisedDS2[pickedRows],
        "multi",
        torch.device("cpu")
    ).numpy()


def fastPath(context, checkResults = None):
    """On a GPU, the CUDA-graph replay of a step against the plain loop, both liquids at run settings, bit for bit; a
    difference stops the session."""
    checkResults = checkResults or CheckResults(context)
    if context.device.type != "cuda":
        return checkResults.record("fast_path", True, note = "no GPU: plain loop")
    generator = numpy.random.default_rng(0)
    inputSpikes = torch.from_numpy((generator.random((64, 300, 200)) < 0.01).astype(numpy.uint8)).to(context.device)
    seed = context.settings.seeds[0]
    maassLiquid, gain, inputSize, _ = maassAtM1(context, seed)
    identicalOfLiquid = {}
    for name, simulator in (
        ("paper", simulate.makeSimulator([paperFinal(context, seed)], context.device)),
        (
            "maass",
            simulate.makeSimulator(
                [maassLiquid],
                context.device,
                gains = gain,
                inputSizes = inputSize,
                subSteps = context.settings.subSteps
            )
        )
    ):
        plain = simulate.runBeats(
            simulator,
            inputSpikes,
            steps = 320,
            runner = StepRunner(simulator, 64, 200, graphs = False)
        )[0]
        replayed = simulate.runBeats(
            simulator,
            inputSpikes,
            steps = 320,
            runner = StepRunner(simulator, 64, 200, graphs = True)
        )[0]
        identicalOfLiquid[name] = bool(torch.equal(plain, replayed))
    passed = all(identicalOfLiquid.values())
    checkResults.record("fast_path", passed, **identicalOfLiquid)
    if not passed:
        raise RuntimeError(f"CUDA-graph replay differs from the plain loop on this GPU: {identicalOfLiquid}")
    return passed


def dataChecks(context, checkResults):
    """Table 3.11: the CV folds and DS1 order are the authors', and the class counts those of Table 3.2 (not
    applicable on the mock data)."""
    authorsChecks = context.heartbeatData.authorsChecks
    isRealData = authorsChecks.get("folds_match_authors") is not None
    checkResults.record(
        "folds_and_order_match_authors",
        (authorsChecks["folds_match_authors"] and authorsChecks["ds1_order_matches_authors"]) if isRealData else None
    )
    checkResults.record(
        "class_counts_table_3_2",
        (authorsChecks["class_counts"] == authorsChecks["expected_counts"]) if isRealData else None,
        **authorsChecks["class_counts"]
    )


def encodingAlignment(context, checkResults, filterName, beatCount = 3000):
    """Table 3.11: inside each beat's segment the stream's input spikes equal the per-beat ones, bit for bit (the
    segment's first step aside), DS1 and DS2 (final split) and DS1 of the first CV split."""
    workPlan, heartbeatData = context.workPlan, context.heartbeatData
    generator = numpy.random.default_rng(5)
    informationOfCase, passed = {}, True
    for split, setName in (("final", "DS1"), ("final", "DS2"), (context.settings.splitNames[1], "DS1")):
        # The sampled beats, and the whole records normalised as the streams are
        normalisedDS1, normalisedDS2, percentiles = workPlan.normalised(filterName, "robust", split)
        normalisedBeats = normalisedDS1 if setName == "DS1" else normalisedDS2
        beats = heartbeatData.beatsOfSet[setName]
        rows = numpy.sort(generator.choice(len(beats["label"]), min(beatCount, len(beats["label"])), replace = False))
        records = heartbeatData.recordsOfSet[setName]
        signals = [
            normalisation.normalise(
                context.authorsCode,
                heartbeatData.filteredSignals[filterName][record],
                "robust",
                percentiles
            ) for record in records
        ]

        # Each beat's segment cut from its stream against the per-beat encoding, 500 beats at a time
        differingBeats = 0
        for start in range(0, len(rows), 500):
            selected = rows[start:start + 500]
            streamSpikes = StreamEncoder(
                signals,
                [records.index(record) for record in beats["record"][selected]],
                beats["rPeak"][selected] - config.HALF_SEGMENT,
                context.device
            )(0, config.SEGMENT_LENGTH)
            streamSpikes[:, 0] = 0
            differingBeats += int(
                (
                    streamSpikes != encode.encode(
                        context.authorsCode,
                        normalisedBeats[selected],
                        "multi",
                        context.device
                    )
                ).flatten(1).any(1).sum()
            )
        informationOfCase[f"{split}/{setName}"] = f"{differingBeats} of {len(rows)} beats differ"
        passed &= differingBeats == 0
    return checkResults.record(f"encoding_alignment_{filterName}", passed, **informationOfCase)


def windowAlignment(context, checkResults, filterName, beatCount = 300):
    """The stream path on one beat's slice from rest, the input silent outside the segment, gives the per-beat
    windows (B1's path) exactly: windows at R - 288, 650 steps from rest."""
    beats = context.heartbeatData.beatsOfSet["DS2"]
    rows = numpy.sort(
        numpy.random.default_rng(6).choice(len(beats["label"]), min(beatCount, len(beats["label"])), replace = False)
    )
    # The per-beat windows (the reference)
    _, normalisedDS2, percentiles = context.workPlan.normalised(filterName, "robust", "final")
    simulator = simulate.makeSimulator([paperFinal(context, context.settings.seeds[0], filterName)], context.device)
    reference = simulate.runBeats(
        simulator,
        encode.encode(context.authorsCode, normalisedDS2[rows], "multi", context.device)
    )[0][0].cpu().numpy()

    # The same beats on the stream path: each beat's slice of its record, silent outside its segment
    records = context.heartbeatData.recordsOfSet["DS2"]
    signals = [
        normalisation.normalise(
            context.authorsCode,
            context.heartbeatData.filteredSignals[filterName][record],
            "robust",
            percentiles
        ) for record in records
    ]
    streamEncoder = StreamEncoder(
        signals,
        [records.index(record) for record in beats["record"][rows]],
        beats["rPeak"][rows] - config.HALF_SEGMENT,
        context.device
    )

    def silencedEncoder(first, end):
        """The stream's spikes, silent at the segment's first step and after it (as a per-beat run sees them)."""
        inputSpikes = streamEncoder(first, end)
        steps = torch.arange(first, end, device = context.device)
        inputSpikes[:, (steps == 0) | (steps >= config.SEGMENT_LENGTH)] = 0
        return inputSpikes
    windows = numpy.zeros_like(reference)

    def sink(streamIndex, beatIndices, windowCounts):
        """Keep the stream's one beat's window counts."""
        windows[streamIndex] = windowCounts[0, 0]
    streams = [{"length": config.PER_BEAT_STEPS, "starts": numpy.array([0]), "ownFrom": 0, "ownTo": 1} for _ in rows]
    simulate.runStreams(simulator, silencedEncoder, streams, config.PER_BEAT_STEPS, sink)
    differing = int((windows != reference).reshape(len(rows), -1).any(1).sum())
    return checkResults.record(f"window_alignment_{filterName}", differing == 0, beats = len(rows), differ = differing)


def segmentsVersusOneRun(context, checkResults, seconds = 60.0):
    """A record run in segments, the state carried, equals one run: every beat (Maass's liquid at M1's settings)."""
    maassLiquid, gain, inputSize, _ = maassAtM1(context, context.settings.seeds[0])
    signals, streams = context.workPlan.streams("morph", "final", ("DS1",), seconds = seconds)
    streams = streams[:4]
    streamEncoder = StreamEncoder(
        signals,
        [stream["recordIndex"] for stream in streams],
        [stream["offset"] for stream in streams],
        context.device
    )
    windowsOfRun = []
    for blockLength in (max(stream["length"] for stream in streams), 997):
        windowsOfBeat = {}

        def sink(streamIndex, beatIndices, windowCounts):
            """Keep every beat's window counts, by (stream, beat)."""
            for i, beatIndex in enumerate(beatIndices):
                windowsOfBeat[(streamIndex, int(beatIndex))] = windowCounts[0, i]
        simulate.runStreams(
            simulate.makeSimulator(
                [maassLiquid],
                context.device,
                gains = gain,
                inputSizes = inputSize,
                subSteps = context.settings.subSteps
            ),
            streamEncoder,
            streams,
            blockLength,
            sink
        )
        windowsOfRun.append(windowsOfBeat)
    differing = sum(int(not numpy.array_equal(windowsOfRun[0][key], windowsOfRun[1][key])) for key in windowsOfRun[0])
    return checkResults.record(
        "segments_vs_one_run",
        differing == 0 and len(windowsOfRun[0]) > 0,
        beats = len(windowsOfRun[0]),
        differ = differing
    )


def endOfRecord(context, checkResults):
    """Table 3.11: nothing happens after a record ends: the input is silent for the 700 steps checked."""
    record = context.heartbeatData.recordsOfSet["DS2"][0]
    _, _, percentiles = context.workPlan.normalised("morph", "robust", "final")
    signal = normalisation.normalise(
        context.authorsCode,
        context.heartbeatData.filteredSignals["morph"][record],
        "robust",
        percentiles
    )
    inputSpikes = StreamEncoder([signal], [0], [len(signal) - 100], context.device)(0, 800)
    return checkResults.record("end_of_record", bool(inputSpikes[:, 100:].sum() == 0), steps_after_end = 700)


def controlsWithoutLoops(context, checkResults, differingShareLimit = 0.001):
    """Table 3.11: a control is its parent without its loops. Its neurons and input are the parent's; its synapses
    are the parent's kept ones, with their types, weights and dynamics; they have no loop; every removed synapse would
    close a loop if put back; the run's liquids (not SMOKE) use the stored exact minimum; and it runs as the parent
    with the removed synapses at weight 0 (the window counts may differ only where a sum over a different number of
    synapses rounds differently: at most differingShareLimit of them)."""
    seed = context.settings.seeds[0]
    maassLiquid, gain, inputSize, _ = maassAtM1(context, seed)
    informationOfLiquid, passed = {}, True
    inputSpikes = torch.from_numpy(
        (numpy.random.default_rng(9).random((16, 200, 200)) < 0.02) .astype(numpy.uint8)
    ).to(context.device)
    for name, parent, keywordArguments in (
        ("paper", paperFinal(context, seed), {}),
        ("maass", maassLiquid, {"inputSizes": inputSize, "subSteps": context.settings.subSteps})
    ):
        # The control's network against its parent's
        control = construction.withoutLoops(parent)
        keep = loops.keptSynapses(parent.neuronCount, parent.presynapticNeurons, parent.postsynapticNeurons)[0]
        sameNeuronsAndInput = all(
            numpy.array_equal(getattr(control, field), getattr(parent, field))
            for field in ("isExcitatory", "positions", "inputWeights")
        )
        synapseFields = ["presynapticNeurons", "postsynapticNeurons", "synapseTypes", "weights"]
        if parent.utilisations is not None:
            synapseFields += ["utilisations", "depressionMilliseconds", "facilitationMilliseconds"]
        keptAsParent = all(
            numpy.array_equal(getattr(control, field), getattr(parent, field)[keep]) for field in synapseFields
        )
        loopFree = loops.isLoopFree(control.neuronCount, control.presynapticNeurons, control.postsynapticNeurons)
        nothingNeedless = loops.removedSynapsesCloseLoops(
            parent.neuronCount,
            parent.presynapticNeurons,
            parent.postsynapticNeurons,
            keep
        )
        exact = context.settings.smoke or control.metadata["loopRemoval"] == "stored exact minimum"

        # The control run against the parent run with the removed synapses at weight 0
        gains = gain if name == "maass" else 1.0
        silencedParent = dataclasses.replace(parent, weights = numpy.where(keep, parent.weights, 0.0))
        controlWindows, parentWindows = (
            simulate.runBeats(
                simulate.makeSimulator([liquid], context.device, gains = gains, **keywordArguments),
                inputSpikes,
                steps = 250
            )[0]
            for liquid in (control, silencedParent)
        )
        differingShare = float((controlWindows != parentWindows).float().mean())
        informationOfLiquid[name] = (
            f"parent {parent.synapseCount} synapses, control {control.synapseCount} "
            f"({control.metadata['loopRemoval']}); neurons and input identical: {sameNeuronsAndInput}; kept synapses "
            f"as the parent's: {keptAsParent}; no loop: {loopFree}; every removed synapse closes a loop: "
            f"{nothingNeedless}; window counts differing from the parent with the removed synapses at 0: "
            f"{differingShare:.2e}"
        )
        passed &= (
            sameNeuronsAndInput and keptAsParent and loopFree and nothingNeedless and exact
            and differingShare <= differingShareLimit
        )
    return checkResults.record("controls_without_loops", passed, **informationOfLiquid)


def frontEndsVersusAuthors(context, checkResults, beatCount = 200):
    """Our encoders against the authors' functions on real beats of every per-beat front end (final split and the
    first CV split): identical spikes."""
    generator = numpy.random.default_rng(7)
    beats = context.heartbeatData.beatsOfSet["DS1"]
    rows = numpy.sort(generator.choice(len(beats["label"]), min(beatCount, len(beats["label"])), replace = False))
    authorsCode, cpu = context.authorsCode, torch.device("cpu")
    informationOfCase, passed = {}, True
    for frontEnd in config.frontEndsOf(context.settings.perBeatConfigurations):
        for split in ("final", context.settings.splitNames[1]):
            normalisedBeats = context.workPlan.normalised(frontEnd[0], frontEnd[1], split)[0][rows]
            if frontEnd[2] == "multi":
                reference = authorsCode.spikeCoding.MultiThreshold(
                    normalisedBeats,
                    None,
                    200,
                    detect_edges = "both",
                    include_endpoints = True,
                    separate_polarity = False,
                    save_to_disk = False
                )[0]
            elif frontEnd[2] == "latency":
                reference = authorsCode.spikeCoding.counts_to_binary_population_roundrobin(
                    authorsCode.spikeCoding.BoundedDelayLatencyCoding(
                        normalisedBeats,
                        Dmax = 64,
                        pop_size = 1,
                        batch_size = 1024,
                        device = cpu
                    ),
                    bin_pop = 10,
                    save_to_disk = False
                )
            else:
                continue                                    # rate coding is their own function, called as it is
            same = numpy.array_equal(
                encode.encode(authorsCode, normalisedBeats, frontEnd[2], cpu).numpy(),
                numpy.asarray(reference, numpy.uint8)
            )
            informationOfCase[f"{config.frontEndTag(frontEnd)}/{split}"] = "same" if same else "DIFFERENT"
            passed &= bool(same)
    return checkResults.record("frontends_vs_authors", passed, beats = len(rows), **informationOfCase)


def picksExample(context, checkResults):
    """3.7 on a hand-worked table: run ranks (ties share) give mean ranks 7/3, 5.5/3, 5.5/3; 7 and 11 tie and the
    higher mean macro F1 (11) wins (a); SVEB means 0.20, 0.20, 0.15: 3 and 7 tie, the lower number (3) wins (b)."""
    example = PICKS_EXAMPLE
    pickA, pickB, table = plan.pickFromTable(example["configurations"], example["macroF1"], example["svebF1"])
    passed = (
        (pickA, pickB) == example["expectedPicks"]
        and numpy.allclose([row["mean_rank"] for row in table], [7 / 3, 5.5 / 3, 5.5 / 3])
    )
    return checkResults.record("picks_hand_example", passed, pick_a = pickA, pick_b = pickB)


def brian2Paper(context, checkResults, perClass = 2):
    """Table 3.10: Brian2 and our simulator run the liquid of [1] (Eqs. 17-19) on DS2 beats of each class."""
    pickedRows, spikes = classBeats(context, perClass)
    comparison = brian2_check.compare(
        paperFinal(context, context.settings.seeds[0]),
        list(spikes),
        config.PER_BEAT_STEPS
    )
    return checkResults.record(
        "brian2_paper_liquid",
        comparison["pass"] and comparison["closed_loop_identical"],
        beats = len(pickedRows),
        spikes = comparison["spikes"],
        worst_open_loop_diff = comparison["worst_open_loop_diff"],
        closed_loop_identical = comparison["closed_loop_identical"]
    )


def brian2Maass(context, checkResults, perClass = 1):
    """Table 3.10: Brian2 runs our update of Maass's liquid at M1's settings on DS2 beats of each class: open loop
    within 1e-9 and no threshold decision different; closed loop reported."""
    pickedRows, spikes = classBeats(context, perClass)
    maassLiquid, gain, inputSize, calibrated = maassAtM1(context, context.settings.seeds[0])
    voltagesOfInput = [
        numpy.random.default_rng([context.settings.seeds[0], 11, i]).uniform(
            config.REST_LEVEL,
            1.0,
            maassLiquid.neuronCount
        )
        for i in range(len(spikes))
    ]
    comparison = brian2_check.compare(
        maassLiquid,
        list(spikes),
        config.PER_BEAT_STEPS,
        gain,
        inputSize,
        context.settings.subSteps,
        voltagesOfInput
    )
    return checkResults.record(
        "brian2_maass_liquid",
        comparison["pass"],
        beats = len(pickedRows),
        spikes = comparison["spikes"],
        g = gain,
        input_size = inputSize,
        calibrated = calibrated,
        n_sub = context.settings.subSteps,
        worst_open_loop_diff = comparison["worst_open_loop_diff"],
        closed_loop_identical = comparison["closed_loop_identical"]
    )


def bitsComparison(context, checkResults, perClass = 1):
    """3.9: our 32-bit run on this device against the 64-bit path, same spikes forced: a measurement (reported)."""
    pickedRows, spikes = classBeats(context, perClass)
    maassLiquid, gain, inputSize, _ = maassAtM1(context, context.settings.seeds[0])
    comparisonOfLiquid = {
        "paper": brian2_check.bitsComparison(
            paperFinal(context, context.settings.seeds[0]),
            list(spikes),
            config.PER_BEAT_STEPS,
            context.device
        ),
        "maass": brian2_check.bitsComparison(
            maassLiquid,
            list(spikes),
            config.PER_BEAT_STEPS,
            context.device,
            gain,
            inputSize,
            context.settings.subSteps,
            [numpy.full(maassLiquid.neuronCount, config.REST_LEVEL) for _ in spikes]
        )
    }
    return checkResults.record(
        "bits_32_vs_64",
        None,
        report = True,
        **{
            f"{liquidName}_{stateName}": value for liquidName,
            comparison in comparisonOfLiquid.items() for stateName,
            value in comparison["worst_by_state"].items()
        },
        paper_spike_flips = comparisonOfLiquid["paper"]["spike_flips"],
        maass_spike_flips = comparisonOfLiquid["maass"]["spike_flips"]
    )


def runAll(context, full = True):
    """SMOKE and BENCHMARK: every check. FULL: the cheap ones, once per machine."""
    environment.log("== checks")
    checkResults = CheckResults(context)

    # The checks, cheap and heavy
    cheapChecks = (
        [
            ("data", lambda: dataChecks(context, checkResults)),
            ("end_of_record", lambda: endOfRecord(context, checkResults))
        ]
        + [
            (
                f"encoding_alignment_{filterName}",
                (lambda name = filterName: encodingAlignment(context, checkResults, name))
            )
            for filterName in config.FILTERS
        ]
    )
    heavyChecks = (
        [
            (f"window_alignment_{filterName}", (lambda name = filterName: windowAlignment(context, checkResults, name)))
            for filterName in config.FILTERS
        ]
        + [
            ("segments_vs_one_run", lambda: segmentsVersusOneRun(context, checkResults)),
            ("frontends_vs_authors", lambda: frontEndsVersusAuthors(context, checkResults)),
            ("controls_without_loops", lambda: controlsWithoutLoops(context, checkResults)),
            ("picks_hand_example", lambda: picksExample(context, checkResults)),
            ("brian2_paper_liquid", lambda: brian2Paper(context, checkResults)),
            ("brian2_maass_liquid", lambda: brian2Maass(context, checkResults)),
            ("bits_32_vs_64", lambda: bitsComparison(context, checkResults))
        ]
    )

    # Run each (FULL: not again once passed); an exception is a failed check, and the others still run
    for name, check in cheapChecks + (heavyChecks if full else []):
        if not full and checkResults.resultOfCheck.get(name, {}).get("ok") is True:
            continue
        try:
            check()
        except Exception as exception:                      # noqa: BLE001
            checkResults.record(
                name,
                False,
                error = f"{exception.__class__.__name__}: {exception}",
                traceback = traceback.format_exc()[-2000:]
            )
    return checkResults.resultOfCheck


def selfTest(context):
    """SELF_TEST: the quick checks first (encoders, alignment, controls, picks, Brian2 on one beat); a failure stops
    the session before anything else runs."""
    environment.log("== self-test")
    checkResults = CheckResults(context)
    quickChecks = [
        ("frontends_vs_authors", lambda: frontEndsVersusAuthors(context, checkResults, beatCount = 16)),
        ("encoding_alignment_morph", lambda: encodingAlignment(context, checkResults, "morph", beatCount = 200)),
        ("controls_without_loops", lambda: controlsWithoutLoops(context, checkResults)),
        ("picks_hand_example", lambda: picksExample(context, checkResults)),
        ("brian2_paper_liquid", lambda: brian2Paper(context, checkResults, perClass = 1))
    ]
    failed = []
    for name, check in quickChecks:
        try:
            if check() is False:
                failed.append(name)
        except Exception as exception:                      # noqa: BLE001
            checkResults.record(name, False, error = f"{exception.__class__.__name__}: {exception}")
            failed.append(name)
    if failed:
        raise RuntimeError(
            f"self-test failed ({', '.join(failed)}); nothing else was run. Fix it, or set " "SELF_TEST = False."
        )

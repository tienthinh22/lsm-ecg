"""MIT-BIH to DS1 and DS2 (3.2, 3.3)."""
import contextlib
import io
import os

import numpy
import pandas
from sklearn.model_selection import StratifiedGroupKFold

from lsm_ecg.config import config
from lsm_ecg.data import data


class HeartbeatData:
    """The signals and beats of DS1 and DS2, read once per session.

    The MLII lead of each record under both filters, the beats of Table 3.1 with a full segment, in the authors'
    order, the RR intervals around each beat, and the grouped stratified CV folds of [1]. Beat order: the authors'
    (shuffled with seed 42, then grouped by class), so that the CV folds are those of [1]. beatsOfSet[set]:
    segments[filter] (n, 577), label, record, rPeak (R sample), symbol, rrIntervals (n, 3): RR before, local mean
    RR, record median RR. filteredSignals[filter][record]: the whole filtered record, for the streams.

    Use it for every row index the jobs use: trainingRows, evaluationRows and splitTrainingRows give the rows of a
    split, the same on every machine.

    Contract:
        Requires: the MIT-BIH records of DS1 and DS2 in settings.inputDirectory.
        Guarantees: the same beats, order and folds on every machine; SMOKE keeps only the first seconds of each
            record, and says how many. authorsChecks holds the comparison with the authors' own preprocessing.
        Treat it as read-only after construction: the jobs share it."""

    def __init__(self, settings, authorsCode, log = print):
        """Read and filter every record, keep its beats, put them in the authors' order, cut the segments, make the
        folds and compare with the authors' preprocessing."""
        # Each record: its MLII signal under both filters, its beats with a full segment, and their RR intervals
        self.settings, self.authorsCode = settings, authorsCode
        self.smokeSeconds = None                    # SMOKE: the seconds of each record kept (set by cutForSmoke)
        self.recordsOfSet = {"DS1": list(config.DS1), "DS2": list(config.DS2)}
        self.filteredSignals = {filterName: {} for filterName in config.FILTERS}
        self.beatsOfSet, partsOfSet = {}, {}
        for setName, records in self.recordsOfSet.items():
            parts = []
            for record in records:
                signal, annotationSamples, symbols = data.readMLII(os.path.join(settings.inputDirectory, record))
                for filterName in config.FILTERS:
                    self.filteredSignals[filterName][record] = data.filterSignal(authorsCode, signal, filterName)
                keptBeats = [
                    (sample, symbol) for sample,
                    symbol in zip(annotationSamples, symbols)
                    if symbol in config.CLASS_OF_SYMBOL and sample - config.HALF_SEGMENT >= 0
                    and sample + config.HALF_SEGMENT + 1 <= len(signal)
                ]
                rPeaks = numpy.array([sample for sample, _ in keptBeats], numpy.int64)
                allBeatSamples = [
                    sample for sample,
                    symbol in zip(annotationSamples, symbols) if symbol in data.BEAT_SYMBOL_SET
                ]
                parts.append(
                    (record, rPeaks, [symbol for _, symbol in keptBeats], data.rrIntervals(allBeatSamples, rPeaks))
                )
            partsOfSet[setName] = parts

        # Each set's beats joined across its records, in the authors' order
        for setName, parts in partsOfSet.items():
            records = numpy.concatenate([[record] * len(rPeaks) for record, rPeaks, _, _ in parts]).astype("U4")
            rPeaks = numpy.concatenate([partRPeaks for _, partRPeaks, _, _ in parts])
            symbols = numpy.concatenate([partSymbols for _, _, partSymbols, _ in parts]).astype("U1")
            rrIntervals = numpy.vstack([partIntervals for _, _, _, partIntervals in parts])
            order = self.authorsOrder(symbols, records)
            self.beatsOfSet[setName] = {
                "record": records[order],
                "rPeak": rPeaks[order],
                "symbol": symbols[order],
                "rrIntervals": rrIntervals[order],
                "label": numpy.array([config.CLASS_OF_SYMBOL[symbol] for symbol in symbols[order]], numpy.int64)
            }

        # SMOKE's cut, then the segments, the folds and the check against the authors
        if settings.smoke:
            self.cutForSmoke(log)
        for setName, beats in self.beatsOfSet.items():
            beats["segments"] = {
                filterName: self.cutSegments(filterName, beats["record"], beats["rPeak"])
                for filterName in config.FILTERS
            }
        self.folds = self.makeFolds()
        self.authorsChecks = self.checkAgainstAuthors()

    def authorsOrder(self, symbols, records):
        """The permutation the authors' code applies: Shuffle_data (seed 42), then Make_Data_Stratified (N, SVEB,
        VEB parts, each in shuffled order, every beat kept). Their functions, run on the beat indices."""
        script = self.authorsCode.crossValidationScript
        numericalLabels = script.Numerical_Labels(list(symbols))
        beatIndices = numpy.arange(len(symbols))[:, None]
        shuffledIndices, shuffledLabels, shuffledRecords = script.Shuffle_data(
            beatIndices,
            numericalLabels,
            records,
            seed = 42
        )
        with contextlib.redirect_stdout(io.StringIO()):          # their "taking all of them" messages
            stratifiedIndices, _, _ = self.authorsCode.stratification.Make_Data_Stratified(
                shuffledIndices,
                shuffledLabels,
                shuffledRecords,
                num_data = 50000,
                Type_Class = "SuperC"
            )
        return numpy.asarray(stratifiedIndices)[:, 0].astype(numpy.int64)

    def cutForSmoke(self, log):
        """SMOKE: the records cut to their first SMOKE_SECONDS, and the beats whose 32 windows end inside (doubled
        until every class is in both sets)."""
        seconds = float(self.settings.smokeSeconds)
        while True:
            sampleLimit = int(seconds * config.SAMPLING_RATE)
            keepOfSet = {
                setName: beats["rPeak"] - config.HALF_SEGMENT + config.WINDOW_SPAN <= sampleLimit for setName,
                beats in self.beatsOfSet.items()
            }
            if all(
                len(numpy.unique(beats["label"][keepOfSet[setName]])) == 3 for setName,
                beats in self.beatsOfSet.items()
            ) or seconds >= 1806:
                break
            seconds *= 2
        for setName, beats in self.beatsOfSet.items():
            self.beatsOfSet[setName] = {key: values[keepOfSet[setName]] for key, values in beats.items()}
        for filterName in config.FILTERS:
            self.filteredSignals[filterName] = {
                record: signal[:sampleLimit] for record,
                signal in self.filteredSignals[filterName].items()
            }
        self.smokeSeconds = seconds
        log(
            f"SMOKE: the first {seconds:.0f} s of each record: DS1 {len(self.beatsOfSet['DS1']['label'])} beats, "
            f"DS2 {len(self.beatsOfSet['DS2']['label'])} beats"
        )

    def cutSegments(self, filterName, records, rPeaks):
        """Each beat's segment R - 288 .. R + 288 of the filtered record (577 samples)."""
        segments = numpy.empty((len(rPeaks), config.SEGMENT_LENGTH), numpy.float64)
        for i, (record, rPeak) in enumerate(zip(records, rPeaks)):
            segments[i] = self.filteredSignals[filterName][record][
                rPeak - config.HALF_SEGMENT: rPeak + config.HALF_SEGMENT + 1
            ]
        return segments

    def makeFolds(self):
        """Repeated grouped stratified 4-fold CV of DS1 (3.8): StratifiedGroupKFold, shuffled with seeds 11, 23, 37,
        grouped by record, stratified by class, on the beats in the authors' order."""
        labels, records = self.beatsOfSet["DS1"]["label"], self.beatsOfSet["DS1"]["record"]
        foldRowsOfSplit = {}
        for repeat, seed in enumerate(config.CROSS_VALIDATION_SEEDS, 1):
            splitter = StratifiedGroupKFold(config.CROSS_VALIDATION_FOLDS, shuffle = True, random_state = seed)
            for fold, (trainingRows, validationRows) in enumerate(
                splitter.split(numpy.zeros(len(labels)), labels, records),
                1
            ):
                foldRowsOfSplit[(repeat, fold)] = (numpy.sort(trainingRows), numpy.sort(validationRows))
        return foldRowsOfSplit

    def checkAgainstAuthors(self):
        """On the real data: DS1's order and labels and the folds equal the authors' released files; the counts of
        Table 3.2. (On other data these are reported as not applicable.)"""
        labelsDS1 = self.beatsOfSet["DS1"]["label"]
        result = {
            "class_counts": {
                setName: numpy.bincount(beats["label"], minlength = 3).tolist() for setName,
                beats in self.beatsOfSet.items()
            },
            "expected_counts": {"DS1": [45827, 943, 3787], "DS2": [44216, 1837, 3219]}
        }
        foldDefinitions = self.authorsCode.foldDefinitions
        if self.settings.smoke or foldDefinitions["n_samples"] != len(labelsDS1):
            result["folds_match_authors"] = None
            return result
        foldsMatch = True
        for fold in foldDefinitions["folds"]:
            trainingRows, validationRows = self.folds[(fold["rep"], fold["fold"])]
            foldsMatch &= (
                numpy.array_equal(numpy.sort(fold["train_idx"]), trainingRows)
                and numpy.array_equal(numpy.sort(fold["val_idx"]), validationRows)
            )
        result["folds_match_authors"] = bool(foldsMatch)
        authorsBeats = pandas.read_csv(
            os.path.join(self.authorsCode.repositoryDirectory, "splits", "patient_ids_train.csv")
        )
        result["ds1_order_matches_authors"] = bool(
            numpy.array_equal(authorsBeats.patient_id.astype(str).values, self.beatsOfSet["DS1"]["record"])
            and numpy.array_equal(authorsBeats.label.values, labelsDS1)
        )
        return result

    def trainingRows(self, training):
        """DS1 rows a readout is trained on: all of DS1, a CV split's training part, the beats at least k s into their
        record (DS1-from<k>s), or all but record 201 (DS1-no201)."""
        beatCount = len(self.beatsOfSet["DS1"]["label"])
        if training == "DS1":
            return numpy.arange(beatCount)
        if training.startswith("cv-"):
            return self.folds[config.parseSplit(training)][0]
        variant = training[len("DS1-"):]
        if variant == "no201":
            return numpy.flatnonzero(self.beatsOfSet["DS1"]["record"] != config.RECORD_201)
        if variant.startswith("from") and variant.endswith("s"):
            return numpy.flatnonzero(
                self.beatsOfSet["DS1"]["rPeak"] >= int(round(float(variant[4:-1]) * config.SAMPLING_RATE))
            )
        raise ValueError(training)

    def evaluationRows(self, training):
        """(set, rows) a readout is scored on: a CV split's held-out DS1 beats, otherwise every DS2 beat (the
        reduced DS2 test sets are taken from these predictions in the export)."""
        if training.startswith("cv-"):
            return "DS1", self.folds[config.parseSplit(training)][1]
        return "DS2", numpy.arange(len(self.beatsOfSet["DS2"]["label"]))

    def splitTrainingRows(self, split):
        """The DS1 rows whose data set the split's front end (percentiles, A_in) and readout learn from."""
        return self.trainingRows("DS1" if split == "final" else split)

"""The export: everything a later analysis needs, rebuilt from the saved files at the end of every session. It scores
the saved predictions on the test sets of 3.8 and summarises the early beats (3.8, 4.1.2), but computes no statistic
and applies no rule."""
import glob
import json
import os
import re
import time

import numpy
import pandas
import sklearn.metrics

from lsm_ecg.config import config
from lsm_ecg.environment import environment
from lsm_ecg.export import export
from lsm_ecg import utilities
from lsm_ecg.jobs import scheduling
from lsm_ecg.readout import readout


class Exporter:
    """Writes the export folder (export/README.md lists its files) from what is on disk.

    Every fit's saved predictions are scored on each test set that fits its training set (3.8): a CV split on its
    held-out DS1 beats; a fit on DS1 on all of DS2, DS2 without record 202, without 232, and from each cut-off; a
    refit from k s on DS2 from k s; a refit without 201 on DS2, without 202 and without 232. The beats are grouped by
    position in their record, by class and, for record 232, by their place in the SVEB runs, and the liquids'
    activity and the readouts' SVEB score percentiles summarised per group.

    Use it once per session, after the jobs (and in merge mode): Exporter(context).run().

    Contract:
        Requires: a Context (settings, heartbeatData, resultStore, workPlan); fits whose JSON exists have their npz.
        Guarantees: rebuilt whole every time, from the files only, so it is the same on any machine with the same
            files; it never changes a fit, a state or a liquid.
        Thread safety: one thread; it may run while no job writes into the folder."""

    def __init__(self, context):
        """The cut-offs of the test sets; the beat groups and SVEB runs are made when first needed."""
        self.context, self.settings, self.heartbeatData = context, context.settings, context.heartbeatData
        self.cutoffs = sorted({int(value) for value in (*self.settings.otherCutoffs, self.settings.dropSeconds)})
        self.groupsOfSet, self.runsOfSet = {}, {}

    def beatsOf(self, setName):
        """The beats of a set (DS1 or DS2)."""
        return self.heartbeatData.beatsOfSet[setName]

    def exportPath(self, *parts):
        """Return a path inside the export folder."""
        return self.settings.path("export", *parts)

    def testsFor(self, training):
        """The test sets a fit is scored on, by its training set (3.8)."""
        if training.startswith("cv-"):
            return ["val"]
        if training == "DS1":
            return ["DS2", "DS2-no202", "DS2-no232"] + [f"DS2-from{cutoff}s" for cutoff in self.cutoffs]
        if training == "DS1-no201":
            return ["DS2", "DS2-no202", "DS2-no232"]
        return ["DS2-" + training[len("DS1-"):]]

    def testMask(self, test):
        """The DS2 beats of a test set: all, without record 202, without 232, or from k s into each record."""
        beats = self.beatsOf("DS2")
        if test == "DS2":
            return numpy.ones(len(beats["label"]), bool)
        if test == "DS2-no202":
            return beats["record"] != config.RECORD_202
        if test == "DS2-no232":
            return beats["record"] != config.RECORD_232
        match = re.fullmatch(r"DS2-from(\d+)s", test)
        return beats["rPeak"] >= int(match.group(1)) * config.SAMPLING_RATE

    @staticmethod
    def scored(labels, predictions, scores):
        """The measures of readout.metrics, and the one-vs-rest AUC of each class's scores (NaN when a class is
        missing) and their mean."""
        measures = readout.metrics(labels, predictions)
        measures["confusion_matrix"] = json.dumps(measures["confusion_matrix"])
        aucs = []
        for label, className in enumerate(config.CLASSES):
            isClass = labels == label
            measures[f"auc_{className}"] = (
                float(sklearn.metrics.roc_auc_score(isClass, scores[:, label]))
                if isClass.any() and (~isClass).any() else float("nan")
            )
            if numpy.isfinite(measures[f"auc_{className}"]):
                aucs.append(measures[f"auc_{className}"])
        measures["auc_macro"] = float(numpy.mean(aucs)) if aucs else float("nan")
        return measures

    def position(self, setName):
        """Each beat's position in its record: first 10 s, 10-30 s, or 30 s or more."""
        seconds = self.beatsOf(setName)["rPeak"] / config.SAMPLING_RATE
        return numpy.where(
            seconds < 10,
            export.POSITIONS[0],
            numpy.where(seconds < 30, export.POSITIONS[1], export.POSITIONS[2])
        )

    def runs(self, setName):
        """(group, position in its SVEB run) of each beat, the beats in record order: an SVEB beat's place in its run
        of consecutive SVEB beats (1 = first), a normal beat right after an SVEB beat or after a normal beat."""
        if setName not in self.runsOfSet:
            # The beats in time order within each record, with the previous beat's label (-1 at a record's start)
            beats = self.beatsOf(setName)
            order = numpy.lexsort((beats["rPeak"], beats["record"]))
            orderedLabels, orderedRecords = beats["label"][order], beats["record"][order]
            sameRecord = numpy.r_[False, orderedRecords[1:] == orderedRecords[:-1]]
            previousLabels = numpy.where(sameRecord, numpy.r_[-1, orderedLabels[:-1]], -1)

            # Each SVEB beat's place in its run, then each beat's group
            runPositions = numpy.zeros(len(orderedLabels), numpy.int64)
            for i in range(len(orderedLabels)):
                if orderedLabels[i] == 1:
                    runPositions[i] = (
                        runPositions[i - 1] + 1 if (i > 0 and sameRecord[i] and orderedLabels[i - 1] == 1) else 1
                    )
            runGroups = numpy.full(len(orderedLabels), "other", object)
            runGroups[runPositions == 1] = export.RUN_GROUPS[0]
            runGroups[runPositions == 2] = export.RUN_GROUPS[1]
            runGroups[runPositions >= 3] = export.RUN_GROUPS[2]
            runGroups[(orderedLabels == 0) & (previousLabels == 1)] = export.RUN_GROUPS[3]
            runGroups[(orderedLabels == 0) & (previousLabels == 0)] = export.RUN_GROUPS[4]

            # Back to the data's beat order
            groupOfBeat = numpy.empty(len(orderedLabels), object)
            runPositionOfBeat = numpy.empty(len(orderedLabels), numpy.int64)
            groupOfBeat[order], runPositionOfBeat[order] = runGroups, runPositions
            self.runsOfSet[setName] = (groupOfBeat, runPositionOfBeat)
        return self.runsOfSet[setName]

    def groups(self, setName):
        """(records, position, group, mask): records (all; DS2 also without 232 and 232 alone) x position x class,
        and record 232's beats by their place in its SVEB runs (all, and 30 s or more in)."""
        if setName not in self.groupsOfSet:
            beats = self.beatsOf(setName)
            beatCount, positions, labels = len(beats["label"]), self.position(setName), beats["label"]

            # Records x position x class
            recordGroups = [("all", numpy.ones(beatCount, bool))]
            if setName == "DS2":
                recordGroups += [
                    ("without 232", beats["record"] != config.RECORD_232),
                    ("232", beats["record"] == config.RECORD_232)
                ]
            groups = []
            for recordsName, recordsMask in recordGroups:
                for positionName in ("all",) + export.POSITIONS:
                    positionMask = recordsMask if positionName == "all" else recordsMask & (positions == positionName)
                    for className in ("all",) + config.CLASSES:
                        groups.append(
                            (
                                recordsName,
                                positionName,
                                className,
                                positionMask if className == "all"
                                else positionMask & (labels == config.CLASSES.index(className))
                            )
                        )

            # Record 232's beats by their place in its SVEB runs
            if setName == "DS2":
                (
                    runGroupOfBeat,
                    runPositionOfBeat
                ), isRecord232 = self.runs(setName), beats["record"] == config.RECORD_232
                for positionName in ("all", export.POSITIONS[2]):
                    positionMask = isRecord232 if positionName == "all" else isRecord232 & (positions == positionName)
                    groups += [
                        ("232", positionName, groupName, positionMask & (runGroupOfBeat == groupName))
                        for groupName in export.RUN_GROUPS
                    ]
                    groups += [
                        (
                            "232",
                            positionName,
                            groupName,
                            positionMask & (runPositionOfBeat >= first) & (runPositionOfBeat <= last)
                        )
                        for groupName,
                        first,
                        last in export.RUN_SPLITS
                    ]
            self.groupsOfSet[setName] = [group for group in groups if group[3].any()]
        return self.groupsOfSet[setName]

    def summary(self, values, setName, **key):
        """One row per beat group of the set: the values' count, mean, median and quartiles, with the key fields."""
        rows = []
        for recordsName, positionName, groupName, mask in self.groups(setName):
            groupValues = values[mask]
            quartiles = numpy.percentile(groupValues, [25, 50, 75])
            rows.append(
                {
                    **key,
                    "ds": setName,
                    "records": recordsName,
                    "position": positionName,
                    "group": groupName,
                    "n": int(mask.sum()),
                    "mean": float(groupValues.mean()),
                    "median": float(quartiles[1]),
                    "q25": float(quartiles[0]),
                    "q75": float(quartiles[2])
                }
            )
        return rows

    def scorePercentile(self, scores):
        """4.1.2: each DS2 beat's SVEB score as the share of reference beats with a lower score, ties counting half;
        reference: the non-SVEB beats of the DS2 records other than 232."""
        beats = self.beatsOf("DS2")
        referenceScores = numpy.sort(scores[(beats["label"] != 1) & (beats["record"] != config.RECORD_232)])
        return (
            (numpy.searchsorted(referenceScores, scores, "left") + numpy.searchsorted(referenceScores, scores, "right"))
            / (2.0 * len(referenceScores))
        )

    def classCounts(self):
        """The beats of each record (and all records) of each set, by class, before and from each cut-off (3.8)."""
        rows = []
        for setName in ("DS1", "DS2"):
            beats = self.beatsOf(setName)
            for record in sorted(set(beats["record"].tolist())) + ["all"]:
                recordMask = numpy.ones(len(beats["label"]), bool) if record == "all" else beats["record"] == record
                for cutoff in self.cutoffs:
                    for part, partMask in (
                        ("before", beats["rPeak"] < cutoff * config.SAMPLING_RATE),
                        ("from", beats["rPeak"] >= cutoff * config.SAMPLING_RATE)
                    ):
                        counts = numpy.bincount(beats["label"][recordMask & partMask], minlength = 3)
                        rows.append(
                            {
                                "ds": setName,
                                "record": record,
                                "cutoff_s": cutoff,
                                "part": part,
                                **{className: int(counts[i]) for i, className in enumerate(config.CLASSES)},
                                "total": int(counts.sum())
                            }
                        )
        return rows

    def beatTable(self, setName):
        """One row per beat of the set: record, R sample, label, RR intervals, position, run group and position, and
        every streaming liquid's activity on it."""
        beats = self.beatsOf(setName)
        table = pandas.DataFrame(
            {
                "row": numpy.arange(len(beats["label"])),
                "record": beats["record"],
                "r_sample": beats["rPeak"],
                "label": beats["label"],
                "label_name": [config.CLASSES[label] for label in beats["label"]],
                "symbol": beats["symbol"],
                "rr_before_s": beats["rrIntervals"][:, 0],
                "local_mean_rr_s": beats["rrIntervals"][:, 1],
                "record_median_rr_s": beats["rrIntervals"][:, 2],
                "position": self.position(setName)
            }
        )
        table["run_group"], table["run_position"] = self.runs(setName)
        for path in sorted(glob.glob(self.settings.path("liquids", "*", "*", "s*_activity.npz"))):
            row, frontEnd = path.split(os.sep)[-3], path.split(os.sep)[-2]
            table[f"activity_{row}_{frontEnd}_{os.path.basename(path).split('_')[0]}"] = numpy.load(path)[setName]
        return table

    def writeResults(self):
        """results.csv: every fit scored on each of its test sets. Returns the results and, for every fit scored on
        all of DS2, its SVEB score percentiles summarised per beat group."""
        resultRows, scoreRows = [], []
        for jsonPath in sorted(glob.glob(self.settings.path("fits", "*.json"))):
            fit = environment.loadJSON(jsonPath)
            if fit is None:
                continue
            fitFileContent = numpy.load(jsonPath[:-5] + ".npz")
            evaluationRows = fitFileContent["eval_index"]
            labels = fitFileContent["y_true"].astype(int)
            predictions = fitFileContent["y_pred"].astype(int)
            scores = fitFileContent["scores"].astype(numpy.float64)

            # A fit scored on all of DS2: its SVEB score percentiles per beat group
            if not fit["train"].startswith("cv-") and len(evaluationRows) == len(self.beatsOf("DS2")["label"]):
                svebScores = numpy.empty(len(evaluationRows))
                svebScores[evaluationRows] = scores[:, 1]
                scoreRows += self.summary(
                    self.scorePercentile(svebScores),
                    "DS2",
                    row = fit["row"],
                    config = fit["config"],
                    seed = fit["seed"],
                    front_end = fit["front_end"],
                    train = fit["train"],
                    fit = fit["fit"]
                )

            # Its measures on each test set
            for test in self.testsFor(fit["train"]):
                mask = numpy.ones(len(evaluationRows), bool) if test == "val" else self.testMask(test)[evaluationRows]
                if mask.any():
                    resultRows.append(
                        {
                            "row": fit["row"],
                            "config": fit["config"],
                            "seed": fit["seed"],
                            "front_end": fit["front_end"],
                            "readout": fit["readout"],
                            "train": fit["train"],
                            "test": test,
                            "n": int(mask.sum()),
                            **self.scored(labels[mask], predictions[mask], scores[mask]),
                            "fit": fit["fit"],
                            "machine": fit.get("machine"),
                            "share": fit.get("share"),
                            "gpu": fit.get("gpu"),
                            "session": fit.get("session")
                        }
                    )
        results = pandas.DataFrame(resultRows)
        if len(results):
            results = (
                results.assign(_s = results["seed"].fillna(-1))
                .sort_values(["row", "config", "_s", "train", "test"]).drop(columns = "_s")
            )
        results.to_csv(self.exportPath("results.csv"), index = False)
        return results, scoreRows

    def writePicks(self):
        """picks.json: the picks of every stage-1 row that has them."""
        settings = self.settings
        environment.saveJSON(
            {
                row: environment.loadJSON(settings.path("picks", f"{row}.json")) for row in config.STAGE1_ROWS
                if os.path.exists(settings.path("picks", f"{row}.json"))
            },
            self.exportPath("picks.json")
        )

    def writeLiquids(self):
        """liquids.csv: every saved firing statistic (final split), one row per liquid."""
        liquidRows = [
            {
                "row": path.split(os.sep)[-3],
                "front_end": path.split(os.sep)[-2],
                **{
                    key: value for key,
                    value in (environment.loadJSON(path) or {}).items() if not isinstance(value, (dict, list))
                }
            }
            for path in sorted(glob.glob(self.settings.path("liquids", "*", "*", "s*_stats.json")))
        ]
        pandas.DataFrame(liquidRows).to_csv(self.exportPath("liquids.csv"), index = False)

    def writeCollected(self):
        """The calibrations, memory tests and forgetting times (keyed by front end), the checks and the benchmarks
        (keyed by file), each collected into one JSON file."""
        settings = self.settings
        for name in ("maass_calibration", "memory_test", "forgetting_time"):     # one file per front end
            environment.saveJSON(
                {
                    os.path.basename(path)[len(name) + 2:-5]: environment.loadJSON(path)
                    for path in sorted(glob.glob(settings.path("liquids", f"{name}__*.json")))
                },
                self.exportPath(f"{name}.json")
            )
        environment.saveJSON(
            {
                os.path.basename(path)[:-5]: environment.loadJSON(path)
                for path in sorted(glob.glob(settings.path("checks", "*.json")))
            },
            self.exportPath("checks.json")
        )
        environment.saveJSON(
            {
                os.path.basename(path)[:-5]: environment.loadJSON(path)
                for path in sorted(glob.glob(settings.path("benchmark", "*.json")))
            },
            self.exportPath("benchmark.json")
        )

    def writeBeats(self):
        """beats_DS1.csv and beats_DS2.csv; returns every activity column summarised per beat group."""
        activityRows = []
        for setName in ("DS1", "DS2"):
            beats = self.beatTable(setName)
            beats.to_csv(self.exportPath(f"beats_{setName}.csv"), index = False)
            for column in [column for column in beats.columns if column.startswith("activity_")]:
                row, rest = column[len("activity_"):].split("_", 1)
                frontEnd, seed = rest.rsplit("_", 1)
                activityRows += self.summary(
                    beats[column].to_numpy(numpy.float64),
                    setName,
                    row = row,
                    front_end = frontEnd,
                    seed = int(seed[1:])
                )
        return activityRows

    def writeStatus(self):
        """status.json and status.md: what is done, ready and waiting, per share. Returns the status rows."""
        status = scheduling.statusTable(self.context.resultStore, self.context.workPlan.jobs())
        environment.saveJSON(status, self.exportPath("status.json"))
        lines = [
            f"# Status ({utilities.utcNow()} UTC, session {self.context.tag})",
            "",
            "ready = can run now on that share's machine; waiting = needs other work first.",
            "",
            "| share | jobs | done | ready | waiting |",
            "|---|---|---|---|---|"
        ]
        lines += [
            f"| {row['share']} | {row['jobs']} | {row['done']} | {row['ready']} | {row['waiting']} |" for row in status
        ]
        lines += [f"- share {row['share']} waiting: {example}" for row in status for example in row["waiting_examples"]]
        environment.writeText(self.exportPath("status.md"), "\n".join(lines) + "\n")
        return status

    def run(self):
        """Write the whole export folder, in this order: results, picks, liquids, the collected JSON files, the beat
        tables, the early-beat summaries, the status and the README. Returns the results."""
        startTime, settings = time.time(), self.settings
        results, scoreRows = self.writeResults()
        self.writePicks()
        self.writeLiquids()
        self.writeCollected()
        activityRows = self.writeBeats()
        pandas.DataFrame(self.classCounts()).to_csv(self.exportPath("early_class_counts.csv"), index = False)
        pandas.DataFrame(activityRows).to_csv(self.exportPath("early_activity.csv"), index = False)
        pandas.DataFrame(scoreRows).to_csv(self.exportPath("early_scores.csv"), index = False)
        status = self.writeStatus()
        environment.writeText(self.exportPath("README.md"), export.README)
        environment.log(
            f"export: {len(results)} result lines from {len(glob.glob(settings.path('fits', '*.json')))} "
            f"fits ({time.time() - startTime:.0f} s)"
        )
        for row in status:
            environment.log(
                f"  share {row['share']}: {row['done']} of {row['jobs']} jobs done, {row['ready']} ready, "
                f"{row['waiting']} waiting"
            )
        return results

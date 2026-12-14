"""The readouts as the work plan runs them (3.6, 3.7, 3.8): fits queued on the CPU, the completeness check of a
unit, fits from saved states, the picks, and the refits on the saved DS1 -> DS2 states."""
import os
import time

import numpy

from lsm_ecg.config import config
from lsm_ecg.environment import environment
from lsm_ecg.plan import plan
from lsm_ecg.readout import readout
from lsm_ecg.readout.prepared_features import PreparedFeatures


class Fits:
    """Readout fits, picks and refits.

    One part of WorkPlan (plan/work_plan.py). A fit trains the readout of one configuration on one training set and
    scores it on the matching evaluation set (a CV split's held-out DS1 beats, or DS2); the configurations of a front
    end share one scaled training matrix. Fits run as tasks of the session's fit pool, on CPU threads, while the job
    loop goes on with the next simulation.

    Contract:
        Requires: the composite sets self.context (resultStore, fitPool), self.settings, self.heartbeatData and
            self.gridOfRow, and has the other parts' methods (paths, picks, seedsOf, ...).
        Guarantees: a fit already on disk is never refitted; a unit is marked done only once unitCheck() passes,
            which needs every fit and every file the unit makes.
        Thread safety: called from the job loop's thread; the queued tasks only read the arrays handed to them."""

    @staticmethod
    def trainingOf(split):
        """The training set of a split: all of DS1 for the final split, else the CV split itself."""
        return "DS1" if split == "final" else split

    def fitsDone(self, row, configurations, training):
        """Whether every fit of the configurations on the training set is on disk, for every seed of the row."""
        resultStore = self.context.resultStore
        return all(
            resultStore.fitDone(resultStore.fitIdentifier(row, configuration, seed, training))
            for configuration in configurations for seed in self.seedsOf(row)
        )

    def submitFits(self, job, row, frontEnd, seed, training, configurations, featuresDS1, featuresDS2, after = None):
        """The readouts of the configurations on one training matrix (one scaling shared by the SVM and the logistic
        regression)."""
        resultStore, heartbeatData = self.context.resultStore, self.heartbeatData
        remaining = [
            configuration for configuration in configurations
            if not resultStore.fitDone(resultStore.fitIdentifier(row, configuration, seed, training))
        ]
        if not remaining:
            if after:
                after()
            return

        def task():
            """Fit every remaining readout of the seed on the training rows, predict the evaluation rows, save each."""
            # One scaling of the training rows, shared by every configuration's readout
            trainingRows = heartbeatData.trainingRows(training)
            evaluationSet, evaluationRows = heartbeatData.evaluationRows(training)
            evaluationFeatures = featuresDS1 if evaluationSet == "DS1" else featuresDS2
            labels = heartbeatData.beatsOfSet["DS1"]["label"][trainingRows]
            preparedFeatures = PreparedFeatures(featuresDS1, trainingRows)

            # Fit, score and save each configuration's readout
            for configuration in remaining:
                startTime = time.time()
                classifier = readout.fit(
                    preparedFeatures,
                    labels,
                    config.LOSS_OF_READOUT[config.CONFIGURATIONS[configuration][3]],
                    readout.shuffleSeedOf(training)
                )
                predictions, scores = readout.predict(preparedFeatures, classifier, evaluationFeatures, evaluationRows)
                fitIdentifier = resultStore.fitIdentifier(row, configuration, seed, training)
                measures = resultStore.saveFit(
                    fitIdentifier,
                    {
                        "row": row,
                        "config": int(configuration),
                        "seed": seed,
                        "train": training,
                        "front_end": config.frontEndTag(frontEnd),
                        "readout": config.CONFIGURATIONS[configuration][3],
                        "n_train": int(len(trainingRows))
                    },
                    evaluationSet,
                    evaluationRows,
                    heartbeatData.beatsOfSet[evaluationSet]["label"][evaluationRows],
                    predictions,
                    scores,
                    preparedFeatures = preparedFeatures if training == "DS1" else None,
                    classifier = classifier if training == "DS1" else None,
                    seconds = time.time() - startTime
                )
                environment.log(
                    f"    fit {fitIdentifier}: macro F1 {measures['macro_f1']:.4f}, SVEB F1 "
                    f"{measures['f1_SVEB']:.3f}, VEB F1 {measures['f1_VEB']:.3f}"
                )
        self.context.fitPool.submit(job, task, after = after)
        self.context.fitPool.wait(self.settings.maxPendingFitCount)

    def unitCheck(self, row, frontEnd, split, configurations):
        """Return the check a unit must pass before its marker is written: every fit, and on the final split every
        seed's states and statistics (and activity, for a streaming row); a saved liquid where the unit keeps one."""
        def check():
            """(complete, reason): whether everything the unit must leave is on disk."""
            training = self.trainingOf(split)
            if not self.fitsDone(row, configurations, training):
                return False, "missing fits"
            if row != "A1" and split == "final":
                for seed in self.settings.seeds:
                    neededPaths = (
                        [self.statePath(row, frontEnd, seed, setName) for setName in ("DS1", "DS2")]
                        + [self.statsPath(row, frontEnd, seed)]
                    )
                    if row in config.STREAM_ROWS:
                        neededPaths.append(self.activityPath(row, frontEnd, seed))
                    missingPaths = [path for path in neededPaths if not os.path.exists(path)]
                    if missingPaths:
                        return False, f"missing {os.path.basename(missingPaths[0])}"
            if self.keepsLiquid(row, split):
                if any(not os.path.exists(self.liquidPath(row, frontEnd, split, seed)) for seed in self.settings.seeds):
                    return False, "missing liquid"
            return True, ""
        return check

    def fitFromStates(self, job, row, frontEnd, split, seed, configurations):
        """Queue a seed's fits from its saved states: the final split's DS1 and DS2 states, or a CV split's state
        file, which is deleted once its fits have succeeded."""
        if split == "final":
            featuresDS1, featuresDS2 = (
                numpy.load(self.statePath(row, frontEnd, seed, setName), mmap_mode = "r") for setName in ("DS1", "DS2")
            )
            self.submitFits(job, row, frontEnd, seed, "DS1", configurations, featuresDS1, featuresDS2)
        else:
            statePath = self.crossValidationStatePath(row, frontEnd, seed, split)

            def removeState(path = statePath):
                """Delete the CV state once its fits are saved (it is not kept)."""
                if os.path.exists(path):
                    os.remove(path)
            self.submitFits(
                job,
                row,
                frontEnd,
                seed,
                split,
                configurations,
                numpy.load(statePath, mmap_mode = "r"),
                None,
                after = removeState
            )

    def computePicks(self, row):
        """The row's two picks (3.7) from its CV fits, each configuration's scores averaged over the seeds; saved to
        picks/<row>.json with the per-run scores."""
        resultStore = self.context.resultStore
        configurations = list(self.gridOfRow[row])
        splits = self.settings.splitNames[1:]

        # Each CV run's macro and SVEB F1 of each configuration, averaged over the seeds
        macroF1 = numpy.zeros((len(splits), len(configurations)))
        svebF1 = numpy.zeros((len(splits), len(configurations)))
        for iSplit, split in enumerate(splits):
            for iConfiguration, configuration in enumerate(configurations):
                fitJSONPaths = [
                    resultStore.fitPaths(resultStore.fitIdentifier(row, configuration, seed, split))[0]
                    for seed in self.seedsOf(row)
                ]
                measuresOfSeeds = [self.requiredJSON(path)["metrics"] for path in fitJSONPaths]
                macroF1[iSplit, iConfiguration] = numpy.mean([measures["macro_f1"] for measures in measuresOfSeeds])
                svebF1[iSplit, iConfiguration] = numpy.mean([measures["f1_SVEB"] for measures in measuresOfSeeds])

        # The two picks, and every configuration's summary
        pickA, pickB, table = plan.pickFromTable(configurations, macroF1, svebF1)
        environment.saveJSON(
            {
                "row": row,
                "pick_a_friedman": pickA,
                "pick_b_sveb": pickB,
                "configs": sorted({pickA, pickB}),
                "cv_runs": splits,
                "seeds": list(self.seedsOf(row)),
                "table": table,
                "per_run_macro_f1": macroF1.round(10).tolist(),
                "per_run_f1_SVEB": svebF1.round(10).tolist()
            },
            self.picksPath(row)
        )
        environment.log(
            f"picks of {row}: (a) Friedman rank -> configuration {pickA}, (b) SVEB F1 -> configuration " f"{pickB}"
        )

    def runRefit(self, row, frontEnd, variant):
        """The readouts of the picks at the front end refitted on DS1 without its first k s (from<k>s) or without
        record 201 (no201), on the final split's saved states."""
        job = f"refit/{row}/{config.frontEndTag(frontEnd)}/{variant}"
        training = f"DS1-{variant}"
        configurations = config.configurationsAt(self.configurationsOf(row, "final"), frontEnd)
        for seed in self.seedsOf(row):
            if row == "A1":
                normalisedDS1, normalisedDS2, _ = self.normalised(frontEnd[0], frontEnd[1], "final")
                featuresDS1 = self.encoderCounts(normalisedDS1, frontEnd, "final", "DS1")
                featuresDS2 = self.encoderCounts(normalisedDS2, frontEnd, "final", "DS2")
            else:
                featuresDS1, featuresDS2 = (
                    numpy.load(self.statePath(row, frontEnd, seed, setName), mmap_mode = "r")
                    for setName in ("DS1", "DS2")
                )
            self.submitFits(job, row, frontEnd, seed, training, configurations, featuresDS1, featuresDS2)
        self.context.fitPool.close(
            job,
            lambda: ((True, "") if self.fitsDone(row, configurations, training) else (False, "missing fits"))
        )

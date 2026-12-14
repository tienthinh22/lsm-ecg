"""Done markers and fits on disk. The bookeper

A job is done when its marker done/<job>.json exists; the marker is written last, after every file the job makes,
so a half-finished job is never taken as done and a restarted session redoes only what is missing.

This one writes the files for the fit, while the jobs do it themselves"""
import os

import numpy

from lsm_ecg.environment import environment
from lsm_ecg.jobs import scheduling
from lsm_ecg.readout import readout
from lsm_ecg import utilities


class ResultStore:
    """The output folder of one session."""

    def __init__(self, context):
        """
            Create the output folders when the session start
            done: job markers whether it is finished
            fits: readout results
            liquids: saved liquids
            states: liquid outputs
            picks: whatever wins in those that searches (2 if it cant tie break between the two ways of evaluation)
            export: results
            claims: process writes files in here to say that it is claiming the job, if something fails, it adds to claims/failed and the session cant run it again
            crossvalidation: save the liquid states to run the fits of the cv
        """
        self.context, self.settings = context, context.settings
        for directory in ("done", "fits", "liquids", "states", "checks", "benchmark", "export", "picks", "logs", "claims/failed"):
            os.makedirs(self.settings.path(directory), exist_ok = True)
        self.crossValidationStateDirectory = os.path.join(self.settings.scratchDirectory, "cv_states")
        os.makedirs(self.crossValidationStateDirectory, exist_ok = True)

    def stamp(self):
        """Add infomation about a job marker and fit work, so each job and fit work info will be known, useful for merging maybe"""
        return {
            "results_version": scheduling.RESULTS_VERSION, 
            "session": self.context.tag, 
            "share": self.settings.share, 
            "machine": scheduling.HOST, 
            "gpu": self.context.information.get("gpu", str(self.context.device))
        }

    def markerPath(self, jobIdentifier):
        """Return the path to the json that mark a job is finished"""
        return self.settings.path("done", utilities.safeFileName(jobIdentifier) + ".json")

    def isDone(self, jobIdentifier):
        """Check whether the marker is there"""
        return os.path.exists(self.markerPath(jobIdentifier))

    def markDone(self, jobIdentifier, **information):
        """Mark the job as done"""
        environment.saveJSON({"job": jobIdentifier, **self.stamp(), "utc": utilities.utcNow(), **information}, self.markerPath(jobIdentifier))

    @staticmethod
    def fitIdentifier(row, configuration, seed, training):
        """Return the identifier of a fit"""
        return f"{row}__c{int(configuration):02d}__s{'none' if seed is None else int(seed)}__{training}"

    def fitPaths(self, fitIdentifier):
        """Return the path to the files that mark a fit is finished"""
        return self.settings.path("fits", fitIdentifier + ".json"), self.settings.path("fits", fitIdentifier + ".npz")

    def fitDone(self, fitIdentifier):
        """Check whether the marker is there"""
        return os.path.exists(self.fitPaths(fitIdentifier)[0])

    def saveFit(self, fitIdentifier, metadata, evaluationSet, rows, labels, predictions, scores, preparedFeatures = None, classifier = None, seconds = 0.0):
        """Predictions and scores (beat rows of the evaluation set), the readout for the fits on DS1, then the JSON,
        written last: its presence marks the fit done."""
        jsonPath, fitFileContentPath = self.fitPaths(fitIdentifier)
        fitFileContent = dict(
            eval_index = numpy.asarray(rows, numpy.int32), 
            y_true = numpy.asarray(labels, numpy.int8), 
            y_pred = numpy.asarray(predictions, numpy.int8), 
            scores = numpy.asarray(scores, numpy.float32)
        )

        # Only the fits trained on all of DS1 keep the trained readout
        if (preparedFeatures is not None and classifier is not None):
            fitFileContent.update(
                scaler_mean = preparedFeatures.scaler.mean_, 
                scaler_scale = preparedFeatures.scaler.scale_, 
                coef = classifier.coef_, 
                intercept = classifier.intercept_
            )

        environment.saveNPZ(fitFileContentPath, **fitFileContent)
        measures = readout.metrics(labels, predictions)
        environment.saveJSON({
            "fit": fitIdentifier, 
            **metadata, 
            "eval_set": evaluationSet, 
            "n_eval": int(len(rows)), 
            "metrics": measures, 
            "fit_seconds": seconds, 
            **self.stamp()
        }, jsonPath)
        return measures
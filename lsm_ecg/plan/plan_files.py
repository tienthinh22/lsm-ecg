"""Where the work plan keeps its files: the paths of every liquid, state, statistic, calibration and pick file, and
reading and writing the files a job needs."""
import os
import pickle

from lsm_ecg.config import config
from lsm_ecg.environment import environment


class PlanFiles:
    """The file layout of the output folder, as the work plan uses it.

    One part of WorkPlan (plan/work_plan.py), kept apart so the layout reads in one place. Every path is built from
    the row, front end, split and seed, so two processes or two machines that run the same job agree on its files.

        liquids/<row>/<front end>/<split>__s<seed>.pkl     a saved liquid (M1 and Q1: s<seed>.pkl, for every split)
        liquids/<row>/<front end>/s<seed>_stats.json        firing statistics of the final split
        liquids/<row>/<front end>/s<seed>_activity.npz      each beat's total spike count (streaming rows)
        liquids/maass_calibration__<front end>.json         Maass's input size and gain for a front end
        states/<row>__<front end>__s<seed>__<set>.npy       window counts of the final split, DS1 and DS2
        <scratch>/cv_states/<row>__<front end>__s<seed>__<split>.npy   window counts of a CV split (deleted once fitted)
        picks/<row>.json                                    the row's two picks

    Contract:
        Requires: the composite sets self.settings (derived Settings) and self.context (its resultStore).
        Guarantees: a path depends only on its arguments and the work folder; saveLiquid never leaves a half-written
            file (it writes a temporary file and renames it).
        Raises: requiredJSON raises FileNotFoundError when the file is missing.
        Thread safety: the paths are pure; saveLiquid may be called from one thread per path at a time."""

    def path(self, *parts):
        """Return a path inside the work folder."""
        return self.settings.path(*parts)

    def liquidPath(self, row, frontEnd, split, seed):
        """Return the path of a saved liquid; M1 and Q1 keep one liquid per seed for every split."""
        if row in config.SEED_ONLY_LIQUID_ROWS:
            return self.path("liquids", row, config.frontEndTag(frontEnd), f"s{seed}.pkl")     # one for every split
        return self.path("liquids", row, config.frontEndTag(frontEnd), f"{split}__s{seed}.pkl")

    def statsPath(self, row, frontEnd, seed):
        """Return the path of the firing statistics of a row's liquid on the final split."""
        return self.path("liquids", row, config.frontEndTag(frontEnd), f"s{seed}_stats.json")

    def activityPath(self, row, frontEnd, seed):
        """Return the path of each beat's total spike count (DS1 and DS2) of a streaming row."""
        return self.path("liquids", row, config.frontEndTag(frontEnd), f"s{seed}_activity.npz")

    def statePath(self, row, frontEnd, seed, setName):
        """Return the path of the window counts of a set (DS1 or DS2) on the final split."""
        return self.path("states", f"{row}__{config.frontEndTag(frontEnd)}__s{seed}__{setName}.npy")

    def crossValidationStatePath(self, row, frontEnd, seed, split):
        """Return the path of the window counts of a CV split, in the scratch folder (deleted once fitted)."""
        return os.path.join(
            self.context.resultStore.crossValidationStateDirectory,
            f"{row}__{config.frontEndTag(frontEnd)}__s{seed}__{split}.npy"
        )

    def calibrationPath(self, frontEnd):
        """Return the path of Maass's calibration (input size and gain) for a front end."""
        return self.path("liquids", f"maass_calibration__{config.frontEndTag(frontEnd)}.json")

    def picksPath(self, row):
        """Return the path of a row's picks."""
        return self.path("picks", f"{row}.json")

    def requiredJSON(self, path):
        """A file a job needs: missing means the job it comes from has not run (or not on this machine)."""
        value = environment.loadJSON(path)
        if (value is None):
            raise FileNotFoundError(f"{path} is needed and missing (has the job that writes it run on this machine?)")
        return value

    def saveLiquid(self, liquid, path):
        """Save a liquid (pickle), unless a liquid is saved there already; written to a temporary file, then renamed."""
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok = True)
            with open(path + ".tmp", "wb") as file:
                pickle.dump(liquid, file, protocol = 4)
            os.replace(path + ".tmp", path)

    @staticmethod
    def loadLiquid(path):
        """Return the liquid saved at path."""
        with open(path, "rb") as file:
            return pickle.load(file)

"""Merge mode (MERGE_DIRECTORIES): the finished results of other machines' output folders copied into this one."""
import os
import shutil

import numpy

from lsm_ecg.environment import environment
from lsm_ecg.jobs import scheduling

MERGE_SKIPPED_FOLDER_SET = {"scratch", "export", "logs", "claims"}


def mergeFrom(context, directories):
    """Copy every finished result of the other machines' folders into this one: what is missing is copied, nothing
    is overwritten; their states only with MERGE_STATES. A file on both sides with different content is a conflict
    (reported, this folder's copy kept): fits must agree in their predictions, picks must be identical."""
    settings = context.settings
    report = {"dirs": [], "conflicts": [], "session": context.tag}
    for mergeDirectory in directories:
        # Only an output folder of this notebook, of the same kind (SMOKE or real) and results version
        mergeDirectory = os.path.abspath(os.path.expanduser(mergeDirectory))
        manifest = environment.loadJSON(os.path.join(mergeDirectory, "manifest.json"))
        if mergeDirectory == settings.workDirectory:
            raise ValueError(f"merge: {mergeDirectory} is WORK_DIRECTORY itself")
        if manifest is None or manifest.get("kind") != "lsm_ecg_rebuild":
            raise FileNotFoundError(f"merge: {mergeDirectory} is not an output folder of this notebook (no manifest.json)")
        if (
            bool(manifest.get("smoke")) != settings.smoke
            or manifest.get("results_version") != scheduling.RESULTS_VERSION
        ):
            raise ValueError(
                f"merge: {mergeDirectory} is a {'SMOKE' if manifest.get('smoke') else 'real'} folder of "
                f"version {manifest.get('results_version')}; this session: {settings.mode}, "
                f"{scheduling.RESULTS_VERSION}"
            )

        # Copy what is missing here; compare fits and picks that are on both sides
        copiedCount = alreadyHereCount = skippedCount = 0
        for root, directoryNames, fileNames in os.walk(mergeDirectory):
            relativeDirectory = os.path.relpath(root, mergeDirectory)
            topFolder = relativeDirectory.split(os.sep)[0]
            if topFolder in MERGE_SKIPPED_FOLDER_SET:
                directoryNames[:] = []
                continue
            for fileName in fileNames:
                if ".tmp" in fileName or fileName == "manifest.json":
                    continue
                source = os.path.join(root, fileName)
                destination = os.path.normpath(os.path.join(settings.workDirectory, relativeDirectory, fileName))
                if topFolder == "states" and not settings.mergeStates:
                    skippedCount += 1
                    continue
                if not os.path.exists(destination):
                    os.makedirs(os.path.dirname(destination), exist_ok = True)
                    shutil.copy2(source, destination + ".tmp")
                    os.replace(destination + ".tmp", destination)
                    copiedCount += 1
                    continue
                alreadyHereCount += 1
                if topFolder == "fits" and fileName.endswith(".npz"):
                    sourceArrays, destinationArrays = numpy.load(source), numpy.load(destination)
                    if not (
                        numpy.array_equal(sourceArrays["eval_index"], destinationArrays["eval_index"])
                        and numpy.array_equal(sourceArrays["y_pred"], destinationArrays["y_pred"])
                    ):
                        report["conflicts"].append(f"fits/{fileName}: different predictions (kept this folder's)")
                elif topFolder == "picks":
                    withoutSession = lambda picks: {
                        key: value for key,
                        value in (picks or {}).items() if key not in ("session", "utc")
                    }
                    if withoutSession(environment.loadJSON(source)) != withoutSession(environment.loadJSON(destination)):
                        report["conflicts"].append(f"picks/{fileName}: different picks (kept this folder's)")
        report["dirs"].append(
            {
                "dir": mergeDirectory,
                "files_copied": copiedCount,
                "files_already_here": alreadyHereCount,
                "states_left_there": skippedCount
            }
        )
        environment.log(
            f"merge: {mergeDirectory}: {copiedCount} files copied, {alreadyHereCount} already here"
            + (f", {skippedCount} state files left there" if skippedCount else "")
        )

    # The conflicts, logged and saved with the report
    for conflict in report["conflicts"]:
        environment.log(f"merge: CONFLICT {conflict}")
    environment.saveJSON(report, settings.path("export", f"merge_{context.tag}.json"))
    return report

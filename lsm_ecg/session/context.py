"""What every part of a session shares."""
import gc
import glob
import os

import torch

from lsm_ecg.config import config
from lsm_ecg.data.heartbeat_data import HeartbeatData
from lsm_ecg.environment import environment
from lsm_ecg.environment.authors_code import AuthorsCode
from lsm_ecg.jobs import scheduling
from lsm_ecg.jobs.claims import Claims
from lsm_ecg.jobs.fit_pool import FitPool
from lsm_ecg.jobs.result_store import ResultStore
from lsm_ecg.plan.work_plan import WorkPlan


class Context:
    """What every part of a session shares: settings, device, the authors' code, the data, the output folder, the
    fit pool, the claims, the timings and the work plan.

    Use it as the one object handed to every part: session.run makes it once per process (each GPU worker makes its
    own).

    Contract:
        Requires: derived Settings.
        Guarantees: construction starts the log, makes PyTorch deterministic, reads the data, and refuses an output
            folder that holds results of the other mode (SMOKE or real) or of another RESULTS_VERSION.
        Raises: RuntimeError for such a folder.
        Thread safety: its parts say their own; its fields are not reassigned after construction."""

    def __init__(self, settings):
        """Set up the session in this order: log, determinism, device, authors' code, output folder and manifest,
        data, claims, fit pool, work plan."""
        self.settings, self.tag = settings, environment.sessionTag()
        os.makedirs(settings.workDirectory, exist_ok = True)
        environment.startLog(settings, self.tag)
        environment.makeDeterministic()
        if settings.workerIndex:          # a worker's part of the machine's cores (no oversubscription)
            torch.set_num_threads(max(1, (os.cpu_count() or 1) // max(1, settings.workerCount)))
        self.device = environment.device()
        self.information = environment.machineInformation(self.device)
        self.authorsCode = AuthorsCode(
            os.environ.get("LSM_AUTHORS_REPOSITORY") or os.path.join(settings.scratchDirectory, "authors_repo")
        )
        self.resultStore = ResultStore(self)
        self.writeManifest()
        self.heartbeatData = HeartbeatData(settings, self.authorsCode, environment.log)
        self.claims = Claims(self)
        self.fitPool = FitPool(self.resultStore, settings.fitThreadCount, self.claims.release)
        self.timings = {}
        self.workPlan = WorkPlan(self)

    def writeManifest(self):
        """Check the output folder's manifest.json (mode and RESULTS_VERSION), and add this session to it (main
        process only)."""
        path = self.settings.path("manifest.json")
        manifest = environment.loadJSON(path)
        if manifest is not None and (
            bool(manifest.get("smoke")) != self.settings.smoke
            or manifest.get("results_version") != scheduling.RESULTS_VERSION
        ):
            raise RuntimeError(
                f"{self.settings.workDirectory} holds {'SMOKE' if manifest.get('smoke') else 'real'} "
                f"results of version {manifest.get('results_version')}; this session is "
                f"{self.settings.mode}, {scheduling.RESULTS_VERSION}. Use another WORK_DIRECTORY."
            )
        manifest = manifest or {
            "kind": "lsm_ecg_rebuild",
            "smoke": self.settings.smoke,
            "results_version": scheduling.RESULTS_VERSION,
            "sessions": []
        }
        if not self.settings.workerIndex:
            manifest["sessions"].append(
                {
                    "session": self.tag,
                    "mode": self.settings.mode,
                    "share": self.settings.share,
                    "merge_dirs": list(self.settings.mergeDirectories),
                    "device": self.information.get("gpu", str(self.device))
                }
            )
            environment.saveJSON(manifest, path)

    def streamingSwitches(self, row, filterName):
        """(stack the seeds, (pieces, warm-up s)) for a row on this machine: STACK_SEEDS / CHUNK_RECORDS, or with
        "AUTO" the benchmark's choice on this GPU model (where its equality checks passed); the paper's liquid never
        chunks."""
        kind = "maass" if row in config.MAASS_ROWS else "paper"
        choice = None
        for path in sorted(glob.glob(self.settings.path("benchmark", "benchmark_*.json"))):
            benchmarkResults = environment.loadJSON(path) or {}
            if benchmarkResults.get("device") == self.information.get(
                "gpu",
                str(self.device)
            ) and "choice" in benchmarkResults:
                choice = benchmarkResults["choice"]
        stackSeeds = bool(choice["stack"].get(kind)) if (self.settings.stackSeeds == "AUTO" and choice) else (
            False if self.settings.stackSeeds == "AUTO" else bool(self.settings.stackSeeds)
        )
        chunkRecords = bool(choice["chunks"].get(kind)) if (self.settings.chunkRecords == "AUTO" and choice) else (
            False if self.settings.chunkRecords == "AUTO" else bool(self.settings.chunkRecords)
        )
        chunkRecords = chunkRecords and kind == "maass"
        return stackSeeds, ((self.settings.chunkPieceCount, self.settings.chunkWarmupSeconds) if chunkRecords else (1, 0.0))

    def freeMemory(self):
        """Collect garbage and give the GPU's cached memory back."""
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

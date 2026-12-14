"""Claims: several processes on one output folder. Before a process starts a job it claims it (claims/<job>.json):
no two processes run one job."""
import contextlib
import fcntl
import glob
import os
import threading
import time

from lsm_ecg.environment import environment
from lsm_ecg.jobs import scheduling
from lsm_ecg import utilities


class Claims:
    """The claims of one process on the jobs of a shared output folder.

    A process claims a job before starting it and releases it once the job's marker is written (or it failed). A
    claim whose process is gone (same machine), or not renewed for 15 min (renewed every minute), is stale. A job is
    held by at most one process at a time, this one included: claiming a job this process already holds says no.

    Use it in the job loop: claim(job) before running it, release(job) once it is finished, releaseAll() at the end;
    others() lists the jobs other processes hold.

    Contract:
        Requires: one Claims per process; every process on the folder uses the claims.
        Guarantees: claim() is atomic across processes on one machine (a file lock) and across machines as far as
            the shared folder's file system is; a released or stale claim never blocks a job.
        Thread safety: every method may be called from any thread (the fit pool releases from its threads)."""

    def __init__(self, context):
        """No claims yet; the renewing thread starts with the first claim."""
        self.context, self.directory = context, context.settings.path("claims")
        self.claimPathOfJob, self.lock, self.heartbeatThread = {}, threading.RLock(), None

    @contextlib.contextmanager
    def locked(self):
        """Hold this process's lock and the folder's file lock (claims/.lock) together."""
        with self.lock:
            with open(os.path.join(self.directory, ".lock"), "a") as file:
                fcntl.flock(file, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(file, fcntl.LOCK_UN)

    def path(self, job):
        """The job's claim file."""
        return os.path.join(self.directory, utilities.safeFileName(job) + ".json")

    @staticmethod
    def holder(path):
        """The claim in the file, or None when there is none or it is stale (too old, or its process is gone)."""
        try:
            age = time.time() - os.path.getmtime(path)
        except OSError:
            return None
        claim = environment.loadJSON(path)
        if not isinstance(claim, dict) or age > scheduling.CLAIM_STALE_SECONDS:
            return None
        if claim.get("host") == scheduling.HOST:
            try:
                os.kill(int(claim.get("pid", 0)), 0)
            except ProcessLookupError:
                return None
            except (PermissionError, OverflowError, ValueError):
                pass
        return claim

    def claim(self, job):
        """True: this process now holds the job. False: a process holds it already (this one included)."""
        with self.locked():
            if (job in self.claimPathOfJob):
                return False
            holder = self.holder(self.path(job))
            if holder is not None and not (holder.get("host") == scheduling.HOST and holder.get("pid") == os.getpid()):
                return False
            environment.saveJSON(
                {
                    "job": job,
                    "host": scheduling.HOST,
                    "pid": os.getpid(),
                    "worker": self.context.settings.workerIndex,
                    "session": self.context.tag,
                    "utc": utilities.utcNow()
                },
                self.path(job)
            )
            self.claimPathOfJob[job] = self.path(job)
            if (self.heartbeatThread is None):
                self.heartbeatThread = threading.Thread(target = self.renewClaims, daemon = True, name = "claims")
                self.heartbeatThread.start()
        return True

    def renewClaims(self):
        """Every minute, the claims this process holds are touched (a claim not touched for 15 min is stale)."""
        while True:
            time.sleep(60)
            with self.lock:
                paths = list(self.claimPathOfJob.values())
            for path in paths:
                with contextlib.suppress(OSError):
                    os.utime(path)

    def release(self, job):
        """Remove the job's claim file, if this process holds it."""
        with self.locked():
            path = self.claimPathOfJob.pop(job, None)
            claim = environment.loadJSON(path) if path else None
            if isinstance(claim, dict) and claim.get("pid") == os.getpid() and claim.get("host") == scheduling.HOST:
                with contextlib.suppress(OSError):
                    os.remove(path)

    def releaseAll(self):
        """Release every job this process holds."""
        with self.lock:
            jobs = list(self.claimPathOfJob)
        for job in jobs:
            self.release(job)

    def others(self):
        """The jobs that other processes hold now (claims that are not stale)."""
        otherJobs = []
        with self.locked():
            for path in glob.glob(os.path.join(self.directory, "*.json")):
                claim = self.holder(path)
                if claim is not None and not (claim.get("pid") == os.getpid() and claim.get("host") == scheduling.HOST):
                    otherJobs.append(claim.get("job"))
        return otherJobs

"""The CPU fit pool, alongside the GPU."""
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from lsm_ecg.environment import environment
from lsm_ecg.jobs import scheduling


class FitPool:
    """Fit tasks side by side on the CPU, and the bookkeeping that finishes a job.

    A job has two parts: its run part (job.run(), in the job loop) and its fits (tasks here, on CPU threads). It is
    finished once its run part has ended (close, or runFailed) and its last fit has ended: then its check runs, its
    marker is written (or its failure noted), and its claim is released. A failed fit or check leaves it unfinished
    (the next session retries it).

    Use it from the job loop: markStarted(job), then submit(job, task) for each fit, then close(job, check) or
    runFailed(job, reason); wait() and waitAny() hold the loop back while the CPU is busy.

    Contract:
        Requires: one FitPool per process (Context makes it); jobs are named by their identifiers.
        Guarantees: a job's marker is written only after its run part and all its fits have ended and its check
            passed; its claim is released in every case. The pool knows only its own process's jobs: other
            processes are kept off them by the claims.
        Thread safety: every method may be called from any thread."""

    def __init__(self, resultStore, threadCount, release):
        """threadCount CPU threads; release(job) gives a finished job's claim back."""
        self.resultStore, self.release = resultStore, release
        self.executor = ThreadPoolExecutor(max(1, threadCount), thread_name_prefix = "fit")
        self.lock = threading.RLock()
        self.startedJobSet = set()              # jobs whose run part has started here and which are not finished yet
        self.openTasksOfJob = dict()            # how many fits of each job are queued or running
        self.waitingForFitsJobSet = set()       # jobs whose run part has ended but whose fits have not all ended yet;
                                                # a job leaves once the whole job is finished
        self.failureOfJob = dict()              # why a job failed in this process (kept: the job is not retried here)
        self.checkOfJob = dict()                # the completeness check each job runs before its marker
        self.informationOfJob = dict()          # extra fields for each job's marker
        self.finishedCount = 0                  # fits ended so far (waitAny watches it)

    def markStarted(self, job):
        """The job loop is about to run the job's run part."""
        with self.lock:
            self.startedJobSet.add(job)

    def submit(self, job, task, after = None):
        """Queue one fit task of the job; after() runs once the task has succeeded."""
        with self.lock:
            self.openTasksOfJob[job] = self.openTasksOfJob.get(job, 0) + 1

        def runTask():
            """Run the task (and after), note a failure, and finish the job if this was its last fit."""
            try:
                task()
                if (after is not None):
                    after()
            except Exception as exception:              # noqa: BLE001
                environment.log(
                    f"FIT FAILED in {job}: {exception.__class__.__name__}: {exception}\n{traceback.format_exc()}"
                )
                with self.lock:
                    self.failureOfJob[job] = f"{exception.__class__.__name__}: {exception}"
            finally:
                with self.lock:
                    self.openTasksOfJob[job] -= 1
                    self.finishedCount += 1
                    self.finish(job)
        self.executor.submit(runTask)

    def close(self, job, check = None, **information):
        """The job's run part has ended: once its fits have ended (and check() passes), the job is done."""
        with self.lock:
            self.waitingForFitsJobSet.add(job)
            if (check is not None):
                self.checkOfJob[job] = check
            self.informationOfJob.setdefault(job, dict()).update(information)
            self.finish(job)

    def runFailed(self, job, reason):
        """The job's run part raised: the job fails, and is closed so that its claim is released once the fits it
        already queued have ended."""
        with self.lock:
            self.failureOfJob[job] = reason
            self.close(job)

    def finish(self, job):
        """Once the job's run part has ended and its last fit has ended: the check, then the marker or the failure.
        The claim is released and the job leaves the pool's sets whatever happens. Does nothing before that."""
        with self.lock:
            if (job not in self.waitingForFitsJobSet or self.openTasksOfJob.get(job, 0)):
                return
            try:
                if (job not in self.failureOfJob and not self.resultStore.isDone(job)):
                    complete, reason = self.checkOfJob[job]() if job in self.checkOfJob else (True, "")
                    if (complete):
                        self.resultStore.markDone(job, **self.informationOfJob.get(job, dict()))
                    else:
                        self.failureOfJob[job] = reason
                        environment.log(f"JOB {job} not complete: {reason}")
            except Exception as exception:              # noqa: BLE001
                environment.log(
                    f"FINISHING {job} FAILED: {exception.__class__.__name__}: {exception}\n{traceback.format_exc()}"
                )
                self.failureOfJob[job] = f"while finishing: {exception.__class__.__name__}: {exception}"
            try:
                if (job in self.failureOfJob):
                    scheduling.noteFailed(self.resultStore, job, self.failureOfJob[job])
            finally:
                self.release(job)
                self.startedJobSet.discard(job)
                self.waitingForFitsJobSet.discard(job)
                self.checkOfJob.pop(job, None)
                self.informationOfJob.pop(job, None)

    def pending(self):
        """How many fits of this process are queued or running."""
        with self.lock:
            return sum(self.openTasksOfJob.values())

    def busy(self, job):
        """Whether this process is working on the job: its run part has started, it has fits queued or running, or it
        waits for them, and it is not finished."""
        with self.lock:
            return (
                job in self.startedJobSet or self.openTasksOfJob.get(job, 0) > 0 or job in self.waitingForFitsJobSet
            )

    def hasFailed(self, job):
        """Whether the job failed in this process."""
        with self.lock:
            return job in self.failureOfJob

    def wait(self, maximumPending = 0, pollSeconds = 0.5):
        """Until at most maximumPending fits are queued or running."""
        while (self.pending() > max(0, maximumPending)):
            time.sleep(pollSeconds)

    def waitAny(self, timeoutSeconds = 30.0, pollSeconds = 0.5):
        """Until one more fit has ended, none is left, or timeoutSeconds have passed."""
        finishedBefore = self.finishedCount
        startTime = time.time()
        while (self.pending() and self.finishedCount == finishedBefore and time.time() - startTime < timeoutSeconds):
            time.sleep(pollSeconds)

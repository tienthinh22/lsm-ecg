"""Jobs across processes and machines: failures, shares (several machines), the status of the plan, and the job
loop. Merge mode is in merge.py."""
import os
import socket
import time
import traceback

from lsm_ecg.environment import environment
from lsm_ecg import utilities

RESULTS_VERSION = "rebuild-v1"
HOST = socket.gethostname()
CLAIM_STALE_SECONDS = 900


def noteFailed(resultStore, job, reason):
    """A job that failed in this notebook session is not retried by its other processes (the next session does)."""
    environment.saveJSON(
        {
            "job": job,
            "session_root": resultStore.context.tag.split("_w")[0],
            "error": str(reason)[:2000],
            "utc": utilities.utcNow()
        },
        resultStore.settings.path("claims", "failed", utilities.safeFileName(job) + ".json")
    )


def failedThisSession(resultStore, job):
    """Whether the job failed in this notebook session (in any of its processes)."""
    failure = environment.loadJSON(resultStore.settings.path("claims", "failed", utilities.safeFileName(job) + ".json"))
    return isinstance(failure, dict) and failure.get("session_root") == resultStore.context.tag.split("_w")[0]


def longestFirstShares(units, shareCount):
    """units: [(cost, key)]. Largest first, each to the share with the least work so far (ties: the lower share).
    Depends only on the list, so every machine computes the same shares."""
    loadOfShare, shareOfKey = [0.0] * shareCount, {}
    for _, (cost, key) in sorted(enumerate(units), key = lambda indexedUnit: (-indexedUnit[1][0], indexedUnit[0])):
        share = min(range(shareCount), key = lambda candidate: (loadOfShare[candidate], candidate))
        shareOfKey[key] = utilities.shareLabel(share + 1, shareCount)
        loadOfShare[share] += cost
    return shareOfKey


def waitingFor(resultStore, job):
    """What a job still waits for: the jobs it needs that are not done, and the files it needs that are not on this
    machine. Empty: it can run."""
    missing = [need for need in job.needs if not resultStore.isDone(need)]
    missing += [
        f"file {os.path.relpath(path, resultStore.settings.workDirectory)} (on the machine that made it)"
        for path in job.needsFiles if not os.path.exists(path)
    ]
    return missing


def statusTable(resultStore, jobs):
    """Per share: how many jobs there are, done, ready to run and waiting, with a few examples of each."""
    rows = []
    for share in sorted(
        {job.share for job in jobs},
        key = lambda label: (label == "ANY", int(label.split("/")[0]) if "/" in label else 0)
    ):
        shareJobs = [job for job in jobs if job.share == share]
        remaining = [job for job in shareJobs if not resultStore.isDone(job.identifier)]
        waiting = [job for job in remaining if waitingFor(resultStore, job)]
        ready = [job for job in remaining if not waitingFor(resultStore, job)]
        rows.append(
            {
                "share": share,
                "jobs": len(shareJobs),
                "done": len(shareJobs) - len(remaining),
                "ready": len(ready),
                "waiting": len(waiting),
                "ready_examples": [job.identifier for job in ready[:6]],
                "waiting_examples": [f"{job.identifier} <- {waitingFor(resultStore, job)[0]}" for job in waiting[:6]]
            }
        )
    return rows


def runJobs(context, listJobs, only = None, anyShare = False):
    """Every job of this machine's share that can run, in priority order, until none is left; fits run on the CPU
    alongside. A process with nothing to start waits while other processes hold claims (their jobs may unlock more)."""
    settings, resultStore, fitPool, claims = context.settings, context.resultStore, context.fitPool, context.claims
    jobsRun, gpuStop, waitedSeconds = 0, None, 0.0
    parentProcess = int(os.environ.get("LSM_PARENT_PID", "0"))
    while True:
        # A worker stops starting jobs once the notebook that started it is gone
        if settings.workerIndex and parentProcess and os.getppid() != parentProcess:
            environment.log("no new job starts: the notebook that started this worker is gone")
            break

        # The jobs that can run now: this share's (or every share's), not done, not failed, not busy here, not
        # waiting for anything; only CPU jobs once GPU jobs have stopped
        isMine = lambda job: settings.share == "ALL" or job.share in (settings.share, "ANY")
        readyJobs = [
            job for job in listJobs() if job.run is not None and (anyShare or isMine(job))
            and (only is None or only(job)) and not resultStore.isDone(job.identifier)
            and not fitPool.hasFailed(job.identifier) and not fitPool.busy(job.identifier)
            and not waitingFor(resultStore, job) and not failedThisSession(resultStore, job.identifier)
        ]
        if gpuStop:
            readyJobs = [job for job in readyJobs if not job.usesGPU]

        # The first one, by priority, that this process can claim
        chosenJob = None
        for candidate in sorted(readyJobs, key = lambda job: (job.priority, job.identifier)):
            if candidate.usesGPU and not gpuStop:
                gpuStop = whyNoGPUJob(context)
                if gpuStop:
                    environment.log(f"no new GPU job starts: {gpuStop}")
                    continue
            if claims.claim(candidate.identifier):
                if resultStore.isDone(candidate.identifier):
                    claims.release(candidate.identifier)
                    continue
                chosenJob = candidate
                break

        # Nothing to start: wait for this process's fits, or for other processes' jobs; else the loop ends
        if chosenJob is None:
            if fitPool.pending():
                fitPool.waitAny()
                continue
            otherJobs = claims.others()
            if otherJobs:
                if not waitedSeconds:
                    environment.log(f"waiting: {len(otherJobs)} job(s) running in other processes, e.g. {otherJobs[0]}")
                time.sleep(15)
                waitedSeconds += 15
                continue
            break

        # Run the job's run part; its fits finish it in the fit pool
        waitedSeconds = 0.0
        environment.log(f"== job {chosenJob.identifier}")
        startTime = time.time()
        fitPool.markStarted(chosenJob.identifier)
        try:
            chosenJob.run()
            jobsRun += 1
        except Exception as exception:                  # noqa: BLE001
            reason = f"{exception.__class__.__name__}: {exception}"
            environment.log(f"JOB FAILED {chosenJob.identifier}: {reason}\n{traceback.format_exc()}")
            fitPool.runFailed(chosenJob.identifier, reason)   # notes the failure and releases the claim once its fits end
        context.timings.setdefault("jobs", []).append(
            {"job": chosenJob.identifier, "seconds": time.time() - startTime, "worker": settings.workerIndex}
        )
        context.freeMemory()
    fitPool.wait(0)
    return jobsRun


def whyNoGPUJob(context):
    """Why no new GPU job may start (None: it may): the session's time budget or the folder's size limit."""
    if time.time() - environment.SESSION_START > context.settings.sessionBudgetHour * 3600:
        return f"session budget of {context.settings.sessionBudgetHour} h reached"
    gigabytes = sum(
        os.path.getsize(os.path.join(root, fileName)) for root,
        _,
        fileNames in os.walk(context.settings.workDirectory) for fileName in fileNames
        if os.path.exists(os.path.join(root, fileName))
    ) / 1e9
    if gigabytes > context.settings.diskLimitGB:
        return (
            f"WORK_DIRECTORY holds {gigabytes:.1f} GB, more than DISK_LIMIT_GB = " f"{context.settings.diskLimitGB}"
        )
    return None

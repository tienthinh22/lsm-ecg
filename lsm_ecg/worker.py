"""A GPU worker: python -m lsm_ecg.worker <settings.json>. Started by the notebook, one per GPU; runs jobs of this
machine's share until none is left (the notebook waits for it, then exports)."""
import json
import sys

from lsm_ecg.checks import checks
from lsm_ecg.config.settings import Settings
from lsm_ecg.environment import environment
from lsm_ecg.jobs import scheduling
from lsm_ecg.session import session
from lsm_ecg.session.context import Context


def main(settingsPath):
    """Run this worker: its fast-path check, then jobs of the share until none is left, then its timings; its claims
    are released however it ends."""
    settings = Settings.fromConstants(json.load(open(settingsPath)))
    context = Context(settings)
    environment.log(
        f"worker {settings.workerIndex} of {settings.workerCount}: {context.information.get('gpu', 'CPU')}, "
        f"share {settings.share}, {settings.fitThreadCount} fit threads"
    )
    try:
        checks.fastPath(context)
        jobsRun = scheduling.runJobs(context, context.workPlan.jobs)
        session.saveTimings(context)
        environment.log(f"worker {settings.workerIndex}: {jobsRun} jobs run")
    finally:
        context.claims.releaseAll()


if __name__ == "__main__":
    main(sys.argv[1])

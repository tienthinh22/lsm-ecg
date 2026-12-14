"""One worker process per GPU, and their output relayed to the notebook."""
import os
import subprocess
import sys
import threading
import time

from lsm_ecg.environment import environment


def runWorkers(context, gpuIndices):
    """One worker process per GPU (python -m lsm_ecg.worker), sharing WORK_DIRECTORY; their output shows here,
    prefixed [w1], [w2], ..., and in logs/. Interrupting stops them (their unfinished jobs are redone next session)."""
    # The settings for the workers, and the folder the package is in
    settings = context.settings
    settingsPath = os.path.join(settings.scratchDirectory, "workers", f"settings_{context.tag}.json")
    environment.saveJSON(settings.constants, settingsPath)
    codeDirectory = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    visibleDevices = [
        device.strip() for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if device.strip()
    ]

    # Start one worker per GPU, each seeing only its GPU, its output into its log and relayed here
    workers = []
    for i, gpu in enumerate(gpuIndices, 1):
        logPath = settings.path("logs", f"session_{context.tag}_w{i}.log")
        workerEnvironment = {
            **os.environ,
            "LSM_WORKER_INDEX": str(i),
            "LSM_WORKER_COUNT": str(len(gpuIndices)),
            "LSM_SESSION": context.tag,
            "LSM_PARENT_PID": str(os.getpid()),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": codeDirectory + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else (visibleDevices[gpu] if visibleDevices else str(gpu))
        }
        with open(logPath, "a") as logFile:
            process = subprocess.Popen(
                [sys.executable, "-m", "lsm_ecg.worker", settingsPath],
                env = workerEnvironment,
                stdout = logFile,
                stderr = subprocess.STDOUT,
                stdin = subprocess.DEVNULL,
                cwd = codeDirectory
            )
        relayThread = threading.Thread(target = relayOutput, args = (i, logPath, process), daemon = True)
        relayThread.start()
        workers.append((i, gpu, process, relayThread, logPath))
        environment.log(f"worker {i}: GPU {gpu}, pid {process.pid}, log {logPath}")

    # Wait for them all; interrupting stops them
    try:
        while any(process.poll() is None for _, _, process, _, _ in workers):
            time.sleep(2)
    except BaseException:
        environment.log("stopping the workers")
        for _, _, process, _, _ in workers:
            if process.poll() is None:
                process.terminate()
        raise
    for workerIndex, gpu, process, relayThread, logPath in workers:
        relayThread.join(10)
        if process.returncode:
            environment.log(f"WORKER {workerIndex} (GPU {gpu}) ended with exit code {process.returncode}: see {logPath}")
    return {workerIndex: process.returncode for workerIndex, _, process, _, _ in workers}


def relayOutput(workerIndex, path, process):
    """Print the lines a worker adds to its log, prefixed [w<k>], until the worker has ended and its last lines are
    printed."""
    while not os.path.exists(path) and process.poll() is None:
        time.sleep(0.5)
    with open(path, errors = "replace") as file:
        file.seek(0, 2)
        unfinishedLine = ""
        while True:
            chunk = file.read()
            if chunk:
                unfinishedLine += chunk
                *lines, unfinishedLine = unfinishedLine.split("\n")
                for line in lines:
                    print(f"[w{workerIndex}] {line}", flush = True)
            elif process.poll() is not None:
                for line in (unfinishedLine + file.read()).split("\n"):
                    if line:
                        print(f"[w{workerIndex}] {line}", flush = True)
                return
            else:
                time.sleep(0.5)

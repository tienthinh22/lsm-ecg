"""The machine: device, deterministic settings, versions, the session log, and saving files safely"""
import datetime
import importlib
import json
import os
import platform
import time

import numpy
import torch

SESSION_START = time.time()
LOG_FILE = {"path": None}


def log(message):
    """Write the message to the log file. Set log path using startLog with settings"""
    line = f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}] {message}"
    print(line, flush = True)
    if (LOG_FILE["path"]):
        with open(LOG_FILE["path"], "a") as file:
            file.write(line + "\n")


def sessionTag():
    """Each notebook starts its own session. Each worker of a session has its own subtag, just to tell them apart. If one of them fails, the whole session fails"""
    tag = os.environ.get("LSM_SESSION") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    workerIndex = os.environ.get("LSM_WORKER_INDEX", "0")
    return tag + (f"_w{workerIndex}" if workerIndex != "0" else "")


def startLog(settings, tag):
    """Set the log path to a new log file if the worker has not started"""
    os.makedirs(settings.path("logs"), exist_ok = True)
    LOG_FILE["path"] = None if settings.workerIndex else settings.path("logs", f"session_{tag}.log")   # a worker's output is its log


def device():
    """Return the device used for torch. GPU if exists, else CPU"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def makeDeterministic():
    """Same spikes on a rerun on the same machine: deterministic algorithms, no TF32. Boilerplate, has no idea why it works"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only = True)


def machineInformation(device):
    """Get machine and libraries info for logging and checking and benchmarking"""
    information = {
        "python": platform.python_version(), 
        "torch": torch.__version__, 
        "numpy": numpy.__version__, 
        "host": platform.node(), 
        "device": str(device), 
        "cpus": os.cpu_count()
    }
    for moduleName in ("sklearn", "scipy", "pandas", "wfdb", "snntorch", "brian2"):
        try:
            information[moduleName] = importlib.import_module(moduleName).__version__
        except Exception as exception:
            information[moduleName] = f"unavailable ({exception.__class__.__name__})"
    if (device.type == "cuda"):
        properties = torch.cuda.get_device_properties(device)
        information.update(
            gpu = properties.name, 
            gpu_mem_gb = round(properties.total_memory / 1e9, 1), 
            cuda = torch.version.cuda
        )
    return information


def saveJSON(value, path):
    """Written to a temporary file and renamed -> Atomic (kinda)"""
    os.makedirs(os.path.dirname(path), exist_ok = True)
    temporaryPath = path + ".tmp"
    with open(temporaryPath, "w") as file:
        json.dump(value, file, indent = 1, default = jsonDefault)
    os.replace(temporaryPath, path)


def jsonDefault(value):
    """Convert from json to known types if possible, else string"""
    if (isinstance(value, (numpy.integer,))):
        return int(value)
    if (isinstance(value, (numpy.floating,))):
        return float(value)
    if (isinstance(value, numpy.ndarray)):
        return value.tolist()
    if (isinstance(value, (set, frozenset, tuple))):
        return list(value)
    return str(value)


def loadJSON(path, default = None):
    """Open json file if possible"""
    try:
        with open(path) as file:
            return json.load(file)
    except (OSError, ValueError):
        return default


def saveNPZ(path, **arrays):
    """Save compressed multi-array file by numpy"""
    os.makedirs(os.path.dirname(path), exist_ok = True)
    temporaryPath = path + ".tmp.npz"
    numpy.savez_compressed(temporaryPath, **arrays)
    os.replace(temporaryPath, path)


def saveNPY(path, array):
    """Save uncompressed single-array file by numpy -> Indexable"""
    os.makedirs(os.path.dirname(path), exist_ok = True)
    numpy.save(path + ".tmp.npy", array)
    os.replace(path + ".tmp.npy", path)


def writeText(path, text):
    """Write to a temp file"""
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path + ".tmp", "w") as file:
        file.write(text)
    os.replace(path + ".tmp", path)
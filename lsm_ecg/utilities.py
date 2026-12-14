"""Random functions"""
import zlib
import numpy
import torch
import math
import datetime


def seedOf(*key) -> int:
    """Return a machine-independent fixed seed from a key."""
    return zlib.crc32(repr(key).encode()) & 0x7FFFFFFF


def asTensor(array, device, dataType):
    """Arrays to tensors on the simulator's device."""
    return torch.as_tensor(numpy.asarray(array), device = device, dtype = dataType)


def roundHalfUp(value):
    """Round floats like how it should be. .5 -> 1 instead of 0 like round()"""
    return int(math.floor(value + 0.5))


def safeFileName(jobIdentifier):
    """Since jobs' names have slash, they will be replaced when saved as a file"""
    return jobIdentifier.replace("/", "__")


def utcNow():
    """Return the current second in ISO format"""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec = "seconds")


def shareLabel(shareIndex, shareCount):
    """Return share label string (e.g. \"k/N\" or \"ALL\")"""
    return "ALL" if shareCount == 1 else f"{shareIndex}/{shareCount}"
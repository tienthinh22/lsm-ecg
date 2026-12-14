"""The settings of one session: the notebook's constants, checked, with everything derived from them."""
import dataclasses
import os
import re

from lsm_ecg.config import config
from lsm_ecg.environment import environment


@dataclasses.dataclass
class Settings:
    """One session's settings: the notebook's constants and what follows from them.

    Each field before "derived" is set by the notebook constant of its upper-case name (STREAM_BLOCK_STEPS sets
    streamBlockSteps); the fields after it are derived from those by derive(): the share, the seeds, the CV splits,
    and SMOKE's smaller sizes. The paths of the session's files all come from path().

    Use it as: Settings.fromConstants(globals()) in a notebook, or Settings(inputDirectory = ..., workDirectory =
    ..., ...).derive() in a test.

    Contract:
        Requires: derive() is applied exactly once before the derived fields or path() are used.
        Guarantees: derive() checks every setting and raises ValueError naming the constant and what it may be; it
            returns a new object and leaves this one as it was. A SMOKE session's work folder ends in "_smoke", so
            it never mixes with real results. A GPU worker gets its part of the machine's fit threads.
        Raises: ValueError from derive() on a bad setting, or from path() before derive()."""
    inputDirectory: str
    workDirectory: str
    scratchDirectory: str = None
    mode: str = "SMOKE"
    selfTest: bool = True
    share: str = "ALL"
    gpu: object = "ALL"                 # "ALL", a list of GPU numbers (or "cpu"), or "CPUn": n workers on the CPU
    mergeDirectories: list = dataclasses.field(default_factory = list)
    mergeStates: bool = False
    sessionBudgetHour: float = 240.0
    diskLimitGB: float = 250.0
    liquidRandomSeeds: tuple = config.LIQUID_SEEDS
    streamConfigurations: tuple = config.STREAM_CONFIGURATIONS
    dropSeconds: float = 30.0
    otherCutoffs: tuple = (10.0, 20.0, 60.0)
    stackSeeds: object = "AUTO"
    chunkRecords: object = "AUTO"
    chunkPieceCount: int = 5
    chunkWarmupSeconds: float = 60.0
    streamBlockSteps: int = 8192
    fitThreadCount: int = 12
    maxPendingFitCount: int = 40
    simulationBatchCount: int = 2000
    smokeSeconds: float = 120.0
    smokePerBeatConfigurations: tuple = (1, 10, 11, 12, 17, 23, 24)
    benchmarkSeconds: float = 300.0
    # derived
    smoke: bool = False
    shareIndex: int = 1
    shareCount: int = 1
    seeds: tuple = config.LIQUID_SEEDS
    perBeatConfigurations: tuple = tuple(config.CONFIGURATIONS)
    crossValidationSplits: tuple = ()
    subSteps: int = config.SUB_STEPS
    calibrationBeats: int = config.CALIBRATION_BEATS
    generalisationCopies: int = config.GENERALISATION_COPIES
    coarseGains: tuple = config.COARSE_GAINS
    fineGainSteps: int = config.FINE_GAIN_STEPS
    memoryTestSizes: tuple = (config.MEMORY_TEST["trainingInputs"], config.MEMORY_TEST["testInputs"])
    forgettingTime: dict = dataclasses.field(default_factory = lambda: dict(config.FORGETTING_TIME))
    workerIndex: int = 0
    workerCount: int = 1
    constants: dict = dataclasses.field(default_factory = dict)   # the constants as given (a GPU worker derives its settings from them)
    isDerived: bool = False                                     # derive() has been applied

    DERIVED_FIELD_SET = frozenset(
        {
            "smoke",
            "shareIndex",
            "shareCount",
            "seeds",
            "perBeatConfigurations",
            "crossValidationSplits",
            "subSteps",
            "calibrationBeats",
            "generalisationCopies",
            "coarseGains",
            "fineGainSteps",
            "memoryTestSizes",
            "forgettingTime",
            "workerIndex",
            "workerCount",
            "constants",
            "isDerived"
        }
    )

    @classmethod
    def fromConstants(cls, namespace):
        """From the notebook's namespace: every setting whose upper-case name is defined there. Upper-case names that
        are no setting are reported (a misspelt or renamed setting would otherwise be silently ignored)."""
        settingNameOfField = {
            fieldName: config.upperCaseOf(fieldName) for fieldName in cls.__dataclass_fields__
            if fieldName not in cls.DERIVED_FIELD_SET
        }
        valueOfField = {
            fieldName: namespace[settingName] for fieldName,
            settingName in settingNameOfField.items() if settingName in namespace
        }
        unknownNames = sorted(
            name for name in namespace if name.isupper() and name not in config.NOTEBOOK_NAME_SET
            and name not in settingNameOfField.values()
        )
        if unknownNames:
            environment.log(f"WARNING: not settings, ignored: {', '.join(unknownNames)}")
        constants = {settingNameOfField[fieldName]: value for fieldName, value in valueOfField.items()}
        return cls(**valueOfField, constants = constants).derive()

    def derive(self):
        """Check the settings and return a copy with the derived fields set (see the class)."""
        # Check every setting against what it may be
        if (self.isDerived):
            raise ValueError("these settings are derived already (derive() would add a second _smoke, ...)")
        if self.mode not in ("SMOKE", "BENCHMARK", "FULL"):
            raise ValueError(f"MODE = {self.mode!r}: 'SMOKE', 'BENCHMARK' or 'FULL'")
        match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(self.share)) if self.share != "ALL" else None
        if self.share != "ALL" and not (match and 1 <= int(match.group(1)) <= int(match.group(2))):
            raise ValueError(f"SHARE = {self.share!r}: 'ALL', or 'k/N' with 1 <= k <= N (e.g. '2/3')")
        shareIndex, shareCount = (int(match.group(1)), int(match.group(2))) if match else (1, 1)
        if not (
            self.gpu == "ALL" or re.fullmatch(r"CPU[1-9]\d*", str(self.gpu))
            or (
                isinstance(self.gpu, (list, tuple)) and self.gpu
                and all(isinstance(gpu, int) and gpu >= 0 or gpu == "cpu" for gpu in self.gpu)
            )
        ):
            raise ValueError(f"GPU = {self.gpu!r}: 'ALL', a list of GPU numbers (e.g. [0, 1]), or 'CPUn' (e.g. 'CPU4')")
        for name, value in (("STACK_SEEDS", self.stackSeeds), ("CHUNK_RECORDS", self.chunkRecords)):
            if value not in ("AUTO", True, False):
                raise ValueError(f"{name} = {value!r}: 'AUTO', True or False")
        for configuration in self.streamConfigurations:
            if configuration not in config.STREAM_CONFIGURATIONS:
                raise ValueError(f"configuration {configuration} cannot stream (Table 3.4: {config.STREAM_CONFIGURATIONS})")

        # The folders: SMOKE's work folder (and scratch folder, when set) get "_smoke"
        smoke = self.mode == "SMOKE"
        workDirectory = os.path.abspath(os.path.expanduser(self.workDirectory))
        if smoke:                          # SMOKE never mixes with real results
            workDirectory = workDirectory.rstrip("/") + "_smoke"
        scratchDirectory = (
            os.path.abspath(os.path.expanduser(self.scratchDirectory)) if self.scratchDirectory
            else os.path.join(workDirectory, "scratch")
        )
        if smoke and self.scratchDirectory:
            scratchDirectory += "_smoke"

        # The derived fields; SMOKE runs every part on a coarse grid with few beats
        workerIndex = int(os.environ.get("LSM_WORKER_INDEX", "0"))
        workerCount = int(os.environ.get("LSM_WORKER_COUNT", "1"))
        derived = dataclasses.replace(
            self,
            inputDirectory = os.path.abspath(os.path.expanduser(self.inputDirectory)),
            workDirectory = workDirectory,
            scratchDirectory = scratchDirectory,
            smoke = smoke,
            share = ("ALL" if shareCount == 1 else f"{shareIndex}/{shareCount}"),
            shareIndex = shareIndex,
            shareCount = shareCount,
            workerIndex = workerIndex,
            workerCount = workerCount,
            isDerived = True,
            seeds = tuple(self.liquidRandomSeeds[:2]) if smoke else tuple(self.liquidRandomSeeds),
            perBeatConfigurations = tuple(sorted(set(self.smokePerBeatConfigurations) | set(self.streamConfigurations)))
            if smoke else tuple(config.CONFIGURATIONS),
            crossValidationSplits = tuple(
                (repeat, fold) for repeat in (1, 2, 3) for fold in range(1, config.CROSS_VALIDATION_FOLDS + 1)
            )
            if not smoke else ((1, 1), (1, 2), (1, 3))
        )
        if smoke:                          # SMOKE: everything runs, on a coarse grid with few beats (meaningless numbers)
            derived = dataclasses.replace(
                derived,
                subSteps = 4,
                calibrationBeats = 24,
                generalisationCopies = 6,
                coarseGains = (0.0, 0.3, 1.0, 10.0, 100.0),
                fineGainSteps = 1,
                memoryTestSizes = (40, 20)
            )
        if workerIndex:                    # a GPU worker: its part of the machine's CPU
            derived = dataclasses.replace(
                derived,
                fitThreadCount = max(1, round(self.fitThreadCount / workerCount)),
                maxPendingFitCount = max(4, round(self.maxPendingFitCount / workerCount))
            )
        return derived

    @property
    def shareTag(self):
        """The share as a file-name part: ALL, or k of N as "kofN"."""
        return "ALL" if self.share == "ALL" else f"{self.shareIndex}of{self.shareCount}"

    @property
    def workerTag(self):
        """The share tag, and "_w<k>" for GPU worker k."""
        return self.shareTag + (f"_w{self.workerIndex}" if self.workerIndex else "")

    @property
    def splitNames(self):
        """The splits' names: "final" (DS1 -> DS2), then the CV splits cv-r<repeat>f<fold>."""
        return ["final"] + [f"cv-r{repeat}f{fold}" for repeat, fold in self.crossValidationSplits]

    def path(self, *parts):
        """Return a path inside the work folder (the settings must be derived)."""
        if (not self.isDerived):
            raise ValueError("Settings.path() before derive(): the work folder is not final yet")
        return os.path.join(self.workDirectory, *parts)

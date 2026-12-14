"""The fixed numbers of the method, each with the thesis section it comes from, and the helpers that read them."""
import re

# The data (3.2, 3.3)
SAMPLING_RATE = 360                        # samples per second (3.2)
DS1 = (
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230"
)
DS2 = (
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234"
)
CLASS_OF_SYMBOL = {
    **{symbol: 0 for symbol in "NLRej"},
    **{symbol: 1 for symbol in "AaJS"},
    **{symbol: 2 for symbol in "VE"}
}                       # Table 3.1
CLASSES = ("N", "SVEB", "VEB")
HALF_SEGMENT = 288                         # a beat's segment: R - 288 .. R + 288 (3.3)
SEGMENT_LENGTH = 2 * HALF_SEGMENT + 1      # 577 samples
RECORD_201, RECORD_202, RECORD_232 = "201", "202", "232"

# The front end and the 24 configurations (3.3)
FILTERS = ("morph", "median")
NORMALISATIONS = ("standard", "robust")
ENCODINGS = ("rate", "latency", "multi")   # the order of [1]'s numbering
ROBUST_PERCENTILES = (0.1, 99.9)
MULTITHRESHOLD_LEVELS = 200                # multi-threshold levels
RATE_CHANNELS = 64                         # temporal rate population
LATENCY_MAXIMUM_DELAY, LATENCY_CHANNELS = 64, 10   # bounded-delay latency: delay at most 64 steps, 10 channels
INPUT_CHANNELS_OF_ENCODING = {"multi": MULTITHRESHOLD_LEVELS, "rate": RATE_CHANNELS, "latency": LATENCY_CHANNELS}


def numberConfigurations():
    """Configurations 1-24, numbered as in [1]: filter, normalisation, encoding, readout (svm, lr)."""
    configurationOfNumber, number = {}, 1
    for filterName in FILTERS:
        for normalisation in NORMALISATIONS:
            for encoding in ENCODINGS:
                for readout in ("svm", "lr"):
                    configurationOfNumber[number] = (filterName, normalisation, encoding, readout)
                    number += 1
    return configurationOfNumber


CONFIGURATIONS = numberConfigurations()
STREAM_CONFIGURATIONS = tuple(
    number for number,
    configuration in CONFIGURATIONS.items() if configuration[1:3] == ("robust", "multi")
)     # 11, 12, 23, 24 (Table 3.4)

# Feeding the liquid and its state (3.5, 3.6)
PER_BEAT_STEPS = 650                       # per beat: steps simulated from rest
WINDOW_STEPS, WINDOW_COUNT = 20, 32        # 32 windows of 20 steps from the segment's start
WINDOW_SPAN = WINDOW_STEPS * WINDOW_COUNT  # 640

# The liquid of [1] (Table 3.5, 3.4)
PAPER_LIQUID = {
    "dimensions": (7, 7, 7),
    "excitatoryFraction": 0.8,
    "betaExcitatory": 0.95,
    "betaInhibitory": 0.80,
    "threshold": 1.0,
    "lambda": 0.8,
    "connectionScale": {"EE": 0.3, "EI": 0.2, "IE": 0.4, "II": 0.1},
    "meanWeight": {"EE": 0.020, "EI": 0.025, "IE": 0.050, "II": 0.040},
    "inputProbability": 0.1,
    "rho": 0.9
}
TARGET_INPUT = PAPER_LIQUID["rho"] * (1 - PAPER_LIQUID["betaExcitatory"]) * PAPER_LIQUID["threshold"]   # 0.045 (correction 2)
AUTHORS_COMMIT = "02e45c4f3232886aed16a40d77de1f851ef4fcdd"
AUTHORS_REPOSITORY = "https://github.com/Richard97Code/LSM-ECG-Classification.git"

# Maass's liquid (Table 3.5, from [5])
SYNAPSE_TYPES = ("EE", "EI", "IE", "II")   # presynaptic, postsynaptic
MAASS_LIQUID = {
    "dimensions": (15, 3, 3),
    "excitatoryFraction": 0.8,
    "lambda": 2.0,
    "connectionScale": {"EE": 0.3, "EI": 0.2, "IE": 0.4, "II": 0.1},
    "membraneTimeMilliseconds": 30.0,
    "thresholdMillivolts": 15.0,
    "resetMillivolts": 13.5,
    "restMillivolts": 13.5,
    "refractoryMilliseconds": {"E": 3.0, "I": 2.0},
    "synapticTimeMilliseconds": {"E": 3.0, "I": 6.0},
    "inputTimeMilliseconds": 3.0,
    "delayMilliseconds": {"EE": 1.5, "EI": 0.8, "IE": 0.8, "II": 0.8},
    "amplitudeNanoamperes": {"EE": 30.0, "EI": 60.0, "IE": -19.0, "II": -19.0},
    "utilisation": {"EE": 0.5, "EI": 0.05, "IE": 0.25, "II": 0.32},
    "depressionSeconds": {"EE": 1.1, "EI": 0.125, "IE": 0.7, "II": 0.144},
    "facilitationSeconds": {"EE": 0.05, "EI": 1.2, "IE": 0.02, "II": 0.06},
    "dynamicSpread": 0.5,
    "inputFraction": 0.3,
    "inputNanoamperes": {"E": 18.0, "I": 9.0},
    "inputRateHertz": 20.0
}
SUB_STEPS = 28                             # sub-steps per ECG sample (3.9)
RESET_LEVEL = MAASS_LIQUID["resetMillivolts"] / MAASS_LIQUID["thresholdMillivolts"]   # 0.9 of the threshold
REST_LEVEL = MAASS_LIQUID["restMillivolts"] / MAASS_LIQUID["thresholdMillivolts"]     # 0.9: the background current's resting level


def firstSpikePush(amplitudeNanoamperes, timeConstantMilliseconds, utilisation = 1.0):
    """Voltage push, in thresholds, of a current pulse A U exp(-t / tau) through 1 MOhm into the 30 ms membrane
    (the total charge, A U tau R / (tau_m V_thresh)): the size of one spike of Maass's synapses on our scale."""
    return amplitudeNanoamperes * utilisation * timeConstantMilliseconds / (
        MAASS_LIQUID["membraneTimeMilliseconds"] * MAASS_LIQUID["thresholdMillivolts"]
    )


PRESYNAPTIC_TYPE = {"EE": "E", "EI": "E", "IE": "I", "II": "I"}
# Maass's first-spike pushes: EE 0.1, EI 0.02, IE 0.0633, II 0.0811 thresholds. Base weights (g = 1) keep his ratios
# between types with E->E at the paper's mean 0.020; g ~ 5 is then his own scale (3.4: g ~ 4.7-4.9 per seed).
MAASS_FIRST_SPIKE_PUSH = {
    synapseType: abs(
        firstSpikePush(
            MAASS_LIQUID["amplitudeNanoamperes"][synapseType],
            MAASS_LIQUID["synapticTimeMilliseconds"][PRESYNAPTIC_TYPE[synapseType]],
            MAASS_LIQUID["utilisation"][synapseType]
        )
    ) for synapseType in SYNAPSE_TYPES
}
MAASS_BASE_WEIGHT = {
    synapseType: PAPER_LIQUID["meanWeight"]["EE"] * MAASS_FIRST_SPIKE_PUSH[synapseType]
    / MAASS_FIRST_SPIKE_PUSH["EE"] for synapseType in SYNAPSE_TYPES
}
MAASS_INPUT_PER_SPIKE = firstSpikePush(MAASS_LIQUID["inputNanoamperes"]["E"], MAASS_LIQUID["inputTimeMilliseconds"])       # 0.12: his own input size (3.4)
MAASS_INHIBITORY_INPUT_RATIO = (MAASS_LIQUID["inputNanoamperes"]["I"] / MAASS_LIQUID["inputNanoamperes"]["E"])           # inhibitory neurons get half (9 / 18 nA)

# The calibration of Maass's liquid (3.4), the memory test and the forgetting time
CALIBRATION_BEATS = 500                    # kernel quality: different DS1 beats
GENERALISATION_BEATS, GENERALISATION_COPIES, JITTER_MILLISECONDS = 4, 125, 4.0   # generalisation rank: jittered copies
STATE_FILTER_MILLISECONDS = 30.0           # the state for the rank measure: spikes filtered with 30 ms ([10])
STATE_READ_SAMPLE = HALF_SEGMENT + int(round(0.3 * SAMPLING_RATE))   # read at R + 300 ms (sample 396 of the segment)
COARSE_GAINS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
FINE_GAIN_FACTOR, FINE_GAIN_STEPS = 1.4, 3   # g* x 1.4^k, k = -3..3
RATE_TOLERANCE = 0.01                      # bisection: within 1% of Maass's own rate
MEMORY_TEST = {"segments": 4, "segmentMilliseconds": 250.0, "trainingInputs": 1000, "testInputs": 500, "channels": 200}                                                    # [5, Figs. 4-5]
FORGETTING_TIME = {"startSeconds": (300, 900, 1500), "warmSeconds": 60, "testSeconds": 60}   # 4.8.1

# The readout and the protocol (3.6, 3.7, 3.8)
READOUT = {"alpha": 1e-4, "epochs": 15, "batchSize": 4096, "classWeightPower": 0.6, "randomState": 2026}
LOSS_OF_READOUT = {"svm": "hinge", "lr": "log_loss"}
CROSS_VALIDATION_SEEDS = (11, 23, 37)      # 3 repeats of grouped stratified 4-fold CV
CROSS_VALIDATION_FOLDS = 4
LIQUID_SEEDS = (2026, 69, 420)
STAGE1_ROWS = ("A1", "B1", "P1", "M1", "Q1")              # rows that pick their configurations by CV (3.8.1)
# The rows of stage 2 and their parent: the row whose picks they run at and whose saved liquid they take, without
# its loops (3.7; liquids/loops.py).
PARENT_OF_ROW = {"B2": "B1", "P2": "P1", "M2": "M1", "Q2": "Q1"}
STAGE2_ROWS = ("B2", "P2", "M2", "Q2")
ROWS = ("A1", "B1", "P1", "M1", "Q1", "B2", "P2", "M2", "Q2")
STREAM_ROWS = ("P1", "P2", "M1", "M2")
MAASS_ROWS = ("M1", "M2", "Q1", "Q2")
SEED_ONLY_LIQUID_ROWS = ("M1", "Q1")   # their liquid depends on the seed alone: one saved liquid for every split

# The notebook's names that are not settings
NOTEBOOK_NAME_SET = {  # the notebook's own upper-case names (no settings)
    "CODE_DIRECTORY",
    "CODE_DIRECTORY_FULL",
    "MACHINE",
    "MACHINES",
    "CPU_CORE_COUNT",
    "RAM_GB",
    "MIN_THREAD_COUNT",
    "RAM_PER_THREAD_GB"
}


def upperCaseOf(camelCaseName):
    """A settings field as the notebook constant that sets it: streamBlockSteps -> STREAM_BLOCK_STEPS."""
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", camelCaseName).upper()


def parseSplit(split):
    """(repeat, fold) of a CV split's name: cv-r2f3 -> (2, 3)."""
    match = re.fullmatch(r"cv-r(\d)f(\d)", split)
    if not match:
        raise ValueError(split)
    return int(match.group(1)), int(match.group(2))


def frontEndTag(frontEnd):
    """A front end as one name: ("morph", "robust", "multi") -> morph-robust-multi."""
    return "-".join(frontEnd)


def frontEndOf(configuration):
    """(filter, normalisation, encoding) of a configuration."""
    return CONFIGURATIONS[configuration][:3]


def frontEndsOf(configurations):
    """The front ends of the configurations, each once, in the order of the configurations' numbers."""
    frontEnds = []
    for configuration in sorted(configurations):
        if frontEndOf(configuration) not in frontEnds:
            frontEnds.append(frontEndOf(configuration))
    return frontEnds


def configurationsAt(configurations, frontEnd):
    """The configurations that use the front end, in number order."""
    return [configuration for configuration in sorted(configurations) if frontEndOf(configuration) == frontEnd]


def subStepsOf(milliseconds, subStepMilliseconds):
    """A time in ms as a whole number of sub-steps: rounded to the nearest, at least 1 (3.9)."""
    return max(1, int(round(milliseconds / subStepMilliseconds)))

"""The picks of 3.7 and the relative GPU cost of each row's units and of a calibration."""
import numpy
import scipy.stats

RELATIVE_GPU_COST_OF_ROW = {
    "A1": 0.05,
    "B1": 1.0,
    "B2": 0.5,
    "P1": 2.0,
    "P2": 1.0,
    "M1": 12.0,
    "M2": 6.0,
    "Q1": 12.0,
    "Q2": 6.0
}           # Q1 per beat: about M1's cost per unit (the benchmark of 28 Nov: 0.013 s per beat and seed on a P40)
RELATIVE_GPU_COST_OF_CALIBRATION = 8.0     # one front end's calibration: 21 min on that P40 (an M1 CV unit: ~29 min)


def pickFromTable(configurations, macroF1, svebF1):
    """The two picks from per-run scores (rows: CV runs; columns: configurations; values already averaged over the
    seeds). (a) Friedman: rank by macro F1 within each run (1 = best, ties share their mean rank), average over the
    runs, the lowest mean rank wins; ties: the higher mean macro F1, then the lower number. (b) The highest mean SVEB
    F1; ties: the lower number."""
    macroF1, svebF1 = numpy.asarray(macroF1, float), numpy.asarray(svebF1, float)
    ranks = numpy.vstack([scipy.stats.rankdata(-runScores, method = "average") for runScores in macroF1])
    meanRanks, meanMacroF1, meanSvebF1 = ranks.mean(0), macroF1.mean(0), svebF1.mean(0)
    rounded = lambda value: round(float(value), 10)
    pickA = sorted(
        range(len(configurations)),
        key = lambda i: (rounded(meanRanks[i]), -rounded(meanMacroF1[i]), configurations[i])
    )[0]
    pickB = sorted(range(len(configurations)), key = lambda i: (-rounded(meanSvebF1[i]), configurations[i]))[0]
    table = [
        {
            "config": int(configurations[i]),
            "mean_rank": float(meanRanks[i]),
            "mean_macro_f1": float(meanMacroF1[i]),
            "mean_f1_SVEB": float(meanSvebF1[i])
        } for i in range(len(configurations))
    ]
    return int(configurations[pickA]), int(configurations[pickB]), table

"""M1's forgetting time (4.8.1): how long after a moment t0 a liquid that has run through the record before t0 and a
copy that starts from rest at t0, given identical input from t0 on, take to spike identically."""
import numpy
import torch

from lsm_ecg.config import config
from lsm_ecg.encode.stream_encoder import StreamEncoder
from lsm_ecg.maass import stimulation
from lsm_ecg.simulate.step_runner import StepRunner


@torch.no_grad()
def forgettingTime(liquids, gains, inputSize, signals, settings, device, blockSteps = 4096, log = print):
    """For each record of `signals` (normalised DS1 records) and each start t0 of settings.forgettingTime: a warm
    copy streamed from warmSeconds before t0 and a cold copy at rest until t0 (silent input) get identical input from
    t0 on; the forgetting time is how long after t0 until their spikes (every neuron, every sample) are identical for
    the rest of the testSeconds window. All seeds side by side (liquids) and all runs side by side (rows)."""
    # The runs: every (record, t0) with room for the warm-up before t0 and the test window after
    parameters = settings.forgettingTime
    warmSteps = int(parameters["warmSeconds"] * config.SAMPLING_RATE)
    testSteps = int(parameters["testSeconds"] * config.SAMPLING_RATE)
    runs = [
        (recordIndex, int(startSecond * config.SAMPLING_RATE)) for recordIndex in range(len(signals))
        for startSecond in parameters["startSeconds"]
        if startSecond * config.SAMPLING_RATE + testSteps <= len(signals[recordIndex])
        and startSecond * config.SAMPLING_RATE - warmSteps >= 0
    ]
    runCount = len(runs)
    if not runCount:
        raise RuntimeError("forgetting time: no record is long enough")

    # The warm copies are rows [0, K), the cold copies rows [K, 2K), all fed from warmSteps before t0
    streamEncoder = StreamEncoder(
        signals,
        [recordIndex for recordIndex, _ in runs] * 2,
        [startStep - warmSteps for _, startStep in runs] * 2,
        device
    )
    simulator = stimulation.maassSimulator(liquids, gains, inputSize, settings, device)
    runner = StepRunner(simulator, 2 * runCount, config.MULTITHRESHOLD_LEVELS)
    liquidCount, neuronCount = simulator.liquidCount, simulator.neuronCount
    lastDifference = numpy.full((liquidCount, runCount), -1)
    differingShare = numpy.zeros((liquidCount, parameters["testSeconds"]))
    for first in range(0, warmSteps + testSteps, blockSteps):
        # A block of steps; the cold copies' input silenced before t0
        end = min(first + blockSteps, warmSteps + testSteps)
        inputSpikes = streamEncoder(first, end)
        if first < warmSteps:
            inputSpikes[runCount:, :max(0, min(end, warmSteps) - first)] = 0     # the cold copy is silent before t0
        blockSpikes = torch.stack([runner.step(inputSpikes[:, i]).to(torch.uint8) for i in range(end - first)], 2)                                             # (L, 2K, end - first, N)
        silentSteps = max(0, min(end, warmSteps) - first)
        if silentSteps and bool(blockSpikes[:, runCount:, :silentSteps].any()):
            raise RuntimeError("the cold copy spiked during its silence: it is not at rest at t0")

        # After t0: the last step at which warm and cold copies differ, and the share of differing spikes per second
        if end > warmSteps:
            differs = blockSpikes[:, :runCount, silentSteps:] != blockSpikes[:, runCount:, silentSteps:]   # (L, K, steps, N)
            stepsAfterStart = numpy.arange(first + silentSteps, end) - warmSteps
            anyDiffers = differs.any(-1).cpu().numpy()                           # (L, K, steps)
            for iLiquid in range(liquidCount):
                for iRun in range(runCount):
                    differingSteps = numpy.flatnonzero(anyDiffers[iLiquid, iRun])
                    if len(differingSteps):
                        lastDifference[iLiquid, iRun] = stepsAfterStart[differingSteps[-1]]
            sharePerStep = differs.sum((1, 3)).double().cpu().numpy() / (runCount * neuronCount * config.SAMPLING_RATE)   # (L, steps)
            for i in range(liquidCount):
                numpy.add.at(differingShare[i], stepsAfterStart // config.SAMPLING_RATE, sharePerStep[i])

    # Per seed: the forgetting times (a run still differing in the window's last second has not merged)
    result = {
        "starts_s": list(parameters["startSeconds"]),
        "warm_s": parameters["warmSeconds"],
        "test_s": parameters["testSeconds"],
        "runs_per_seed": runCount,
        "seeds": {}
    }
    allTimes = []
    for i, liquid in enumerate(liquids):
        merged = lastDifference[i] < testSteps - config.SAMPLING_RATE     # a difference in the window's last second: not merged
        times = numpy.where(merged, (lastDifference[i] + 1) / config.SAMPLING_RATE, numpy.inf)
        allTimes += list(times)
        result["seeds"][str(liquid.metadata["seed"])] = {
            "times_s": [None if not numpy.isfinite(value) else float(value) for value in times],
            "not_merged": int((~merged).sum()),
            "median_s": float(numpy.median(times)) if merged.all() else None,
            "p90_s": float(numpy.percentile(times, 90)) if merged.all() else None,
            "max_s": float(times.max()) if merged.all() else None,
            "share_differing_by_second": differingShare[i].tolist()
        }
        seedResult = result["seeds"][str(liquid.metadata["seed"])]
        log(
            f"  forgetting time seed {liquid.metadata['seed']}: median {seedResult['median_s']} s, "
            f"longest {seedResult['max_s']} s, not merged {int((~merged).sum())} of {runCount}"
        )
    result["median_all_s"] = float(numpy.median(allTimes)) if numpy.all(numpy.isfinite(allTimes)) else None
    return result

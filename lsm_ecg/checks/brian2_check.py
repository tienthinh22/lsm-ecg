"""The checks of our simulator against Brian2 (3.9, Table 3.10).

Brian2 runs our update, written out as its own code, in our order of operations; Brian2 step k + 1 computes our
sub-step k:
    'start'      neurons: currents, voltage, threshold, reset, refractory (our steps 2-4), from the pushes that arrived
    'groups'     synapses: resources recover, facilitation fades over one sub-step (our step 1, first half)
    'thresholds' the sub-step's spikes are emitted (closed loop) or replayed from a recording (open loop)
    'synapses'   arrivals for the next sub-step: u, push, R (our step 1, second half)
A delay of d sub-steps is a Brian2 delay of d - 1 steps; the input of sample t is delivered in Brian2 step t n."""
import brian2
import numpy
import torch

from lsm_ecg.config import config
from lsm_ecg.liquids import construction
from lsm_ecg.simulate import simulate

CODE_GENERATION_TARGET = {}
STATE_KEYS = ("u", "I1", "I2", "I3", "R", "q")    # the traces compared (their names in the checks' results)


def ourSimulatorRun(
    liquid,
    inputSpikes,
    steps,
    gain = 1.0,
    inputSize = 1.0,
    subSteps = 1,
    voltages = None,
    dataType = torch.float64,
    device = torch.device("cpu"),
    forcedRaster = None
):
    """Our simulator on one input (T_in, C), every sub-step traced: u, currents (E, I, input), the synapse states
    at the end of each input step, the raster (T n, N). forcedRaster: (T n, N) spikes that replace every threshold
    decision (the 32 / 64-bit check); flips counts the decisions that differ from them."""
    # Step the simulator, recording every sub-step and the synapse states at the end of each input step
    simulator = simulate.makeSimulator([liquid], device, dataType, gain, inputSize, subSteps)
    state = simulator.initialState(1, None if voltages is None else numpy.asarray(voltages)[None, None, :])
    inputTensor = torch.as_tensor(numpy.asarray(inputSpikes), dtype = dataType, device = device)
    trace, synapseStates = [], []
    subStepCount = simulator.subSteps
    for i in range(steps):
        forcedSpikes = None if forcedRaster is None else torch.as_tensor(
            forcedRaster[i * subStepCount:(i + 1) * subStepCount, None, None, :],
            device = device
        )
        simulator.step(
            state,
            inputTensor[i][None] if i < len(inputTensor)
            else torch.zeros(1, inputTensor.shape[1], dtype = dataType, device = device),
            i % simulator.phases,
            forcedSpikes = forcedSpikes,
            trace = trace
        )
        if liquid.kind == "maass":
            synapseStates.append(
                (state["resources"][0, 0].cpu().numpy().copy(), state["facilitation"][0, 0].cpu().numpy().copy())
            )

    # The traces in Brian2Run's form
    traces = {}
    if liquid.kind == "paper":
        traces["u"] = numpy.array([entry["voltage"][0, 0].cpu().numpy() for entry in trace])
        traces["I1"] = numpy.array([entry["current"][0, 0].cpu().numpy() for entry in trace])
        traces["raster"] = (
            numpy.array([(entry["voltageBeforeReset"][0, 0] >= 1.0).cpu().numpy() for entry in trace])
            if forcedRaster is None else forcedRaster.astype(bool)
        )
    else:
        for key, traceKey in (
            ("u", "voltage"),
            ("I1", "excitatoryCurrent"),
            ("I2", "inhibitoryCurrent"),
            ("I3", "inputCurrent")
        ):
            traces[key] = numpy.array([entry[traceKey][0, 0].cpu().numpy() for entry in trace])
        traces["raster"] = numpy.array([entry["spikes"][0, 0].cpu().numpy() for entry in trace])
        if liquid.synapseCount:
            traces["R"] = numpy.array([resources for resources, _ in synapseStates])[:, :liquid.synapseCount]
            traces["q"] = numpy.array([facilitation for _, facilitation in synapseStates])[:, :liquid.synapseCount]
    traces["flips"] = int(state.get("forcedFlips", 0))
    return traces


def codeGenerationTarget():
    """Brian2's Cython code generation where it compiles on this machine (much faster), else its NumPy target."""
    if "target" not in CODE_GENERATION_TARGET:
        brian2.BrianLogger.log_level_error()
        try:
            brian2.prefs.codegen.target = "cython"
            brian2.start_scope()
            group = brian2.NeuronGroup(1, "v : 1")
            group.run_regularly("v = v + 1")
            brian2.run(2 * brian2.defaultclock.dt)
            CODE_GENERATION_TARGET["target"] = "cython"
        except Exception:                            # noqa: BLE001
            CODE_GENERATION_TARGET["target"] = "numpy"
    return CODE_GENERATION_TARGET["target"]


def brian2Run(
    liquid,
    inputSpikes,
    steps,
    gain = 1.0,
    inputSize = 1.0,
    subSteps = 1,
    voltages = None,
    openLoopRaster = None,
    target = None
):
    """Brian2 runs our update on one input; openLoopRaster: (T n, N) presynaptic spikes (None: its own). Returns the
    same traces as ourSimulatorRun()."""
    # Brian2's clock at our sub-step; our simulator only for its constants
    brian2.BrianLogger.log_level_error()
    brian2.prefs.codegen.target = target or codeGenerationTarget()
    brian2.start_scope()
    neuronCount = liquid.neuronCount
    isMaass = liquid.kind == "maass"
    simulator = simulate.makeSimulator([liquid], torch.device("cpu"), torch.float64, gain, inputSize, subSteps)
    subStepCount = simulator.subSteps
    subStepSeconds = 1000.0 / config.SAMPLING_RATE / subStepCount * 1e-3
    brian2.defaultclock.dt = subStepSeconds * brian2.second

    # The neurons, and their update each sub-step written out in Brian2's code (Maass's, or the liquid of [1])
    neurons = brian2.NeuronGroup(neuronCount, """
        voltage : 1
        refractoryLeft : 1
        excitatoryCurrent : 1
        inhibitoryCurrent : 1
        inputCurrent : 1
        arrivedExcitatory : 1
        arrivedInhibitory : 1
        arrivedInput : 1
        lastExcitatory : 1
        lastInhibitory : 1
        lastInput : 1
        spiked : 1
        membraneDecay : 1 (constant)
        refractorySteps : 1 (constant)
        """, threshold = "spiked > 0.5", reset = "", method = "euler", name = "liquid")
    neurons.voltage = (config.REST_LEVEL if isMaass else 0.0) if voltages is None else voltages
    if isMaass:
        neurons.membraneDecay = simulator.membraneDecay
        neurons.refractorySteps = simulator.refractorySteps[0, 0].numpy().astype(float)
        code = f"""
        active = int(t > 0.5*dt)
        blocked = int(refractoryLeft > 0.5)
        excitatoryCurrent = active*({simulator.excitatoryDecay!r}*excitatoryCurrent + (1 - {simulator.excitatoryDecay!r})*arrivedExcitatory) + (1 - active)*excitatoryCurrent
        inhibitoryCurrent = active*({simulator.inhibitoryDecay!r}*inhibitoryCurrent + (1 - {simulator.inhibitoryDecay!r})*arrivedInhibitory) + (1 - active)*inhibitoryCurrent
        inputCurrent = active*({simulator.inputDecay!r}*inputCurrent + (1 - {simulator.inputDecay!r})*arrivedInput) + (1 - active)*inputCurrent
        newVoltage = membraneDecay*voltage + (excitatoryCurrent + inhibitoryCurrent + inputCurrent) + {simulator.backgroundInput!r}
        newVoltage = blocked*voltage + (1 - blocked)*newVoltage
        spike = int(newVoltage >= 1.0)*(1 - blocked)*active
        voltage = active*(spike*{config.RESET_LEVEL!r} + (1 - spike)*newVoltage) + (1 - active)*voltage
        refractoryLeft = active*(spike*(refractorySteps - 1) + (1 - spike)*clip(refractoryLeft - 1, 0, 1e9)) + (1 - active)*refractoryLeft
        lastExcitatory = excitatoryCurrent
        lastInhibitory = inhibitoryCurrent
        lastInput = inputCurrent
        arrivedExcitatory = 0
        arrivedInhibitory = 0
        arrivedInput = 0
        spiked = spike
        """
    else:
        neurons.membraneDecay = construction.paperBeta(liquid)
        code = """
        active = int(t > 0.5*dt)
        total = arrivedExcitatory + arrivedInhibitory + arrivedInput
        newVoltage = membraneDecay*voltage + total
        spike = int(newVoltage >= 1.0)*active
        voltage = active*(newVoltage - spike) + (1 - active)*voltage
        lastExcitatory = total
        arrivedExcitatory = 0
        arrivedInhibitory = 0
        arrivedInput = 0
        spiked = spike
        """
    neurons.run_regularly(code, when = "start", name = "update")

    # The input: its spikes, at the first sub-step of their input step, through the input weights
    networkObjects = [neurons]
    inputArray = numpy.asarray(inputSpikes)
    spikeSteps, spikeChannels = numpy.nonzero(inputArray[:min(len(inputArray), steps)])
    inputWeights = simulator.inputWeights[0].numpy()
    if len(spikeSteps):
        inputGroup = brian2.SpikeGeneratorGroup(
            inputArray.shape[1],
            spikeChannels,
            (spikeSteps * subStepCount) * subStepSeconds * brian2.second,
            name = "inp"
        )
        weightChannels, weightNeurons = numpy.nonzero(inputWeights)
        inputSynapses = brian2.Synapses(
            inputGroup,
            neurons,
            "weight : 1 (constant)",
            on_pre = "arrivedInput_post += weight",
            name = "sin"
        )
        inputSynapses.connect(i = weightChannels, j = weightNeurons)
        inputSynapses.weight = inputWeights[weightChannels, weightNeurons]
        networkObjects += [inputGroup, inputSynapses]

    # The presynaptic spikes: the neurons' own, or the given raster (open loop)
    if openLoopRaster is not None:
        rasterSteps, rasterNeurons = numpy.nonzero(numpy.asarray(openLoopRaster))
        source = brian2.SpikeGeneratorGroup(
            neuronCount,
            rasterNeurons,
            (rasterSteps + 1) * subStepSeconds * brian2.second,
            name = "src"
        )
        networkObjects.append(source)
    else:
        source = neurons

    # The recurrent synapses, one group per type with its delay (Maass's: dynamic, their R and u monitored)
    synapseMonitors = []
    meanUtilisations = numpy.array(
        [config.MAASS_LIQUID["utilisation"][synapseType] for synapseType in config.SYNAPSE_TYPES]
    )
    for synapseType in range(4):
        synapsesOfType = numpy.flatnonzero(liquid.synapseTypes == synapseType)
        if not len(synapsesOfType):
            continue
        arrivedVariable = "arrivedExcitatory_post" if synapseType < 2 else "arrivedInhibitory_post"
        delay = (simulator.excitatoryDelay if synapseType == 0 else simulator.otherDelay) if isMaass else 1
        if isMaass:
            synapses = brian2.Synapses(source, neurons, """
                pushScale : 1 (constant)
                utilisation : 1 (constant)
                recoveryDecay : 1 (constant)
                facilitationDecay : 1 (constant)
                resources : 1
                facilitation : 1
                """, on_pre = (
                    f"facilitation = facilitation + utilisation*(1 - facilitation)\n"
                    f"{arrivedVariable} += pushScale*facilitation*resources\n"
                    f"resources = resources - facilitation*resources"
                ),
                delay = (delay - 1) * subStepSeconds * brian2.second, name = f"syn{synapseType}")
            synapses.connect(
                i = liquid.presynapticNeurons[synapsesOfType],
                j = liquid.postsynapticNeurons[synapsesOfType]
            )
            synapses.pushScale = liquid.weights[synapsesOfType] * gain / meanUtilisations[synapseType]
            synapses.utilisation = liquid.utilisations[synapsesOfType]
            synapses.recoveryDecay = numpy.exp(
                -simulator.subStepMilliseconds / liquid.depressionMilliseconds[synapsesOfType]
            )
            synapses.facilitationDecay = numpy.exp(
                -simulator.subStepMilliseconds / liquid.facilitationMilliseconds[synapsesOfType]
            )
            synapses.resources, synapses.facilitation = 1.0, 0.0
            synapses.run_regularly(
                "resources = 1 - (1 - resources)*recoveryDecay\n" "facilitation = facilitation*facilitationDecay",
                when = "groups",
                name = f"decay{synapseType}"
            )
            monitor = brian2.StateMonitor(
                synapses,
                ["resources", "facilitation"],
                record = True,
                when = "end",
                name = f"smon{synapseType}"
            )
            synapseMonitors.append((synapsesOfType, monitor))
            networkObjects.append(monitor)
        else:
            synapses = brian2.Synapses(
                source,
                neurons,
                "pushScale : 1 (constant)",
                on_pre = f"{arrivedVariable} += pushScale",
                delay = (delay - 1) * subStepSeconds * brian2.second,
                name = f"syn{synapseType}"
            )
            synapses.connect(
                i = liquid.presynapticNeurons[synapsesOfType],
                j = liquid.postsynapticNeurons[synapsesOfType]
            )
            synapses.pushScale = liquid.weights[synapsesOfType] * gain
        networkObjects.append(synapses)

    # Run, recording voltages, currents and spikes
    neuronMonitor = brian2.StateMonitor(
        neurons,
        ["voltage", "lastExcitatory", "lastInhibitory", "lastInput"],
        record = True,
        when = "end",
        name = "mon"
    )
    spikeMonitor = brian2.SpikeMonitor(neurons, name = "spm")
    networkObjects += [neuronMonitor, spikeMonitor]
    brian2.Network(*networkObjects).run((steps * subStepCount + 1) * subStepSeconds * brian2.second)

    # The traces in ourSimulatorRun's form: per input step, the spikes per sub-step
    monitoredOfKey = (
        (("u", "voltage"), ("I1", "lastExcitatory"), ("I2", "lastInhibitory"), ("I3", "lastInput"))
        if isMaass else (("u", "voltage"), ("I1", "lastExcitatory"))
    )
    traces = {key: numpy.asarray(getattr(neuronMonitor, variable))[:, 1:].T for key, variable in monitoredOfKey}
    raster = numpy.zeros((steps * subStepCount, neuronCount), bool)
    spikeSubSteps = numpy.round(numpy.asarray(spikeMonitor.t / brian2.second) / subStepSeconds).astype(int) - 1
    inside = (spikeSubSteps >= 0) & (spikeSubSteps < steps * subStepCount)
    raster[spikeSubSteps[inside], numpy.asarray(spikeMonitor.i)[inside]] = True
    traces["raster"] = raster
    if synapseMonitors:
        resources = numpy.zeros((steps, liquid.synapseCount))
        facilitation = numpy.zeros((steps, liquid.synapseCount))
        lastSubSteps = numpy.arange(steps) * subStepCount + subStepCount - 1
        for synapsesOfType, monitor in synapseMonitors:
            resources[:, synapsesOfType] = numpy.asarray(monitor.resources).T[lastSubSteps]
            facilitation[:, synapsesOfType] = numpy.asarray(monitor.facilitation).T[lastSubSteps]
        traces["R"], traces["q"] = resources, facilitation
    return traces


def compare(liquid, inputs, steps, gain = 1.0, inputSize = 1.0, subSteps = 1, voltagesOfInput = None, tolerance = 1e-9):
    """Table 3.10 on several inputs: open loop (Brian2 gets our recorded spikes as its presynaptic spikes) within
    tolerance on every state, no threshold decision different; closed loop (both free) spikes compared."""
    rows = []
    for i, inputSpikes in enumerate(inputs):
        voltages = None if voltagesOfInput is None else voltagesOfInput[i]
        ours = ourSimulatorRun(liquid, inputSpikes, steps, gain, inputSize, subSteps, voltages)
        openLoop = brian2Run(
            liquid,
            inputSpikes,
            steps,
            gain,
            inputSize,
            subSteps,
            voltages,
            openLoopRaster = ours["raster"]
        )
        closedLoop = brian2Run(liquid, inputSpikes, steps, gain, inputSize, subSteps, voltages)
        largestDifference = max(
            float(numpy.abs(ours[key] - openLoop[key]).max()) for key in STATE_KEYS if key in ours and key in openLoop
        )
        rows.append(
            {
                "input": i,
                "spikes": int(ours["raster"].sum()),
                "open_loop_max_diff": largestDifference,
                "open_loop_spike_mismatches": int((ours["raster"] != openLoop["raster"]).sum()),
                "closed_loop_spike_mismatches": int((ours["raster"] != closedLoop["raster"]).sum())
            }
        )
    worst = max(row["open_loop_max_diff"] for row in rows)
    return {
        "pass": bool(worst <= tolerance and all(row["open_loop_spike_mismatches"] == 0 for row in rows)),
        "worst_open_loop_diff": worst,
        "closed_loop_identical": all(row["closed_loop_spike_mismatches"] == 0 for row in rows),
        "spikes": sum(row["spikes"] for row in rows),
        "rows": rows
    }


def bitsComparison(liquid, inputs, steps, device, gain = 1.0, inputSize = 1.0, subSteps = 1, voltagesOfInput = None):
    """Our 32-bit run on the device against the 64-bit path, the 64-bit spikes forced in both (3.9): the largest
    state differences by kind, and the threshold decisions 32 bits would have taken differently. A measurement."""
    worstOfKey, flips = {}, 0
    for i, inputSpikes in enumerate(inputs):
        voltages = None if voltagesOfInput is None else voltagesOfInput[i]
        reference = ourSimulatorRun(liquid, inputSpikes, steps, gain, inputSize, subSteps, voltages)
        single = ourSimulatorRun(
            liquid,
            inputSpikes,
            steps,
            gain,
            inputSize,
            subSteps,
            voltages,
            dataType = torch.float32,
            device = device,
            forcedRaster = reference["raster"]
        )
        for key in STATE_KEYS:
            if key in reference:
                worstOfKey[key] = max(worstOfKey.get(key, 0.0), float(numpy.abs(reference[key] - single[key]).max()))
        flips += single["flips"]
    return {"worst_by_state": worstOfKey, "spike_flips": int(flips), "device": str(device)}

"""Stepping a simulator through input steps (3.9): on a GPU each input step is recorded once as a CUDA graph and
replayed, so the many small operations of a step cost no Python or launch time."""
import torch


class StepRunner:
    """Steps rows (beats or streams) of a simulator through input steps.

    On a CUDA device each phase of an input step is captured once as a CUDA graph and replayed, so a step costs no
    Python or launch time (graphs = False: plain PyTorch, the reference; the fast-path check compares the two bit for
    bit). It owns the rows' state and counts the input steps itself, so it hands the simulator the right phase (the
    position of Maass's spike ring).

    Use it to run a simulator: runner = StepRunner(simulator, rows, channels); runner.step(inputSpikes) once per input
    step; runner.reset() to start the same rows again from their starting state.

    Contract:
        Requires: every step gets (rowCount, channels) input spikes or None (silence).
        Guarantees: step() returns the step's spike counts (L, rows, N) in a buffer that the next step overwrites;
            a run with graphs equals the plain one.
        Thread safety: one thread; the captured graphs use the device's current stream."""

    def __init__(self, simulator, rowCount, inputChannels, startVoltages = None, graphs = None, filtered = False):
        """Rows from the simulator's resting state (or startVoltages); filtered keeps a 30 ms-filtered spike state
        (Maass's simulator only); graphs None: CUDA graphs on a CUDA device."""
        self.simulator, self.rowCount, self.stepIndex = simulator, rowCount, 0
        keywordArguments = {"filtered": True} if filtered else {}
        self.state = simulator.initialState(rowCount, startVoltages, **keywordArguments)
        self.startVoltages = startVoltages
        self.inputBuffer = torch.zeros(rowCount, inputChannels, device = simulator.device, dtype = simulator.dataType)
        self.outputBuffer = torch.zeros(
            simulator.liquidCount,
            rowCount,
            simulator.neuronCount,
            device = simulator.device,
            dtype = simulator.dataType
        )
        self.graphs = None
        if (simulator.device.type == "cuda") if graphs is None else graphs:
            self.captureGraphs()

    def eagerStep(self, phase):
        """One plain PyTorch step of the given phase, its output copied into the output buffer."""
        self.outputBuffer.copy_(self.simulator.step(self.state, self.inputBuffer, phase))

    def captureGraphs(self):
        """Capture one CUDA graph per phase, after a warm-up on a side stream; the state is restored afterwards, so
        capturing changes nothing."""
        backupOfKey = {key: value.clone() for key, value in self.state.items() if torch.is_tensor(value)}
        sideStream = torch.cuda.Stream(self.simulator.device)
        sideStream.wait_stream(torch.cuda.current_stream(self.simulator.device))
        with torch.cuda.stream(sideStream):
            for phase in range(self.simulator.phases):
                self.eagerStep(phase)                       # warm-up (cuBLAS handles, allocator)
        torch.cuda.current_stream(self.simulator.device).wait_stream(sideStream)
        self.graphs, memoryPool = [], None
        for phase in range(self.simulator.phases):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool = memoryPool):
                self.eagerStep(phase)
            memoryPool = graph.pool()
            self.graphs.append(graph)
        for key, value in backupOfKey.items():              # undo the warm-up
            self.state[key].copy_(value)

    def reset(self):
        """Back to the starting state (same rows), for the next batch."""
        freshState = self.simulator.initialState(
            self.rowCount,
            self.startVoltages,
            **({"filtered": True} if "filteredSpikes" in self.state else {})
        )
        for key, value in freshState.items():
            self.state[key].copy_(value)
        self.stepIndex = 0

    def step(self, inputSpikes):
        """inputSpikes: (B, channels) input spikes of this input step (None: silent). Returns the step's spike counts
        (L, B, N), valid until the next call."""
        if inputSpikes is None:
            self.inputBuffer.zero_()
        else:
            self.inputBuffer.copy_(inputSpikes)
        phase = self.stepIndex % self.simulator.phases
        if self.graphs is not None:
            self.graphs[phase].replay()
        else:
            self.eagerStep(phase)
        self.stepIndex += 1
        return self.outputBuffer

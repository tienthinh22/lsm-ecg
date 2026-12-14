"""The authors' code at its pinned commit"""
import importlib.util
import json
import os
import subprocess
import sys
import torch
import numpy

from lsm_ecg.config import config


class AuthorsCode:
    """The authors' code at the pinned commit: their filters, segmentation, ordering, encoders and liquid class"""
    def __init__(self, repositoryDirectory):
        # Check for a git folder
        if not os.path.exists(os.path.join(repositoryDirectory, ".git")):        # a folder, or a file (worktree)
            os.makedirs(os.path.dirname(repositoryDirectory), exist_ok = True)
            subprocess.run(["git", "clone", "-q", config.AUTHORS_REPOSITORY, repositoryDirectory], check = True)
        head = subprocess.run(
            ["git", "-C", repositoryDirectory, "rev-parse", "HEAD"],
            capture_output = True,
            text = True
        ).stdout.strip()

        # If not at that commit, switch to there
        if (head != config.AUTHORS_COMMIT):
            subprocess.run(["git", "-C", repositoryDirectory, "checkout", "-q", config.AUTHORS_COMMIT], check = True)

        # For file accessing later
        self.repositoryDirectory = repositoryDirectory

        # Add the folder of the repo to path for import
        if repositoryDirectory not in sys.path:
            sys.path.insert(0, repositoryDirectory)

        from src.preprocessing import signals, stratification   # type: ignore
        from src.encoding import spike_coding                   # type: ignore
        from src.utils import reproducibility                   # type: ignore

        # Import a bunch of things from the og code
        self.signals = signals
        self.stratification, self.spikeCoding = stratification, spike_coding
        self.reproducibility = reproducibility
        specification = importlib.util.spec_from_file_location(
            "authors_script03",
            os.path.join(repositoryDirectory, "scripts", "03_run_24_configurations_cv.py")
        )
        self.crossValidationScript = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(self.crossValidationScript)
        with open(os.path.join(repositoryDirectory, "splits", "fold_definitions.json")) as file:
            self.foldDefinitions = json.load(file)

    def medianFilters(self, signal, samplingRate, kernelMilliseconds1, kernelMilliseconds2, mode = "reflect"):
        """Their median_filters: removes the baseline wander of an ECG signal with two median filters.
        The kernel lengths are turned from ms into samples, rounded, and made odd. The first filter (kernel 1)
        smooths the signal; the second (kernel 2, longer) applied to that result estimates the baseline; the
        baseline is subtracted from the original signal.
        Takes: signal (1-D array, mV), samplingRate (Hz; their fs), kernelMilliseconds1 and kernelMilliseconds2
        (their kernel_size_ms1, kernel_size_ms2), mode (how scipy's median_filter treats the edges).
        Returns: (corrected signal, estimated baseline), both 1-D arrays of the signal's length.
        The pipeline calls it with 360 Hz, 200 ms, 600 ms, "reflect", and keeps the corrected signal ([0])."""
        return self.signals.median_filters(
            signal, 
            fs = samplingRate, 
            kernel_size_ms1 = kernelMilliseconds1, 
            kernel_size_ms2 = kernelMilliseconds2, 
            mode = mode
        )

    def morphFilterBaseline(self, signal, samplingRate, kernel1Ratio, kernel2Ratio, kernel3Ratio, mode = "reflect"):
        """Their morph_filter_baseline: removes the baseline with morphological filters (an opening-closing and a
        closing-opening, averaged: their oc_co). Kernel lengths are ratio x samplingRate samples, rounded and made odd.
        Stage 1 filters the signal with kernel 1; stage 2 filters that with kernel 2, which estimates the baseline;
        the baseline is subtracted from the signal; a last pass with kernel 3 smooths the corrected signal.
        Takes: signal (1-D array, mV), samplingRate (Hz; their fs), kernel1Ratio, kernel2Ratio, kernel3Ratio (their
        k1_ratio, k2_ratio, k3_ratio: kernel lengths in seconds), mode (edge handling).
        Returns: (smoothed corrected signal, corrected signal, baseline, stage 1 output), all 1-D arrays.
        The pipeline calls it with 360 Hz, 0.20, 0.35, 0.005, "reflect", and keeps the corrected signal before the last
        smoothing ([1])."""
        return self.signals.morph_filter_baseline(
            signal, 
            fs = samplingRate, 
            k1_ratio = kernel1Ratio, 
            k2_ratio = kernel2Ratio, 
            k3_ratio = kernel3Ratio, 
            mode = mode
        )

    def makeDataStratified(self, beats, labels, records, samplesPerClass, classType = "SuperC"):
        """Their Make_Data_Stratified: groups the beats by class. With classType "SuperC" it maps their 11 beat labels
        (from numericalLabels) onto N, SVEB and VEB, and for each class in that order takes samplesPerClass random
        beats (pandas sample, random_state 42), or every beat of the class in its current order if there are fewer
        (printing a warning). With "IndivC" it keeps everything as it is.
        Takes: beats (2-D array, one row per beat), labels (their 11 label numbers, one per beat), records (record
        of each beat; their patient_ids_sh), samplesPerClass (their num_data), classType (their Type_Class).
        Returns: (beats, class labels 0 N / 1 SVEB / 2 VEB, records), in the new order.
        The pipeline calls it with samplesPerClass 50000 (more than any class has: every beat kept) and passes beat
        numbers as the beats, so the first output is the permutation."""
        return self.stratification.Make_Data_Stratified(
            beats, 
            labels, 
            records, 
            num_data = samplesPerClass, 
            Type_Class = classType
        )

    def minmaxPerBeat(self, beats, epsilon = 1e-8):
        """Their minmax_per_beat: standard normalisation. Each beat is scaled by its own minimum and maximum to
        [0, 1] (the range is at least epsilon, so a flat beat does not divide by 0), then clipped to [0, 1].
        Takes: beats (array, one beat per row; every axis but the first is the beat), epsilon (their eps).
        Returns: the normalised beats, same shape."""
        return self.stratification.minmax_per_beat(beats, eps = epsilon)

    def robustMinmaxFit(self, trainingBeats, low = 0.1, high = 99.9):
        """Their robust_minmax_fit: the two numbers of robust normalisation, the low-th and high-th percentiles of
        all the samples of the training beats together.
        Takes: trainingBeats (array of any shape), low and high (percentiles, 0-100).
        Returns: (minimum, maximum) as floats."""
        return self.stratification.robust_minmax_fit(trainingBeats, low = low, high = high)

    def robustMinmaxApply(self, values, minimum, maximum, epsilon = 1e-8):
        """Their robust_minmax_apply: robust normalisation. Every sample becomes (x - minimum) / (maximum - minimum),
        clipped to [0, 1]; sample by sample, so it works on beats or whole records alike.
        Takes: values (array of any shape: beats or a record), minimum and maximum (from robustMinmaxFit), epsilon
        (smallest range allowed; their eps).
        Returns: the normalised values, float32, same shape."""
        return self.stratification.robust_minmax_apply(values, minimum, maximum, eps = epsilon)

    def temporalRateCoding(
        self, 
        beats, 
        labels, 
        gain = 1.0, 
        offset = 0, 
        populationSize = 1, 
        batchSize = 1024, 
        device = torch.device("cuda"), 
        outputDirectory = None, 
        spikeFileName = "rate_spikes.dat", 
        labelsFileName = "labels.npy", 
        saveToDisk = True
    ):
        """Their TemporalRateCoding: rate coding. Each input channel is copied populationSize times; at every step
        each copy spikes at random with probability gain x value + offset, clipped to [0, 1] (snnTorch's spikegen.rate,
        one draw per step and channel, from PyTorch's random generator: seed it first). Works in batches of batchSize beats.
        Takes: beats ([N, L] or [N, L, C], values in [0, 1]), labels (saved next to the spikes when saveToDisk),
        gain, offset, populationSize (their pop_size), batchSize, device (where the drawing runs),
        outputDirectory, spikeFileName, labelsFileName, saveToDisk (write the spikes to a file instead of memory).
        Returns: spikes, uint8 [N, L, C x populationSize] (a memory-mapped file when saveToDisk).
        The pipeline calls it with labels None, gain 1, offset 0, 64 copies, batches of 1024, no file."""
        return self.spikeCoding.TemporalRateCoding(
            beats, 
            labels, 
            gain = gain, 
            offset = offset, 
            pop_size = populationSize, 
            batch_size = batchSize, 
            device = device, 
            out_dir = outputDirectory, 
            spike_filename = spikeFileName, 
            labels_filename = labelsFileName, 
            save_to_disk = saveToDisk
        )

    def multiThreshold(
        self,
        beats,
        labels,
        levelCount,
        edges = "both",
        includeEndpoints = True,
        separatePolarity = False,
        chunkSize = 5000,
        outputDirectory = None,
        spikeFileName = "spikes.dat",
        labelsFileName = "labels.npy",
        saveToDisk = True
    ):
        """Their MultiThreshold: multi-threshold coding. levelCount thresholds evenly spaced on [0, 1] (endpoints
        included or not); the channel of a threshold spikes at step t >= 1 when the signal crosses it between t - 1
        and t: upwards ("rising"), downwards ("falling") or either ("both"). With separatePolarity, upward and
        downward crossings get separate channels (2 x levelCount). Works in chunks of chunkSize beats.
        Takes: beats ([N, T], values in [0, 1]), labels (saved when saveToDisk), levelCount (their num_levels),
        edges (their detect_edges), includeEndpoints, separatePolarity, chunkSize, outputDirectory, spikeFileName,
        labelsFileName, saveToDisk.
        Returns: (spikes uint8 [N, T, channels], thresholds).
        The checks call it with 200 levels, "both", endpoints included, no separate polarity, no file, and compare
        the spikes ([0]) with our own multi-threshold encoder."""
        return self.spikeCoding.MultiThreshold(
            beats, 
            labels, 
            levelCount, 
            detect_edges = edges, 
            include_endpoints = includeEndpoints, 
            separate_polarity = separatePolarity, 
            chunk_size = chunkSize, 
            out_dir = outputDirectory, 
            spike_filename = spikeFileName, 
            labels_filename = labelsFileName, 
            save_to_disk = saveToDisk
        )

    def boundedDelayLatencyCoding(
        self,
        beats,
        maximumDelay = 8,
        populationSize = 1,
        batchSize = 1024,
        device = torch.device("cuda"),
        countDataType = numpy.uint16
    ):
        """Their BoundedDelayLatencyCoding: the first half of latency coding. Each sample t is moved to step
        t + floor(maximumDelay x (1 - value)): the higher the sample, the earlier. Samples landing on the same step
        are counted.
        Takes: beats ([N, L] or [N, L, C], values in [0, 1]), maximumDelay (their Dmax), populationSize (copies of
        each channel; their pop_size), batchSize, device (where the values are first put), countDataType (type of
        the counts; their dtype_counts).
        Returns: counts [N, L + maximumDelay, C x populationSize].
        The checks call it with maximumDelay 64, one copy, batches of 1024, on the CPU."""
        return self.spikeCoding.BoundedDelayLatencyCoding(
            beats,
            Dmax = maximumDelay,
            pop_size = populationSize,
            batch_size = batchSize,
            device = device,
            dtype_counts = countDataType
        )

    def countsToBinaryPopulationRoundrobin(
        self, 
        counts, 
        labels = None, 
        channelsPerInput = 10, 
        outputDirectory = None, 
        spikeFileName = "latency_binary.dat", 
        labelsFileName = "labels.npy", 
        saveToDisk = True
    ):
        """Their counts_to_binary_population_roundrobin: the second half of latency coding. Each input channel gets
        channelsPerInput output channels and a pointer that goes round them: a count k at a step makes the next
        min(k, channelsPerInput) channels from the pointer spike, and moves the pointer on by k.
        Takes: counts ([N, L, C], from boundedDelayLatencyCoding), labels (saved when saveToDisk), channelsPerInput
        (their bin_pop), outputDirectory, spikeFileName, labelsFileName, saveToDisk.
        Returns: spikes, uint8 [N, L, C x channelsPerInput].
        The checks call it with 10 channels and no file."""
        return self.spikeCoding.counts_to_binary_population_roundrobin(
            counts, 
            labels = labels, 
            bin_pop = channelsPerInput, 
            out_dir = outputDirectory, 
            spike_filename = spikeFileName, 
            labels_filename = labelsFileName, 
            save_to_disk = saveToDisk
        )

    def seedEverything(self, seed = 2026, deterministic = False):
        """Their seed_everything: seeds Python's random, NumPy's global generator and PyTorch (CPU and every GPU),
        and sets PYTHONHASHSEED; with deterministic, also asks cuDNN for deterministic algorithms.
        Takes: seed, deterministic.
        Returns: nothing.
        The pipeline calls it with deterministic False just before liquidStateMachine3D builds a liquid, so the
        same seed gives the same liquid."""
        return self.reproducibility.seed_everything(seed, deterministic = deterministic)

    def numericalLabels(self, symbols):
        """Their Numerical_Labels: MIT-BIH beat symbols to their 11 label numbers: N 0, L 4, R 6, e 10, j 3,
        A 1, a 7, J 5, S 9, V 2, E 8 (any other symbol is an error).
        Takes: symbols (a sequence of one-letter strings).
        Returns: an integer array, one number per beat."""
        return self.crossValidationScript.Numerical_Labels(symbols)

    def shuffleData(self, beats, labels, records, seed = 42):
        """Their Shuffle_data: puts the beats in a random order. It seeds NumPy's global generator with seed (a side
        effect on everything that draws from it later) and takes one random permutation.
        Takes: beats (array, one row per beat), labels (one per beat; their sym), records (one per beat; their
        patient_ids), seed.
        Returns: (beats, labels as integers, records), all in the shuffled order.
        The pipeline passes beat numbers as the beats, so the first output is the permutation."""
        return self.crossValidationScript.Shuffle_data(beats, labels, records, seed = seed)

    def liquidStateMachine3D(
        self,
        inputChannels,
        inputProbability,
        inputWeightMean,
        betaExcitatory,
        betaInhibitory,
        dimensions,
        excitatoryFraction,
        timeStep,
        simulationSteps,
        connectionScales,
        connectionLambda,
        weightScale,
        recurrentWeightMeans,
        recurrentGain,
        synapticTimeConstant,
        device
    ):
        """Their LiquidStateMachine3D: builds the liquid of [1] when created, drawing from PyTorch's and NumPy's global
        generators (seed with seedEverything first):
          - input wiring: each channel reaches each neuron with probability inputProbability; weights Gamma with
            mean inputWeightMean (as their code passes it; correction 1 reads it as the mean), then rescaled so each
            neuron's input weights average inputWeightMean;
          - neurons on a grid of dimensions, excitatoryFraction of them excitatory, the types shuffled;
          - recurrent connections with probability C x exp(-(d / connectionLambda)^2) by type (connectionScales:
            "exc_exc", "exc_inh", "inh_exc", "inh_inh"), no self-connections; weights Gamma by type with means
            recurrentWeightMeans x weightScale (EE, EI, IE, II), divided by each neuron's fan-in, signed by the
            presynaptic type, times recurrentGain.
        timeStep and simulationSteps are only used by its own simulation, which the pipeline does not run;
        synapticTimeConstant is stored and not used.
        Takes: inputChannels (their input_size), inputProbability (P_in), inputWeightMean (mu_in), betaExcitatory,
        betaInhibitory (betaE, betaI), dimensions (reservoir_dim), excitatoryFraction (excit_ratio), timeStep (dt),
        simulationSteps (num_sim_steps), connectionScales (C_vals), connectionLambda (lambda_val), weightScale
        (scl_v), recurrentWeightMeans (mu_rsv), recurrentGain (g_rec), synapticTimeConstant (tau_syn), device.
        Returns: the liquid (a PyTorch module). The pipeline reads four of its attributes: input_rsv_weights
        (channels x neurons), rsv_weights (neurons x neurons, presynaptic x postsynaptic), is_excit (neurons,
        bool) and coords (neurons x 3 grid positions)."""
        return self.crossValidationScript.LiquidStateMachine3D(
            inputChannels, 
            inputProbability, 
            inputWeightMean, 
            betaExcitatory, 
            betaInhibitory, 
            dimensions, 
            excitatoryFraction, 
            timeStep, 
            simulationSteps, 
            connectionScales, 
            connectionLambda, 
            weightScale, 
            recurrentWeightMeans, 
            recurrentGain, 
            synapticTimeConstant, 
            device
        )
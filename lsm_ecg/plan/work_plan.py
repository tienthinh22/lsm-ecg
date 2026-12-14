"""The work (3.7, 3.8): every job of the plan and what it does.

    cal/<front end>             Maass's input size and gain for a front end of M1 or Q1            (GPU)
    <row>/<front end>/<split>   a model on one split: its liquids, its states, its readout fits    (GPU + CPU)
                                A1, B1, P1, M1, Q1 over their grids on the CV splits, and on the final split (DS1
                                -> DS2) at their picks only (stage 1); B2, P2, M2, Q2 at their parent's picks on
                                every split (stage 2)
    pick/<row>                  the two picks of A1, B1, P1, M1, Q1 from their CV runs             (CPU, any machine)
    refit/<row>/<fe>/<variant>  readouts refitted on the saved DS1 -> DS2 states at the picks: from<k>s (beats at
                                least k s into their record: 30 s for P1, P2, M1, M2; also 10, 20, 60 s for M1), no201
    memtest/<front end>         the memory test at Maass's scaling and at M1's settings, at M1's picks   (GPU)
    forget/<front end>          M1's forgetting time, at M1's picks                                  (GPU)
Q1 is Maass's liquid fed per beat (3.5), each beat from rest, 650 steps, over the per-beat grid with its own picks;
its liquid for a seed is M1's network with as many input channels as the encoding has, at its front end's own
calibration. Q2 is Q1 without loops. A job that needs a pick appears once the pick is done, and
until then a stand-in (no run) holds its place in the status. The plan is rebuilt from what is done.

WorkPlan is made of parts, one module each: plan_files (paths), front_ends, fits (readouts, picks, refits),
liquid_units (what both ways of feeding share), per_beat_units, streaming_units and maass_jobs. This module holds
what each row runs and the list of jobs."""
from lsm_ecg.config import config
from lsm_ecg.jobs import scheduling
from lsm_ecg.jobs.job import Job
from lsm_ecg.plan import plan
from lsm_ecg.plan.fits import Fits
from lsm_ecg.plan.front_ends import FrontEnds
from lsm_ecg.plan.liquid_units import LiquidUnits
from lsm_ecg.plan.maass_jobs import MaassJobs
from lsm_ecg.plan.per_beat_units import PerBeatUnits
from lsm_ecg.plan.plan_files import PlanFiles
from lsm_ecg.plan.streaming_units import StreamingUnits


class WorkPlan(PlanFiles, FrontEnds, Fits, LiquidUnits, PerBeatUnits, StreamingUnits, MaassJobs):
    """The plan's jobs and what each one does.

    The session makes one WorkPlan (Context) and asks it for jobs() whenever it needs the current plan: the list is
    rebuilt from the files on disk, so it grows as picks are done, and every process and machine that reads the same
    folder sees the same plan. Each job's run() does its whole part of the work (simulation, states, liquids) and
    queues its readout fits in the session's fit pool; the fit pool writes the job's marker once everything is there.

    Use it to:
        list the jobs (jobs()), for the job loop and the status table;
        run a stage's pieces directly in the checks and the benchmark (normalised(), streams(),
        runLiquidsStreaming(), calibrationPath(), ...).

    Contract:
        Requires: a Context with settings, heartbeatData, authorsCode, device, resultStore, fitPool and timings.
        Guarantees: jobs() depends only on the settings and the files on disk; a unit's share depends only on its own
            group of units (shareOfUnit), so it is the same on every machine. A job whose inputs are missing stops
            with an error naming the missing file; it needs no other order of calls.
        Thread safety: one thread uses it (the job loop's, or a check's); the fit tasks it queues only use the arrays
            handed to them."""

    def __init__(self, context):
        """The grid of each stage-1 row (SMOKE: smaller), its seeds, and the caches of the front-end parts."""
        self.context, self.settings, self.heartbeatData = context, context.settings, context.heartbeatData
        settings = self.settings
        self.gridOfRow = {
            "A1": settings.perBeatConfigurations,
            "B1": settings.perBeatConfigurations,
            "P1": tuple(sorted(settings.streamConfigurations)),
            "M1": tuple(sorted(settings.streamConfigurations)),
            "Q1": settings.perBeatConfigurations
        }
        withinSmokeRecords = lambda values: [
            value for value in values if not settings.smoke or value <= self.heartbeatData.smokeSeconds - 10
        ]
        dropVariant = [f"from{int(settings.dropSeconds)}s"] if withinSmokeRecords([settings.dropSeconds]) else []
        self.refitVariantsOfRow = {
            "P1": list(dropVariant),
            "P2": list(dropVariant),
            "M2": list(dropVariant),
            "M1": [
                f"from{int(value)}s" for value in
                sorted(withinSmokeRecords({settings.dropSeconds, *settings.otherCutoffs}))
            ]
        }
        self.frontEndCache = {}

    def seedsOf(self, row):
        """The liquid seeds of a row; A1 has no liquid, so one fit per configuration (seed None)."""
        return (None,) if row == "A1" else self.settings.seeds

    def picks(self, row):
        """The configurations the row's pick chose (3.7); the pick must be done."""
        return tuple(self.requiredJSON(self.picksPath(row))["configs"])

    def pickedRowOf(self, row):
        """The row whose picks a row runs at: itself (stage 1) or its parent (stage 2)."""
        return row if row in self.gridOfRow else config.PARENT_OF_ROW[row]

    def configurationsOf(self, row, split):
        """The configurations a row runs on a split: its grid on a CV split (stage 1); on the final split, and on
        every split of a control, the picks only (3.8)."""
        if (row in self.gridOfRow and split != "final"):
            return self.gridOfRow[row]
        return self.picks(self.pickedRowOf(row))

    def keepsLiquid(self, row, split):
        """Whether a unit saves its liquids for its control: B1's and P1's on every split (A_in is the split's), M1's
        and Q1's on the final split (one liquid for every split)."""
        return row in ("B1", "P1") or (row in config.SEED_ONLY_LIQUID_ROWS and split == "final")

    def calibrationFrontEnds(self):
        """The front ends Maass's liquid runs on: M1's grid and Q1's."""
        return config.frontEndsOf(set(self.gridOfRow["M1"]) | set(self.gridOfRow["Q1"]))

    def unitNeeds(self, row, frontEnd, split):
        """What a unit waits for: its front end's calibration (Maass's rows); a stage-1 row's final split, the row's
        picks; a control, its parent's picks and the parent's unit whose liquid it takes (M1's and Q1's final one)."""
        frontEndTag = config.frontEndTag(frontEnd)
        needs = [f"cal/{frontEndTag}"] if row in config.MAASS_ROWS else []
        if row in config.PARENT_OF_ROW:
            parent = config.PARENT_OF_ROW[row]
            parentSplit = "final" if parent in config.SEED_ONLY_LIQUID_ROWS else split
            needs += [f"pick/{parent}", f"{parent}/{frontEndTag}/{parentSplit}"]
        elif split == "final":
            needs.append(f"pick/{row}")
        return needs

    def unitFunction(self, row, frontEnd, split):
        """The function that runs a unit: A1's, a per-beat liquid's (B1, B2, Q1, Q2) or a streaming liquid's."""
        if row == "A1":
            return lambda: self.runA1(frontEnd, split)
        if row in ("B1", "B2", "Q1", "Q2"):
            return lambda: self.runPerBeat(row, frontEnd, split)
        return lambda: self.runStream(row, frontEnd, split)

    def unitJob(self, row, frontEnd, split, share):
        """A unit's job; lower priority numbers run first: A1 after the liquids' CV units, the controls after both,
        a final split after the CV splits."""
        priority = (3.0 if row == "A1" else 2.0 if row in self.gridOfRow else 4.0) + (0.5 if split == "final" else 0.0)
        return Job(
            f"{row}/{config.frontEndTag(frontEnd)}/{split}",
            share,
            priority,
            self.unitFunction(row, frontEnd, split),
            needs = self.unitNeeds(row, frontEnd, split)
        )

    def jobs(self):
        """The jobs of the plan as the files on disk stand. The calibrations and the stage-1 units on the CV splits are
        known from the start; the units at the picks (a stage-1 row's final split, a control's every split), the
        refits, the memory test and the forgetting time once the pick they depend on is done, a stand-in in their
        place until then. The units known from the start, and those at each row's picks, are each a group shared out
        among the machines by cost, largest first: a unit's share depends only on its own group, so it stays the same
        whichever other picks are done on a machine."""
        resultStore, settings = self.context.resultStore, self.settings
        unitCost = lambda row, split: plan.RELATIVE_GPU_COST_OF_ROW[row] * (2.0 if split == "final" else 1.0)
        splits, crossValidationSplits = settings.splitNames, settings.splitNames[1:]
        isPicked = lambda row: resultStore.isDone(f"pick/{self.pickedRowOf(row)}")
        splitsAtPicks = lambda row: ("final",) if row in self.gridOfRow else splits

        # The share of every unit: the units known from the start as one group, those at each done pick as another
        startUnits = [
            (plan.RELATIVE_GPU_COST_OF_CALIBRATION, ("cal", frontEnd, None)) for frontEnd in self.calibrationFrontEnds()
        ] + [
            (unitCost(row, split), (row, frontEnd, split)) for row in config.STAGE1_ROWS
            for frontEnd in config.frontEndsOf(self.gridOfRow[row]) for split in crossValidationSplits
        ]
        shareOfUnit = scheduling.longestFirstShares(startUnits, settings.shareCount)
        for pickedRow in config.STAGE1_ROWS:
            if isPicked(pickedRow):
                unitsAtPicks = [
                    (unitCost(row, split), (row, frontEnd, split)) for row in config.ROWS
                    if self.pickedRowOf(row) == pickedRow for frontEnd in config.frontEndsOf(self.picks(pickedRow))
                    for split in splitsAtPicks(row)
                ]
                shareOfUnit.update(scheduling.longestFirstShares(unitsAtPicks, settings.shareCount))
        standIn = lambda label, pickedRow: Job(
            f"{label}(at {pickedRow}'s picks)",
            "ANY",
            9.0,
            None,
            needs = [f"pick/{pickedRow}"]
        )

        # The calibrations, the stage-1 units on the CV splits, and the picks
        jobs = []
        for frontEnd in self.calibrationFrontEnds():
            jobs.append(
                Job(
                    f"cal/{config.frontEndTag(frontEnd)}",
                    shareOfUnit[("cal", frontEnd, None)],
                    1.0,
                    (lambda calibrated = frontEnd: self.runCalibration(calibrated))
                )
            )
        for row in config.STAGE1_ROWS:
            for frontEnd in config.frontEndsOf(self.gridOfRow[row]):
                for split in crossValidationSplits:
                    jobs.append(self.unitJob(row, frontEnd, split, shareOfUnit[(row, frontEnd, split)]))
            jobs.append(
                Job(
                    f"pick/{row}",
                    "ANY",
                    0.0,
                    (
                        lambda pickedRow = row: (
                            self.computePicks(pickedRow),
                            self.context.fitPool.close(f"pick/{pickedRow}")
                        )
                    ),
                    needs = [
                        f"{row}/{config.frontEndTag(frontEnd)}/{split}"
                        for frontEnd in config.frontEndsOf(self.gridOfRow[row]) for split in crossValidationSplits
                    ],
                    usesGPU = False
                )
            )

        # The units at the picks: a stage-1 row's final split, a control's every split
        for row in config.ROWS:
            pickedRow = self.pickedRowOf(row)
            if not isPicked(row):
                jobs.append(standIn(f"{row}/final " if row in self.gridOfRow else f"{row}/", pickedRow))
                continue
            for frontEnd in config.frontEndsOf(self.picks(pickedRow)):
                for split in splitsAtPicks(row):
                    jobs.append(self.unitJob(row, frontEnd, split, shareOfUnit[(row, frontEnd, split)]))

        # The refits on the saved DS1 -> DS2 states, on the machine that made them
        for row in config.ROWS:
            pickedRow = self.pickedRowOf(row)
            for variant in self.refitVariantsOfRow.get(row, []) + ["no201"]:
                if not isPicked(row):
                    jobs.append(standIn(f"refit/{row}/{variant} ", pickedRow))
                    continue
                for frontEnd in config.frontEndsOf(self.picks(pickedRow)):
                    frontEndTag = config.frontEndTag(frontEnd)
                    jobs.append(
                        Job(
                            f"refit/{row}/{frontEndTag}/{variant}",
                            shareOfUnit[(row, frontEnd, "final")],
                            0.5,
                            (
                                lambda refitRow = row, refitFrontEnd = frontEnd, refitVariant = variant:
                                self.runRefit(refitRow, refitFrontEnd, refitVariant)
                            ),
                            needs = [f"{row}/{frontEndTag}/final"],
                            needsFiles = [] if row == "A1" else [
                                self.statePath(row, frontEnd, seed, setName) for seed in settings.seeds
                                for setName in ("DS1", "DS2")
                            ],
                            usesGPU = False
                        )
                    )

        # The memory test and the forgetting time, at M1's picks
        if not isPicked("M1"):
            jobs += [standIn("memtest/", "M1"), standIn("forget/", "M1")]
        else:
            for frontEnd in config.frontEndsOf(self.picks("M1")):
                frontEndTag, share = config.frontEndTag(frontEnd), shareOfUnit[("M1", frontEnd, "final")]
                jobs.append(
                    Job(
                        f"memtest/{frontEndTag}",
                        share,
                        6.0,
                        (lambda tested = frontEnd: self.runMemoryTest(tested)),
                        needs = [f"cal/{frontEndTag}", f"M1/{frontEndTag}/final"]
                    )
                )
                jobs.append(
                    Job(
                        f"forget/{frontEndTag}",
                        share,
                        6.5,
                        (lambda tested = frontEnd: self.runForgettingTime(tested)),
                        needs = [f"cal/{frontEndTag}"]
                    )
                )
        return jobs

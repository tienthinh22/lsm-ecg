"""What the export folder holds: its README, and the beat groups the export summarises by (3.8): a beat's position in
its record and its place in the SVEB runs."""
POSITIONS = ("first 10 s", "10-30 s", "30 s or more")
RUN_GROUPS = (
    "SVEB, first of a run",
    "SVEB, second of a run",
    "SVEB, third or later",
    "N, after an SVEB beat",
    "N, after a normal beat"
)
RUN_SPLITS = (("SVEB, 3rd-9th of a run", 3, 9), ("SVEB, 10th or later", 10, 10 ** 9))


README = """# Export

Rebuilt from the saved files at the end of every session and in merge mode. Nothing here is a statistic or a rule.

* `results.csv`: one line per row (A1, B1, P1, M1 and Q1, Maass's liquid fed per beat; B2, P2, M2, Q2 without
  loops), configuration, seed, training set and test set.
  `train`: `cv-r<rep>f<fold>` (test `val`: the split's held-out DS1 beats; every configuration of the grid), `DS1`
  (at the picks; tests DS2, DS2 without record 202, without 232, and DS2 from 10 / 20 / 30 / 60 s into each record),
  `DS1-from<k>s` (refit on DS1 beats at least k s into their record; test DS2 from k s), `DS1-no201` (refit without
  record 201; tests DS2, without 202, without 232). Per class F1, recall, precision, specificity, support and
  one-vs-rest AUC of the readout's scores; macro F1, recall, precision and AUC; accuracy; the confusion matrix (rows:
  true N, SVEB, VEB).
* `../fits/<fit>.npz`: every fit's predictions and scores with the beat rows (`eval_index`: DS1 for CV, else DS2); for
  the fits on DS1 also the readout (scaler mean and scale, coefficients, intercepts).
* `picks.json`: the two picks of A1, B1, P1, M1 and Q1 from their CV runs, with the per-run scores.
* `beats_DS1.csv`, `beats_DS2.csv`: per beat (row = the index used everywhere): record, R sample, label, symbol, RR before
  it, local mean RR (up to 10 intervals), the record's median RR, position in its record (first 10 s, 10-30 s, 30 s or
  more), place in the SVEB runs (`run_group`, `run_position`: an SVEB beat's place in its run, 0 for other beats), and
  for every streaming row, front end and seed the total spike count over its 32 windows (`activity_*`).
* `early_class_counts.csv`, `early_activity.csv`, `early_scores.csv`: the checks of the drop-30 s refit (3.8): beats
  per class before and from each cut-off; the activity and the SVEB score percentile (4.1.2; per fit) summarised by
  records x position x class, and record 232's beats by their place in its runs (all, and 30 s or more in).
* `liquids.csv`: per liquid (final split): firing rate, by neuron type, silent share, A_in, settings.
* `maass_calibration.json`, `memory_test.json`, `forgetting_time.json`, keyed by front end: Maass's input size and
  gain for every front end of M1 and Q1, with the gain sweep; the memory test at Maass's scaling and at M1's settings
  and M1's forgetting time, at M1's picks.
* `checks.json`, `benchmark.json`: the checks of 3.9 and the benchmark of every machine.
* `status.md`: what is done, ready and waiting (and on what), per share.
* `../states/`: the liquid states of every DS1 -> DS2 model, for refits without simulating again.
"""

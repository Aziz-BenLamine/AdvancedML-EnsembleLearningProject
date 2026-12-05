# Results — plain-language guide

These are small, generated CSV tables—not models or raw patient records. They
store the experiment's scores so they can be inspected without running the
whole comparison again.

## What each file contains

- **`metrics_corrected.csv`** — the full comparison: 4 methods × 13 included
  binary datasets (52 rows). It includes the six test metrics, five-fold
  cross-validation averages and standard deviations, and the selected settings.
- **`best_counts_corrected.csv`** — for each metric, how many datasets each
  method scored highest on. Ties can give more than one method a win.
- **`rpi_corrected.csv`** — the Relative Performance Index summary. It compares
  how far each method's scores are above the lowest score across datasets;
  higher means stronger overall relative performance in this project's
  calculation.

## Do we need this folder?

- The **clinical prediction page does not need these CSVs**; it uses saved
  models from `models/`.
- The **Research dashboard needs `metrics_corrected.csv`** to show its
  comparison table and chart. If that file is missing, regenerate it.
- The best-count and RPI CSVs are useful saved summaries, but the app does not
  currently read them directly.

Regenerate the files from the project folder with:

```bash
python -m src.train
```

That command runs the standard comparison and saves the stacking models. The
slower tuned comparison can also be run with:

```bash
python -m src.evaluate
```

Both commands write to the same `*_corrected.csv` filenames, so the last run
replaces the previous results. Keep these files if you want the Research page
to work immediately without rerunning training/evaluation; otherwise, they can
be deleted and regenerated.

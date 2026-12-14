# GRASP simulation benchmark

This repository accompanies the categorical-factor simulation benchmark of nine feature-selection methods. It generates datasets with known model-term support, selects features using training data, evaluates support recovery and test-set prediction, and draws the six-panel figure in our manuscript.

## Installation

The benchmark uses Python 3.9 and R 4.5 on Linux.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install the R packages `ggplot2`, `patchwork`, `ggrepel`, `yaml`, and `pdftools`. PDF export uses Cairo and installed Times New Roman regular, bold, and italic fonts.

### AFS dependency

AFS was introduced by Gui, Ge, and Hu in *AFS: An Attention-based Mechanism
for Supervised Feature Selection* (AAAI 2019). Its source is maintained by
the original authors at [upup123/AAAI-2019-AFS](https://github.com/upup123/AAAI-2019-AFS).
The AFS source files are not distributed with this repository. Before running
the complete nine-method benchmark, obtain them directly from the authors:

```bash
python code/prepare_afs.py
```

This command downloads only `model.py` and `utils.py` from upstream commit
`6e16db77f5ac2c5ad9fe031b2b5b11624236c54c` and prepares them under
`compare_model/AAAI-2019-AFS-master/`, which is excluded from Git tracking.
The preparation retains the TensorFlow compatibility changes used in this
benchmark: TensorFlow 1 graph APIs through `tf.compat.v1`, the Keras L2
regularizer, flat optimizer variable lists, and configurable test sessions.
It also omits the unused matplotlib example helper. These changes are needed
because the unmodified upstream files use older TensorFlow APIs.

To run a subset without AFS, specify methods explicitly, for example
`--methods GRASP_GAMMA2 LASSO`. 

## Running the benchmark

All settings are in `simulation_config.yml`. The formal design contains 24 conditions with three independent replicates: 72 datasets and 648 selections. Each selected feature set is evaluated using a logistic regression (LR) model with fixed settings. Each dataset also has an all-features LR and an oracle-probability reference.

```bash
python code/run_simulation.py --workers 3 --output results/formal
python code/run_simulation.py --workers 3 --resume --output results/formal
python code/run_simulation.py --aggregate-only --output results/formal
```

Use `--scenario`, `--replicate`, `--max-tasks`, and `--methods` to select work:

```bash
python code/run_simulation.py --scenario A_rho050_risk025 --replicate 1 --methods GRASP_GAMMA2 LASSO --output results/subset
```

`--resume` reuses readable completed selection and readout files. If a selection succeeded but its LR readout failed or is missing, only the readout is repeated. Failed methods are reported and the remaining methods continue. A command returns a nonzero exit code if any requested computation fails. Use a new output directory after changing scientific settings. Run one simulation or aggregation command per output directory at a time; `--workers` controls parallel datasets within that command.


## Simulation design

The signal structures adapt the categorical-factor benchmark of Meier, van de Geer, and Buhlmann (2008), *The group lasso for logistic regression*, doi:10.1111/j.1467-9868.2007.00627.x. Nine four-level factors are generated from correlated Gaussian variables and encoded using sum-to-zero contrasts. Nine main effects and 36 two-factor interactions form 45 model-term groups and 351 columns.

Settings A-D have 3, 15, 15, and 19 true terms. A/B use 500 training and 500 test observations; C/D use 1000 each. Correlations are 0, 0.2, and 0.5; target Bayes risks are 0.15 and 0.25. Fixed independent random streams and blockwise Monte Carlo calibration determine the signal scale.

## Outputs

Each `tasks/<task_id>/data/` directory contains training and test data, true probabilities, true model terms, and the column-to-term mapping. `methods/<method>/` contains selected columns, selector diagnostics, selection metrics, test predictions, and readout metrics. `reference/` contains all-features and oracle results.

The resulting tables are:

- `selection_metrics.csv`: replicate-level model-term recovery.
- `prediction_metrics.csv`: replicate-level LR performance.
- `reference_metrics.csv`: all-features LR and oracle performance.
- `status.csv`: selection and readout completion by task and method.
- `summary.csv`: Monte Carlo summaries of all metrics.

## Plotting

```bash
Rscript --vanilla code/plot_heatmap.R --result-dir results/formal
```

The default output is `<result-dir>/figures`. Panels a-d show condition-level support F1 and setting means. Panel e compares overall recovery with test LR AUROC. Panel f shows setting-level F1 ranges and mean condition ranks. Rows are ordered by equally weighted mean F1 over conditions; GRASP is highlighted by its method ID. Preliminary figures use available conditions and adapt the prediction-panel axes when needed.


## Code and license

`code/run_simulation.py` handles execution and resumption, `data_generation.py` generates the data, `feature_selection.py` implements the selectors, `solver.py` fits regularized logistic models, `metrics.py` summarizes results, and `plot_heatmap.R` creates the figure.

`compare_model/stability_selection/` contains the stability-selection implementation and its accompanying license notices. AFS is obtained separately from the original authors as described above. The repository MIT license applies to project-authored code; third-party components remain subject to their own terms.

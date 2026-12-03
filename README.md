# BAC-PINN reproducibility package

Version 2.1.0 accompanies the revised English manuscript and its software appendix.
The model is a dimensionless synthetic benchmark. This revision adds a conceptual
biological illustration and improves manuscript and reproduction documentation.
The computational model and recorded v2.0.0 numerical results are unchanged.

## Reproduce the study

Use Python 3.11 or later with the pinned dependencies. From this directory:

```sh
python -m pip install -r requirements.txt
python run.py
python inverse.py
python extra.py
python extended.py
python manuscript.py
```

The first four scripts overwrite archived outputs. Use a separate extracted copy
if you want to retain the original logs, CSV files, and numerical arrays. The
neural runs use CPU PyTorch and seeds 11, 22, and 33. Wall-clock timings and
floating-point behavior depend on the environment. See `results/config.json`
for the archived forward configuration.

For an editorial rebuild using the archived numerical results, run
`python manuscript.py` directly after installing the dependencies. It writes
`BAC_PINN_Manuscript.docx`. The conceptual illustration is supplied as
`figures/host_tissue_illustration.png`.

| Entry point | Main artifacts |
| --- | --- |
| `run.py` | Mesh checks, forward metrics, residual history, reference arrays, predictions, profile and error plots |
| `inverse.py` | Synthetic observations and 18 inverse fits |
| `extra.py` | Damage indicator errors and the architecture figure |
| `extended.py` | 45 finite-volume penalty-sweep fits, 24 factorial forward runs, and corresponding plots |
| `manuscript.py` | Revised Word manuscript and the software appendix |
| `editorial.py` | Manuscript revisions and insertion of the biological illustration |
| `common.py` | Shared reference solver, neural network and residual routines used by inverse and extended experiments |

## Read the archived results

- `results/forward.csv` records 12 original runs.
- `results/inverse.csv` records 18 original fits.
- `results/regularization.csv` records 45 fits using five fixed penalties.
- `results/factorial.csv` records eight configurations across three seeds.
- `results/mesh.csv`, `results/damage.csv` and `results/history.csv` contain
  reference checks and diagnostics.
- `results/observations.csv` and the two NPZ files hold the synthetic observations,
  numerical reference and neural predictions.

The penalty sweep uses the known synthetic coefficients to interpret sensitivity.
The experiment does not demonstrate prospective penalty selection or biological
calibration. See Appendix A for the mapping between scripts and manuscript exhibits.

## Version 2.2.0

Two additional conceptual panels illustrate the virtual sampling protocol and the
interpretation of the modeled tissue-integrity variable. Neither panel depicts
microscopy, an intervention, or a biological trial. See Figures 7–8 in the
manuscript. The numerical evidence remains in the archived CSV and NPZ files.

Download the complete package, including the Word manuscript, illustrations, observations and numerical arrays, from [GitHub Releases](https://github.com/hssnkd1/BAC-PINN/releases).

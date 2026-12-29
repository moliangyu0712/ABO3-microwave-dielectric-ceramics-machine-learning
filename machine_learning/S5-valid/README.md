# Figure 7 | External validation on G3

Run `python machine_learning/S5-valid/fig7.py` from the repository root. Install `openpyxl`, `numpy`, `matplotlib` and `Pillow` for Python, and `e1071` and `Metrics` for R. Supply `--rscript PATH` if `Rscript` is outside the system path. Arial gives the original typography. Use `--out DIRECTORY` to choose another results folder.

The Python script reads G2 and G3 from the repository's `data.xlsx`, preserves row order, and maps G3 `Qf` to `targ`. It exports just `targ, ppv, cv, pfi, t, d` and runs `svr_valid.R`. To reuse exported inputs, run `Rscript --vanilla machine_learning/S5-valid/svr_valid.R DIRECTORY`, then `python machine_learning/S5-valid/fig7.py --out DIRECTORY --plot-only`.

The radial SVR uses gamma = 1 and C = 8, as selected in the five-descriptor G2 grid search. For seeds 1 through 1,000, it samples floor(0.7 × n) distinct G2 rows (157 of 225) and predicts the same 30 G3 rows. This validation step uses a fixed training size. S4 independently assigns rows to training or test subsets, so its training size varies. G3 is never used to select hyperparameters.

The default `output` folder contains the two input CSVs, the full prediction matrix, the mean predictions, `r2_test.csv`, `Fig7_points.csv` and the TIFF and PNG figures. Each point represents one composition. The vertical bars span one sample standard deviation on either side of the mean. R² is 1 − SSE/SST across the 30 means. With the workbook at commit `e500833`, R 4.5.2 and e1071 1.7-17, the expected R² is 0.6099382 and RMSE is 16,718.76 GHz. A changed workbook or row order may give different results.

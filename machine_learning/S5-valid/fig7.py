from pathlib import Path
import argparse
import csv
import subprocess

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
FEATURES = ["ppv", "cv", "pfi", "t", "d"]


def prepare(workbook, folder):
    """Preserve workbook row order and numeric precision for seeded resampling."""
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        for group, target, filename in [("G2", "targ", "targ~ppv+cv+pfi+t+d.csv"),
                                        ("G3", "Qf", "G3.csv")]:
            rows = iter(book[group].values)
            header = next(rows)
            indexes = [header.index(k) for k in [target] + FEATURES]
            values = [[row[i] for i in indexes] for row in rows if any(v is not None for v in row)]
            if not values or not np.isfinite(np.asarray(values, dtype=float)).all():
                raise ValueError(f"Check missing or nonnumeric fields in {group}")
            with (folder / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["targ"] + FEATURES)
                writer.writerows(values)
    finally:
        book.close()


def plot(folder):
    actual, mean = np.loadtxt(folder / "pred_test_validation_mean.csv", delimiter=",", skiprows=1).T
    draws = np.loadtxt(folder / "pred_test_validation_pred.csv", delimiter=",", skiprows=1)
    if draws.shape != (actual.size, 1000) or not np.isfinite(draws).all():
        raise ValueError("Expected 1,000 finite predictions per validation sample")
    np.testing.assert_allclose(mean, draws.mean(axis=1), rtol=0, atol=1e-6)
    sd = draws.std(axis=1, ddof=1)
    r2 = 1 - np.sum((actual - mean)**2) / np.sum((actual - actual.mean())**2)
    rmse = np.sqrt(np.mean((actual - mean)**2))
    with (folder / "r2_test.csv").open(encoding="utf-8-sig") as stream:
        result = next(csv.DictReader(stream))
    np.testing.assert_allclose([r2, rmse], [float(result["R2"]), float(result["RMSE"])], rtol=1e-10)
    np.savetxt(folder / "Fig7_points.csv", np.column_stack((actual, mean, sd)),
               header="Actual_GHz,Mean_Prediction_GHz,SD_GHz", comments="", delimiter=",", fmt="%.15g")
    family = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "Liberation Sans"
    if not any(f.name == family for f in font_manager.fontManager.ttflist):
        family = "DejaVu Sans"
    mpl.rcParams.update({"font.family": family, "mathtext.fontset": "custom",
                         "mathtext.rm": family, "mathtext.it": family + ":italic",
                         "mathtext.bf": family + ":bold", "mathtext.default": "rm",
                         "mathtext.cal": family, "mathtext.sf": family, "mathtext.tt": family,
                         "axes.linewidth": 0.39, "grid.linewidth": 0.39,
                         "lines.dashed_pattern": [3.7, 1.6], "patch.linewidth": 0.5})
    # Physical dimensions of the submitted TIFF, 2,126 by 2,128 pixels at 600 dpi.
    fig = plt.figure(figsize=(2126 / 600, 2128 / 600), dpi=600)
    ax = fig.add_axes([309 / 2126, 329 / 2128, 1744 / 2126, 1744 / 2128])
    k = 0.478
    x, y, err = actual / 1e4, mean / 1e4, sd / 1e4
    ax.errorbar(x, y, yerr=err, fmt="none", ecolor="#e65100", elinewidth=1.5*k,
                capsize=6*k, capthick=1.5*k, zorder=2)
    ax.scatter(x, y, facecolors="#ffb74d", edgecolors="#e65100", s=120*k*k,
               linewidths=2*k, alpha=0.7, zorder=3, label="Validation")
    ax.plot([0, 12], [0, 12], color="green", linestyle="--", linewidth=1.8*k, zorder=1)
    ax.legend(loc="upper left", fontsize=28*k, framealpha=0.8)
    ax.text(0.5, 0.05, rf"$\mathit{{R}}^2$ = {r2:.4f}", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=28*k)
    ax.set(xlim=(0, 12), ylim=(0, 12), xticks=range(0, 13, 3), yticks=range(0, 13, 3))
    ax.tick_params(axis="both", labelsize=30*k, length=3.5*k, width=.8*k, pad=3.5*k)
    ax.grid(alpha=0.3, linestyle="--", dashes=(2, 1.2))
    # Align the subscript and the unit exponent with the original typesetting.
    def axis_title(vertical, subscript):
        parts = [("Q", 0, 0, 14, "italic"), ("×", 32, 0, 14, "normal"),
                 ("f", 55, 0, 14, "italic"), (subscript, 68, -10, 8, "normal"),
                 ("(10", 125, 0, 14, "normal"), ("4", 183, 12, 8, "normal"),
                 (" GHz)", 196, 0, 14, "normal")]
        for text, offset, up, size, style in parts:
            if vertical:
                xx, yy, angle = (33 - up) / 719.3, (247 + offset) / 720, 90
            else:
                xx, yy, angle = (244 + offset) / 719.3, (14 + up) / 720, 0
            fig.text(xx, yy, text, ha="left", va="baseline", rotation=angle,
                     rotation_mode="anchor", fontsize=size, fontstyle=style)

    axis_title(False, "EXP")
    axis_title(True, "pred")
    for suffix in ("png", "tif"):
        fig.savefig(folder / ("Fig.7." + suffix), dpi=600, facecolor="white")
    plt.close(fig)
    print(f"G3: n={actual.size}, R2={r2:.10f}, RMSE={rmse:.4f} GHz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the G2 SVR and reproduce the G3 validation plot.")
    parser.add_argument("--workbook", type=Path, default=HERE.parents[1] / "data.xlsx")
    parser.add_argument("--out", type=Path, default=HERE / "output")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--plot-only", action="store_true", help="Plot existing R outputs in --out")
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        prepare(args.workbook, folder)
        subprocess.run([args.rscript, "--vanilla", str(HERE / "svr_valid.R"), str(folder)], check=True)
    plot(folder)

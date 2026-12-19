"""Plots and PDFs for the global PCA results."""

from itertools import combinations
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from PIL import Image
import numpy as np
import pandas as pd

import pca
from shared import ROBOT_METADATA


# --- 1. Figures from saved estimates ---


COLORS = {"RealMovement": "#245B80", "Imagined": "#B97135", "Observed": "#79599A"}
LABELS = {"RealMovement": "Real", "Imagined": "Imagined", "Observed": "Observed"}
BAND_LABELS = {"Delta": "Delta", "Beta": "Beta", "HG": "High gamma"}
FIGURES = pca.RESULTS / "figures"
PLOT_STYLE = {
    "font.family": "Liberation Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}
plt.rcParams.update(PLOT_STYLE)


def endpoints(task, cohort="original"):
    table = pd.read_csv(
        pca.output_folder(task, cohort) / "crossnobis/endpoints.csv", dtype={"Day": str}
    )
    view = "State3Endpoint" if task == "Grasp" else "ActualEndpoint"
    table = table[table.View.eq(view)].copy()
    total = table.SharedChange + table.SpecificChange
    table["SpecificShare"] = table.SpecificChange / total
    table["SharedShare"] = table.SharedChange / total
    table["NormalizedChange"] = table.Change / (
        table.Beginning.abs() + table.Endpoint.abs()
    )
    return table


def pick(table, paradigm, band, scope="Pooled"):
    return table[
        table.Paradigm.eq(paradigm) & table.Band.eq(band) & table.Scope.eq(scope)
    ].copy()


def load_test_table(name, cohort="original"):
    return pd.read_csv(pca.RESULTS / "statistics" / cohort / f"{name}.csv")


def p_text(p):
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout(pad=0.8)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=210, bbox_inches="tight")
    plt.close(fig)
    return path


def style(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="gray", lw=0.6)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)


def endpoint_panel(task, band, kind):
    table = endpoints(task)
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for i, paradigm in enumerate(pca.PARADIGMS[task]):
        pooled = pick(table, paradigm, band).iloc[0]
        color, label = COLORS[paradigm], LABELS[paradigm]
        if kind == "separation":
            ax.plot(
                [0, 1],
                [pooled.Beginning, pooled.Endpoint],
                "o-",
                lw=1.6,
                color=color,
                label=label,
            )
        elif kind == "days":
            rows = pick(table, paradigm, band, "Day")
            ax.scatter(
                i + np.linspace(-0.12, 0.12, len(rows)),
                rows.NormalizedChange,
                color=color,
                alpha=0.6,
                s=19,
            )
            ax.scatter(
                i,
                pooled.NormalizedChange,
                marker="D",
                color=color,
                edgecolor="black",
                lw=0.4,
                s=48,
            )
        else:
            ax.bar(
                i - 0.17,
                100 * pooled.SharedShare,
                width=0.32,
                color="#BEC8CF",
                label="Shared" if i == 0 else None,
            )
            ax.bar(
                i + 0.17,
                100 * pooled.SpecificShare,
                width=0.32,
                color="#245B80",
                label="Specific" if i == 0 else None,
            )
    if kind == "separation":
        ax.set_xticks([0, 1], ["Beginning", "Actual end"])
        ax.set_xlim(-0.15, 1.15)
        ax.legend(loc="best")
        ylabel = "Mean pair crossnobis / 227"
    else:
        ax.set_xticks(
            range(len(pca.PARADIGMS[task])), [LABELS[p] for p in pca.PARADIGMS[task]]
        )
        if kind == "days":
            ax.set_ylim(-1.05, 1.05)
            ylabel = "Normalized separation change"
        else:
            ax.set_ylim(-6, 110)
            ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
            ylabel = "Pooled change share (%)"
    style(ax, ylabel)
    return save(fig, f"{task}_{band}_{kind}")


def comparison_panel(paradigm, band, metric):
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    all_values = []
    for i, task in enumerate(["Grasp", "Robot"]):
        table = pick(endpoints(task), paradigm, band, "Day")
        values = table[metric].to_numpy() * (100 if metric.endswith("Share") else 1)
        all_values.extend(values)
        color = ["#B97135", "#245B80"][i]
        ax.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, color=color, s=25)
        ax.plot([i - 0.2, i + 0.2], [np.median(values)] * 2, color=color, lw=2)
    ax.set_xticks([0, 1], ["Grasp", "Robot"])
    ax.set_xlim(-0.5, 1.5)
    if metric.endswith("Share"):
        # Signed crossvalidated shares can extend outside physical percentages.
        ax.set_ylim(min(-6, min(all_values) - 5), max(106, max(all_values) + 5))
    else:
        ax.set_ylim(-1.05, 1.05)
    style(
        ax,
        (
            "Action-specific share (%)"
            if metric == "SpecificShare"
            else (
                "Shared share (%)"
                if metric == "SharedShare"
                else "Normalized separation change"
            )
        ),
    )
    return save(fig, f"comparison_{paradigm}_{band}_{metric}")


def window_panel(task, band, metric, kind="FromStart"):
    name = "time" if metric == "separation" else "endpoints"
    table = pd.read_csv(
        pca.RESULTS / "windows" / pca.FOLDERS[task] / f"{name}.csv", dtype={"Day": str}
    )
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for paradigm in pca.PARADIGMS[task]:
        for scope, linestyle in [("Pooled", "-"), ("EqualDay", "--")]:
            rows = pick(table, paradigm, band, scope)
            if metric == "separation":
                rows = rows[rows.Window.lt(6)] if task == "Robot" else rows
                rows = rows.sort_values("Window")
                x, y = rows.Seconds.to_numpy(), rows.Distance.to_numpy()
            else:
                rows = rows[rows.Kind.eq(kind)].sort_values("ToWindow")
                x = (rows.ToStartFrame + rows.ToStopFrameExclusive - 1).to_numpy() / 50
                y = rows[
                    "SharedChange" if metric == "shared" else "SpecificChange"
                ].to_numpy()
                if kind == "FromStart":
                    first = (
                        rows.iloc[0].FromStartFrame
                        + rows.iloc[0].FromStopFrameExclusive
                        - 1
                    ) / 50
                    x, y = np.r_[first, x], np.r_[0.0, y]
            ax.plot(
                x,
                y,
                linestyle,
                color=COLORS[paradigm],
                marker="o" if scope == "Pooled" else None,
                ms=2.5,
                lw=1.4,
                label=LABELS[paradigm] if scope == "Pooled" else None,
            )
    ax.set_xlabel("State-3 window center (s)")
    labels = {
        "shared": "Shared change / 227",
        "specific": "Specific change / 227",
        "separation": "Pair separation / 227",
    }
    style(ax, labels[metric])
    ax.margins(y=0.25)
    ax.legend(loc="best")
    return save(fig, f"window_{task}_{band}_{metric}_{kind}")


def pair_matrix(task, paradigm, band):
    table = load_test_table("pair_tests")
    table = table[
        table.Task.eq(task) & table.Paradigm.eq(paradigm) & table.Band.eq(band)
    ]
    count = 6 if task == "Grasp" else 7
    ids = list(range(6)) if task == "Grasp" else list(range(1, 8))
    values = np.full((count, count), np.nan)
    for r in table.itertuples():
        values[ids.index(r.Action1), ids.index(r.Action2)] = (
            0 if r.SignPHolm >= 0.05 else 1 if r.Increasing > r.Days / 2 else -1
        )
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    ax.imshow(
        values, cmap=ListedColormap(["#B97135", "#E5E8EA", "#245B80"]), vmin=-1, vmax=1
    )
    labels = [pca.GRASP_NAMES[i] for i in ids] if task == "Grasp" else ids
    ax.set_xticks(range(count), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(count), labels, fontsize=8)
    for i, j in combinations(range(count), 2):
        ax.text(
            j,
            i,
            "+" if values[i, j] == 1 else "−" if values[i, j] == -1 else "·",
            ha="center",
            va="center",
            fontsize=10,
        )
    return save(fig, f"pairs_{task}_{paradigm}_{band}")


def geometry_panel(task, paradigm, band="HG"):
    path = pca.output_folder(task) / "trial_windows" / paradigm / f"{band}.npz"
    with np.load(path) as saved:
        vectors, labels = saved["vectors"], saved["labels"]
    fig = plt.figure(figsize=(3.3, 3.1))
    ax = fig.add_subplot(111, projection="3d")
    for i, target in enumerate(np.unique(labels)):
        selected = vectors[labels == target]
        start, stop = selected[:, 0, :3].mean(axis=0), selected[:, -1, :3].mean(axis=0)
        color = plt.cm.tab10(i)
        ax.plot(*np.stack([start, stop]).T, color=color, lw=1.5)
        ax.scatter(*start, color=color, marker="o", s=22)
        ax.scatter(
            *stop,
            color=color,
            marker="s",
            s=22,
            label=pca.GRASP_NAMES[target] if task == "Grasp" else str(target),
        )
    ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3")
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper left", ncol=2)
    return save(fig, f"geometry_{task}_{paradigm}_{band}")


def full_state_panel():
    table = pd.read_csv(pca.output_folder("Robot") / "crossnobis/extras.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 4.8))
    for row, paradigm in enumerate(pca.PARADIGMS["Robot"]):
        for col, band in enumerate(pca.BANDS):
            ax = axes[row, col]
            q = table[
                table.Paradigm.eq(paradigm)
                & table.Band.eq(band)
                & table.Group.eq("OnsetFull")
            ].copy()
            q.loc[q.Products.lt(30), "Distance"] = np.nan
            z = q.groupby("Window").agg(
                Distance=("Distance", "mean"),
                Pairs=("Distance", "count"),
                Trials=("Trials", "max"),
            )
            z.loc[z.Pairs.lt(21), "Distance"] = np.nan
            x = (z.index.to_numpy() * 5 + 4.5) / 25
            ax.plot(x, z.Distance, color=COLORS[paradigm])
            ax.axvline(1.4, color="gray", ls="--", lw=0.7)
            ax.set(
                title=f"{LABELS[paradigm]} | {BAND_LABELS[band]}",
                xlabel="State-3 time (s)",
                ylabel="Crossnobis / 227",
            )
            twin = ax.twinx()
            twin.plot(x, z.Trials, color="gray", ls=":", lw=0.8)
            twin.set_ylabel("Trials", fontsize=8)
            ax.tick_params(labelsize=8)
            twin.tick_params(labelsize=7)
    return save(fig, "Robot_full_state3")


def sensitivity_panel(cohort, band="HG"):
    table = pick(endpoints("Grasp", cohort), "Imagined", band, "Day").sort_values("Day")
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    ax.bar(range(len(table)), table.NormalizedChange, color="#245B80", width=0.6)
    ax.set_xticks(
        range(len(table)),
        [str(x)[4:6] + "/" + str(x)[6:8] for x in table.Day],
        rotation=40,
        ha="right",
    )
    ax.set_ylim(-1.05, 1.05)
    style(ax, "Normalized separation change")
    return save(fig, f"sensitivity_{cohort}_{band}")


def condition_panel(task, paradigm, band, kind):
    table = endpoints(task)
    pooled = pick(table, paradigm, band).iloc[0]
    days = pick(table, paradigm, band, "Day").sort_values("Day")
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    color = COLORS[paradigm]
    if kind == "separation":
        ax.plot([0, 1], [pooled.Beginning, pooled.Endpoint], "o-", color=color)
        ax.set_xticks([0, 1], ["Beginning", "Actual end"])
        style(ax, "Mean pair crossnobis / 227")
    elif kind == "ordered":
        values = np.sort(days.NormalizedChange)
        ax.scatter(range(len(values)), values, s=22, color=color)
        ax.set_xticks([])
        ax.set_xlabel("Days, ordered by change")
        ax.set_ylim(-1.05, 1.05)
        style(ax, "Normalized separation change")
    else:
        values = days.NormalizedChange.tolist()
        labels = [str(d)[4:6] + "/" + str(d)[6:8] for d in days.Day]
        if kind == "pooled_days":
            values.insert(0, pooled.NormalizedChange)
            labels.insert(0, "Pooled")
        bars = ax.bar(range(len(values)), values, color=color, width=0.6)
        if kind == "pooled_days":
            for bar in bars[1:]:
                bar.set_alpha(0.5)
        ax.set_xticks(range(len(values)), labels, rotation=40, ha="right")
        ax.set_ylim(-1.05, 1.05)
        style(ax, "Normalized separation change")
    return save(fig, f"condition_{task}_{paradigm}_{band}_{kind}")


def pooled_share_panel(groups, band, metric, name):
    fig, ax = plt.subplots(figsize=(3.8, 3.1))
    for i, (task, paradigm, label) in enumerate(groups):
        row = pick(endpoints(task), paradigm, band).iloc[0]
        value = 100 * row[metric]
        ax.bar(i, value, color=["#B97135", "#245B80"][i], width=0.5)
        ax.text(i, value + 2, f"{value:.1f}%", ha="center")
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax.set_ylim(-6, 110)
    style(ax, "Pooled share (%)")
    return save(fig, name)


def real_components_panel(band):
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for i, task in enumerate(pca.PARADIGMS):
        row = pick(endpoints(task), "RealMovement", band).iloc[0]
        ax.bar(
            i - 0.17,
            100 * row.SharedShare,
            width=0.32,
            color="#BEC8CF",
            label="Shared" if i == 0 else None,
        )
        ax.bar(
            i + 0.17,
            100 * row.SpecificShare,
            width=0.32,
            color="#245B80",
            label="Specific" if i == 0 else None,
        )
    ax.set_xticks([0, 1], ["Grasp", "Robot"])
    ax.set_ylim(-6, 110)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    style(ax, "Pooled change share (%)")
    return save(fig, f"real_components_{band}")


def pair_day_panel(band):
    tests_table = load_test_table("pair_tests")
    test = (
        tests_table[
            tests_table.Task.eq("Robot")
            & tests_table.Paradigm.eq("Imagined")
            & tests_table.Band.eq(band)
        ]
        .sort_values(["SignPHolm", "Action1", "Action2"])
        .iloc[0]
    )
    table = pd.read_csv(
        pca.output_folder("Robot") / "crossnobis/pairs.csv", dtype={"Day": str}
    )
    table = pick(table, "Imagined", band, "Day")
    table = table[table.Action1.eq(test.Action1) & table.Action2.eq(test.Action2)]
    distances = table.pivot(index="Day", columns="Window", values="Distance")
    values = (
        (distances[6] - distances[0]) / (distances[6].abs() + distances[0].abs())
    ).sort_values()
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    ax.scatter(range(len(values)), values, s=20, color="#245B80")
    ax.set_xticks([])
    ax.set_xlabel("Days, ordered by change")
    ax.set_ylim(-1.05, 1.05)
    style(ax, "Normalized pair separation change")
    return save(fig, f"Robot_Imagined_{band}_example_pair"), test


def completion_panel(band):
    table = pd.read_csv(pca.output_folder("Robot") / "crossnobis/extras.csv")
    groups = ["EarlySuccess", "LaterSuccess", "NoRecordedSuccess"]
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for j, paradigm in enumerate(pca.PARADIGMS["Robot"]):
        for i, group in enumerate(groups):
            rows = table[
                table.Paradigm.eq(paradigm)
                & table.Band.eq(band)
                & table.Group.eq(group)
            ]
            values = []
            for step in [0, 6]:
                current = rows[rows.Window.eq(step)]
                valid = current.Distance.notna() & current.Products.ge(30)
                values.append(
                    current.loc[valid, "Distance"].mean()
                    if valid.sum() == 21
                    else np.nan
                )
            x = i + (-0.13 if j == 0 else 0.13)
            ax.plot(
                [x, x],
                values,
                color=COLORS[paradigm],
                lw=1.5,
                label=LABELS[paradigm] if i == 0 else None,
            )
            ax.scatter(x, values[0], marker="o", color=COLORS[paradigm], s=24)
            ax.scatter(x, values[1], marker="s", color=COLORS[paradigm], s=24)
    ax.set_xticks(
        range(3),
        ["Early\nsuccess", "Later\nsuccess", "No recorded\nsuccess"],
        fontsize=8,
    )
    ax.legend(loc="best")
    style(ax, "Mean pair crossnobis / 227")
    return save(fig, f"Robot_{band}_completion_subsets")


def duration_panel():
    source = ROBOT_METADATA
    table = pd.read_csv(source)
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for paradigm in pca.PARADIGMS["Robot"]:
        values = (
            table.loc[table.paradigm.eq(paradigm) & table.passes_35, "state3_bins"] / 25
        )
        ax.hist(
            values,
            bins=np.arange(1.3, 8.6, 0.4),
            histtype="step",
            density=True,
            color=COLORS[paradigm],
            label=LABELS[paradigm],
            lw=1.5,
        )
    ax.axvline(1.4, color="gray", ls="--", lw=0.7)
    ax.set(xlabel="Recorded State-3 duration (s)", ylabel="Trial density")
    ax.legend(loc="best")
    return save(fig, "Robot_duration_distribution")


# --- 2. Write the global results reports ---


REPORTS = pca.RESULTS / "reports"
BANDS = list(pca.BANDS)
CAPTION = (
    "253 mapped electrodes; channels 107/112/117 excluded before PCA (zero-based). "
    "Quantitative distances use 227 centered PCs: signed crossnobis / 227. "
    "Colors identify paradigms. Grasp: 7 x 0.6-s windows; Robot: 6 overlapping 0.4-s windows over 1.4 s, plus each actual endpoint."
)
WINDOW_CAPTION = (
    "Shared/specific changes subtract the first action pattern or the neighboring earlier pattern as labeled. "
    "Solid = pooled trial patterns; dashed = equal-day centers. Colors = paradigms. "
    "Same units and definitions across tasks; y scales differ to retain visibility. Curves are descriptive, not transition-level tests."
)


def page(title, subtitle=""):
    fig = plt.figure(figsize=(13.4, 8.4))
    fig.text(0.04, 0.965, title, fontsize=20, weight="bold", va="top")
    if subtitle:
        fig.text(0.04, 0.915, subtitle, fontsize=10.5, va="top")
    return fig


def finish(pdf, fig, caption):
    fig.text(
        0.04, 0.055, textwrap.fill(caption, 180), fontsize=9, va="top", color="#404040"
    )
    pdf.savefig(fig)
    plt.close(fig)


def image_page(pdf, title, images, headings, caption, columns=3):
    rows = int(np.ceil(len(images) / columns))
    fig = page(title)
    width = 0.92 / columns
    height = 0.75 / rows
    for i, (path, heading) in enumerate(zip(images, headings)):
        col, row = i % columns, i // columns
        ax = fig.add_axes(
            [
                0.04 + col * width,
                0.12 + (rows - row - 1) * height,
                width - 0.014,
                height - 0.035,
            ]
        )
        ax.imshow(Image.open(path))
        ax.axis("off")
        ax.set_title(heading, fontsize=10, pad=5)
    finish(pdf, fig, caption)


def table_page(pdf, title, headers, rows, caption):
    fig = page(title)
    ax = fig.add_axes([0.04, 0.14, 0.92, 0.72])
    ax.axis("off")
    table = ax.table(
        cellText=rows, colLabels=headers, loc="center", cellLoc="left", colLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    height = min(0.075, 0.88 / (len(rows) + 1))
    for (r, c), cell in table.get_celld().items():
        cell.set_height(height)
        cell.set_edgecolor("#DFE4E8")
        if r == 0:
            cell.set_facecolor("#EDF0F2")
            cell.set_text_props(weight="bold")
    finish(pdf, fig, caption)


def finding_lines(task=None):
    within = load_test_table("within_task_tests")
    if task:
        within = within[within.Task.eq(task)]
    lines = []
    for (current, paradigm), group in within.groupby(["Task", "Paradigm"], sort=False):
        significant = group[group.SignPHolm.lt(0.05)]
        if len(significant):
            detail = "; ".join(
                f"{BAND_LABELS[r.Band]} {r.Increasing}/{r.Days} days increase (p={p_text(r.SignPHolm)})"
                for r in significant.itertuples()
            )
            lines.append(f"{current} {LABELS[paradigm]}: {detail}.")
        else:
            lines.append(
                f"{current} {LABELS[paradigm]}: no beginning-to-end separation change passes the corrected day sign test in any band."
            )
    comparisons = load_test_table("task_comparison_tests")
    for band, metric, label in [
        ("HG", "SpecificShare", "high-gamma action-specific share"),
        ("HG", "NormalizedChange", "high-gamma normalized separation change"),
        ("Delta", "SpecificShare", "delta action-specific share"),
    ]:
        row = comparisons[
            comparisons.Paradigm.eq("RealMovement")
            & comparisons.Band.eq(band)
            & comparisons.Metric.eq(metric)
        ].iloc[0]
        values = (
            f"{100*row.MedianB:.1f}% Robot versus {100*row.MedianA:.1f}% grasp"
            if metric == "SpecificShare"
            else f"{row.MedianB:.3f} Robot versus {row.MedianA:.3f} grasp"
        )
        lines.append(
            f"Real movement {label}: median {values}; corrected p={p_text(row.PHolm)}."
        )
    return lines


def summary_page(pdf, task=None):
    fig = page(
        "PCA227 findings" if task is None else f"{task}: main findings",
        "Beginning-to-end changes within recorded State 3 | one participant | all original main-cohort days",
    )
    lines = finding_lines(task)
    y = 0.84
    for line in lines:
        wrapped = textwrap.fill(line, 125)
        fig.text(0.05, y, "• " + wrapped, fontsize=11, va="top")
        y -= 0.039 * (wrapped.count("\n") + 1) + 0.021
    method = (
        "Method: average each trial's frames within each window. In three disjoint trial folds, A/B estimate patterns and C fits Ledoit–Wolf noise precision. "
        "Rotate C across 50 partitions; distance = difference_Aᵀ precision_C difference_B / 227. Shared change is the mean action shift; specific change is the residual after subtracting it. "
        "Specific share = specific / (shared + specific). Normalized separation change = (end − start) / (|end| + |start|)."
    )
    fig.text(0.05, 0.19, textwrap.fill(method, 170), fontsize=9.5, va="top")
    finish(
        pdf,
        fig,
        "All displayed p-values are two-sided and Holm adjusted in their stated families. Raw values are preserved in the statistics CSVs. 99% input variance is descriptive, not 99% movement information.",
    )


def task_report(task):
    name = (
        "01_Object_Grasp_Results.pdf"
        if task == "Grasp"
        else "02_Robot_3D_Arrow_Results.pdf"
    )
    with PdfPages(REPORTS / name) as pdf:
        summary_page(pdf, task)
        images = [
            endpoint_panel(task, b, k) for k in ["separation", "days"] for b in BANDS
        ]
        image_page(
            pdf,
            f"{task}: pooled versus daily separation",
            images,
            [
                BAND_LABELS[b] + (" | pooled" if k == "separation" else " | days")
                for k in ["separation", "days"]
                for b in BANDS
            ],
            CAPTION
            + " Diamonds = pooled normalized change; dots = days. Pooled patterns and within-day distances answer different questions. Normalized axes are identical; raw axes differ.",
        )
        image_page(
            pdf,
            f"{task}: shared and action-specific change",
            [endpoint_panel(task, b, "components") for b in BANDS],
            [BAND_LABELS[b] for b in BANDS],
            "Gray = shared; blue = specific. These are pooled shares of estimated beginning-to-end change, not fractions of neurons. Crossvalidated estimates can be negative. Shared translation alone preserves action separation.",
        )
        for bands, title in [
            (["HG", "Beta"], "High gamma and beta"),
            (["Delta"], "Delta"),
        ]:
            metrics = ["shared", "specific", "separation"]
            images = [window_panel(task, b, m) for b in bands for m in metrics]
            headings = [f"{BAND_LABELS[b]} | {m}" for b in bands for m in metrics]
            image_page(
                pdf,
                f"{task}: {title} through the trial",
                images,
                headings,
                WINDOW_CAPTION,
            )
        image_page(
            pdf,
            f"{task}: neighboring-window changes",
            [
                window_panel(task, b, m, "Adjacent")
                for m in ["shared", "specific"]
                for b in BANDS
            ],
            [BAND_LABELS[b] + f" | {m}" for m in ["shared", "specific"] for b in BANDS],
            WINDOW_CAPTION
            + " Squared adjacent changes are not speeds and must not be summed as path length.",
        )
        image_page(
            pdf,
            f"{task}: beginning and actual end, shown in 3D",
            [geometry_panel(task, p) for p in pca.PARADIGMS[task]],
            [LABELS[p] + " | high gamma" for p in pca.PARADIGMS[task]],
            "Circle = beginning; square = actual endpoint; each line is one action centroid. Only the first 3 PCs are displayed; every quantitative estimate uses 227 PCs. Independent fits have different axes, so compare within-panel geometry, not absolute PC coordinates across paradigms.",
        )
        pair_tests = load_test_table("pair_tests")
        has_significant_pairs = (
            pair_tests.loc[pair_tests.Task.eq(task), "SignPHolm"].lt(0.05).any()
        )
        # All nonsignificant pairs are already covered by the final summary table.
        if has_significant_pairs:
            image_page(
                pdf,
                f"{task}: specific action-pair significance",
                [pair_matrix(task, p, b) for p in pca.PARADIGMS[task] for b in BANDS],
                [
                    LABELS[p] + " | " + BAND_LABELS[b]
                    for p in pca.PARADIGMS[task]
                    for b in BANDS
                ],
                "+/blue = significant increase; −/orange = significant decrease; gray dot = not significant. Two-sided day sign tests, Holm across 15 grasp or 21 Robot pairs within each condition/band. These test temporal separation changes, not baseline pair distinguishability.",
            )
        if task == "Robot":
            image_page(
                pdf,
                "Robot: full variable-length State 3",
                [full_state_panel()],
                ["All three bands | both paradigms"],
                "Colored: mean pair separation. Gray dotted/right axis: contributing trials. Dashed line: first35 cutoff at 1.4 s. Later windows include a changing trial set; require all 21 pairs and at least 30 valid cross-products per pair. Padding and State 4 are excluded.",
                columns=1,
            )
        if task == "Robot":
            image_page(
                pdf,
                "Robot: duration and completion subsets",
                [completion_panel(band) for band in BANDS] + [duration_panel()],
                [BAND_LABELS[band] + " | beginning / actual end" for band in BANDS]
                + ["Full recorded State 3"],
                "Circle = beginning; square = actual end. Early success: recorded success within 7 decoder bins (1.4 s); later success: more than 7. No recorded success is not automatically a behavioral failure. Colors distinguish real and imagined. Subset distances require all 21 pairs and at least 30 valid cross-products per pair; missing values remain unplotted. Descriptive only; no subgroup significance tests.",
            )
        within = load_test_table("within_task_tests")
        within = within[within.Task.eq(task)]
        rows = [
            [
                LABELS[r.Paradigm],
                BAND_LABELS[r.Band],
                f"{r.Increasing}/{r.Days}",
                p_text(r.SignP),
                p_text(r.SignPHolm),
                p_text(r.SignedRankPHolm),
            ]
            for r in within.itertuples()
        ]
        table_page(
            pdf,
            f"{task}: recording-day separation tests",
            [
                "Paradigm",
                "Band",
                "Days increase",
                "Raw sign p",
                "Holm sign p",
                "Holm rank p",
            ],
            rows,
            "Independent unit = recording day. Sign tests use direction; signed rank also uses magnitude ranks and assumes symmetric differences. Both are two-sided; Holm family = three bands per condition. A significant result in one band alone is not a direct band difference.",
        )
        a, p = load_test_table("action_tests"), load_test_table("pair_tests")
        rows = []
        for para in pca.PARADIGMS[task]:
            for band in BANDS:
                aa = a[a.Task.eq(task) & a.Paradigm.eq(para) & a.Band.eq(band)]
                pp = p[p.Task.eq(task) & p.Paradigm.eq(para) & p.Band.eq(band)]
                rows.append(
                    [
                        LABELS[para],
                        BAND_LABELS[band],
                        f"{aa.SignPHolm.lt(.05).sum()}/{len(aa)}",
                        f"{pp.SignPHolm.lt(.05).sum()}/{len(pp)}",
                    ]
                )
        table_page(
            pdf,
            f"{task}: action and pair follow-ups",
            ["Paradigm", "Band", "Significant actions", "Significant pairs"],
            rows,
            "Action tests average an action's separation from all other actions, then test beginning-to-end change across days. Pair tests test one pair's change across days. Holm across 6/7 actions or 15/21 pairs per condition/band. Signed estimates and all raw/adjusted p-values are saved; beta threshold and direct band follow-ups are in statistics/original/.",
        )


def comparison_report():
    with PdfPages(REPORTS / "03_Object_Grasp_vs_Robot_Comparison.pdf") as pdf:
        summary_page(pdf)
        for paradigm in ["RealMovement", "Imagined"]:
            image_page(
                pdf,
                f"{LABELS[paradigm]} movement: cross-task comparison",
                [
                    comparison_panel(paradigm, b, m)
                    for m in ["NormalizedChange", "SpecificShare"]
                    for b in BANDS
                ],
                [
                    BAND_LABELS[b]
                    + (
                        " | separation change"
                        if m == "NormalizedChange"
                        else " | specific share"
                    )
                    for m in ["NormalizedChange", "SpecificShare"]
                    for b in BANDS
                ],
                "Dots = recording days; lines = medians. Both task groups share one axis; signed shares outside 0–100% are retained. Grasp uses actual first/final 0.6 s; Robot uses actual first/final 0.4 s despite variable duration. Repetition and movement repertoire differ between tasks; these comparisons do not isolate either factor.",
            )
        image_page(
            pdf,
            "Shared change across tasks and paradigms",
            [
                comparison_panel(p, b, "SharedShare")
                for p in ["RealMovement", "Imagined"]
                for b in BANDS
            ],
            [
                LABELS[p] + " | " + BAND_LABELS[b]
                for p in ["RealMovement", "Imagined"]
                for b in BANDS
            ],
            "Shared share = shared / (shared + specific), calculated separately for each day. These are day distributions, not pooled shares. Signed crossvalidated estimates can give values outside 0–100%; these are not physical neuron fractions.",
        )
        tests = load_test_table("task_comparison_tests")
        labels = {
            "SpecificShare": "Specific share",
            "NormalizedChange": "Separation change",
            "PairFractionDecreasing": "Pairs decreasing",
        }
        rows = [
            [
                LABELS[r.Paradigm],
                BAND_LABELS[r.Band],
                labels[r.Metric],
                f"{r.MedianA:.3f}",
                f"{r.MedianB:.3f}",
                p_text(r.P),
                p_text(r.PHolm),
            ]
            for r in tests.itertuples()
        ]
        table_page(
            pdf,
            "Cross-task tests: all bands and comparisons",
            [
                "Paradigm",
                "Band",
                "Metric",
                "Grasp median",
                "Robot median",
                "Raw p",
                "Holm p",
            ],
            rows,
            "Real movement: exact independent rank permutation, 6 grasp versus 8 Robot days. Imagined: exact signed rank on 4 matched dates. Holm across 9 tests per paradigm. Fraction medians use 0–1 units; normalized change ranges from −1 to +1.",
        )


def summary_tables():
    within = load_test_table("within_task_tests")
    a = load_test_table("action_tests")
    p = load_test_table("pair_tests")
    with PdfPages(REPORTS / "04_Band_and_Action_Summary_Tables.pdf") as pdf:
        rows = [
            [
                r.Task,
                LABELS[r.Paradigm],
                BAND_LABELS[r.Band],
                f"{r.Increasing}/{r.Days}",
                p_text(r.SignP),
                p_text(r.SignPHolm),
            ]
            for r in within.itertuples()
        ]
        table_page(
            pdf,
            "All conditions: within-trial separation",
            ["Task", "Paradigm", "Band", "Days increase", "Raw p", "Holm p"],
            rows,
            "Two-sided day sign tests; Holm across three bands per task/paradigm. Positive = more distinct action patterns at the actual endpoint.",
        )
        rows = []
        for task in pca.PARADIGMS:
            for para in pca.PARADIGMS[task]:
                for band in BANDS:
                    aa = a[a.Task.eq(task) & a.Paradigm.eq(para) & a.Band.eq(band)]
                    pp = p[p.Task.eq(task) & p.Paradigm.eq(para) & p.Band.eq(band)]
                    rows.append(
                        [
                            task,
                            LABELS[para],
                            BAND_LABELS[band],
                            f"{aa.SignPHolm.lt(.05).sum()}/{len(aa)}",
                            f"{pp.SignPHolm.lt(.05).sum()}/{len(pp)}",
                        ]
                    )
        table_page(
            pdf,
            "All conditions: significant actions and pairs",
            ["Task", "Paradigm", "Band", "Actions", "Pairs"],
            rows,
            "Two-sided day sign tests; Holm separately across actions or pairs within each task/paradigm/band. All individual identities and raw/adjusted p-values are in the CSVs.",
        )


def window_report():
    with PdfPages(REPORTS / "05_Windowed_Dynamics.pdf") as pdf:
        fig = page("Windowed analysis: what changed and how it was measured")
        text = [
            "The global analysis uses 227 PCs from the 253 retained electrodes.",
            "For each action, average all frames within the window. FromStart compares every later mean with the first; Adjacent compares neighboring means.",
            "Average change vectors across actions for shared change. Subtract that average for action-specific change. Crossvalidate both with the same independent fold-C precision.",
            "Grasp: 7 nonoverlapping 0.6-s windows across 4.2 s. Robot: 6 overlapping 0.4-s windows advancing 0.2 s across the first 1.4 s.",
            "Actual Robot termination is separate from the fixed-time series. Full-State-3 curves retain coverage information. Padding and State 4 never enter calculations.",
            "Window curves describe intermediate behavior. Endpoint tests use recording days; no new significance tests of peaks or individual transitions were added.",
        ]
        for y, line in zip(np.linspace(0.83, 0.27, len(text)), text):
            fig.text(0.05, y, textwrap.fill(line, 130), fontsize=12, va="top")
        finish(
            pdf,
            fig,
            "Pooled solid lines weight trials within actions; equal-day dashed lines weight day centers equally. A shared shift preserves separation; specific change can either increase or decrease it.",
        )
        for task in pca.PARADIGMS:
            image_page(
                pdf,
                f"{task}: complete window comparison",
                [
                    window_panel(task, b, m)
                    for b in BANDS
                    for m in ["shared", "specific", "separation"]
                ],
                [
                    BAND_LABELS[b] + " | " + m
                    for b in BANDS
                    for m in ["shared", "specific", "separation"]
                ],
                WINDOW_CAPTION,
            )
    with PdfPages(REPORTS / "06_Grasp_Cohort_Sensitivity.pdf") as pdf:
        for band in BANDS:
            image_page(
                pdf,
                f"Imagined grasp: {BAND_LABELS[band]} cohort sensitivity",
                [
                    sensitivity_panel(c, band)
                    for c in ["original", "excluded", "combined"]
                ],
                [
                    "Original | 4 days",
                    "March 3 excluded | 3 days",
                    "Imagined + observed | 7 days",
                ],
                "Each bar = one recording day's normalized endpoint separation change. Each cohort refits PCA in its own retained raw data after excluding the same three channels. Combined collection modes are treated as imagined based on participant report. Cohort-specific tests and matched-date Robot comparisons are saved separately.",
            )


def save_findings():
    lines = [
        "PCA227 ANALYSIS: NEW RESULTS",
        "",
        "253 good electrodes -> 227 centered PCs. Quantitative metric: signed crossnobis / 227.",
        "",
        *finding_lines(),
        "",
        "Method and all correction families are documented in the report captions and statistics CSVs.",
    ]
    (pca.RESULTS / "Findings.txt").write_text("\n".join(lines) + "\n")


def build_global_explainer():
    """Summarize the global results using the saved tests."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    inventory = []
    sources = [
        ("within_task_tests", "Primary"),
        ("task_comparison_tests", "Primary"),
        ("action_tests", "Primary"),
        ("pair_tests", "Primary"),
        ("robot_paradigm_comparison_tests", "Primary"),
        ("band_comparison_tests", "Exploratory"),
        ("beta_shared_threshold_tests", "Exploratory"),
    ]
    for name, evidence in sources:
        table = load_test_table(name)
        variants = [("P", "PHolm", "Named comparison")]
        if "SignPHolm" in table:
            variants = [
                ("SignP", "SignPHolm", "Direction-only sign test"),
                ("SignedRankP", "SignedRankPHolm", "Signed-rank sensitivity"),
            ]
        for raw_column, corrected_column, variant in variants:
            selected = table[table[corrected_column].lt(0.05)].copy()
            if selected.empty:
                continue
            selected["SourceTable"] = name
            selected["TestVariant"] = variant
            selected["Evidence"] = evidence
            selected["RawP"] = selected[raw_column]
            selected["CorrectedP"] = selected[corrected_column]
            inventory.append(selected)
    inventory = pd.concat(inventory, ignore_index=True)
    preferred = [
        "SourceTable",
        "Evidence",
        "TestVariant",
        "CorrectedP",
        "RawP",
        "Family",
    ]
    inventory = inventory[preferred + [c for c in inventory if c not in preferred]]
    inventory.to_csv(
        pca.RESULTS / "statistics/original/global_significant_test_inventory.csv",
        index=False,
    )

    within = load_test_table("within_task_tests")
    task = load_test_table("task_comparison_tests")
    actions, pairs = load_test_table("action_tests"), load_test_table("pair_tests")
    bands = load_test_table("band_comparison_tests")
    thresholds = load_test_table("beta_shared_threshold_tests")
    fmt = lambda p: f"{p:.3g}"
    first = [
        "Scope: global 227D PCA only; no anatomical regions. All three bad electrodes were removed before fitting. Each task/paradigm/band has its own PCA fit retaining at least 99% of recorded input variance.",
        "Separation means how different the movement patterns are, measured by crossnobis distance. Larger values mean more distinguishable patterns, not more activity. Crossnobis uses independent trial groups and noise covariance; divide by 227 dimensions.",
        "Beginning/end: grasp uses 0–0.6 versus 3.6–4.2 seconds of State 3. Robot uses the first versus actual final 0.4 seconds. Its six fixed-time plots instead cover 0–1.4 seconds; those are not the actual endpoint for every trial.",
    ]
    for (task_name, paradigm), frame in within.groupby(["Task", "Paradigm"]):
        selected = frame[frame.SignPHolm.lt(0.05)]
        if selected.empty:
            first.append(
                f"{task_name} / {LABELS[paradigm]}: no band passes the corrected day sign test. This tests temporal change, not whether movements are distinguishable on average."
            )
        else:
            results = "; ".join(
                f"{BAND_LABELS[r.Band]} {int(r.Increasing)}/{int(r.Days)} days increase (p={fmt(r.SignPHolm)})"
                for r in selected.itertuples()
            )
            first.append(f"{task_name} / {LABELS[paradigm]}: {results}.")
    first.append(
        "Real Robot beta is test-dependent: the signed-rank test passes (p=.0234), but the direction-only sign test does not (7/8 increases; p=.0703). Report it as rank-only evidence, not the same robustness as high gamma/delta."
    )
    count_lines = []
    for band in BANDS:
        a = actions[
            actions.Task.eq("Robot")
            & actions.Paradigm.eq("Imagined")
            & actions.Band.eq(band)
        ]
        p = pairs[
            pairs.Task.eq("Robot") & pairs.Paradigm.eq("Imagined") & pairs.Band.eq(band)
        ]
        count_lines.append(
            f"{BAND_LABELS[band]}: {int(a.SignPHolm.lt(.05).sum())}/7 movements, {int(p.SignPHolm.lt(.05).sum())}/21 pairs"
        )
    first.append(
        "Imagined Robot individual tests: "
        + "; ".join(count_lines)
        + ". These test beginning-to-end separation change. No individual movement/pair change passes the corrected sign test in the other conditions."
    )

    second = [
        "Shared change is the average beginning-to-end vector across all actions. Movement-specific change is each action's remaining vector after that average is removed. Specific share = specific / (shared + specific); percentages describe estimated change, not neurons or activity. Signed estimates can fall outside 0–100%.",
        "The following four real-movement task comparisons survive the FULL nine-test correction, using six grasp and eight Robot recording days. Values are day medians, not trial-pooled fractions:",
    ]
    descriptions = {
        ("HG", "SpecificShare"): "High-gamma movement-specific share",
        ("HG", "NormalizedChange"): "High-gamma separation gain",
        (
            "HG",
            "PairFractionDecreasing",
        ): "Fraction of high-gamma pairs losing separation",
        ("Delta", "SpecificShare"): "Delta movement-specific share",
    }
    for r in task[task.Paradigm.eq("RealMovement") & task.PHolm.lt(0.05)].itertuples():
        label = descriptions[(r.Band, r.Metric)]
        if r.Metric == "NormalizedChange":
            values = f"Robot {r.MedianB:.3f} versus grasp {r.MedianA:.3f}; the gain is (end−start)/(|end|+|start|), not ordinary percent growth"
        else:
            values = f"Robot {100*r.MedianB:.1f}% versus grasp {100*r.MedianA:.1f}%"
        second.append(f"{label}: {values}; p={fmt(r.PHolm)}.")
    second += [
        "The small negative grasp delta share is a signed, noise-affected estimate near zero; it is not negative biological change. A large shared shift alone need not change movement separation.",
        "No imagined cross-task comparison or Robot real-versus-imagined comparison survives its full correction. No grasp beginning-to-end change survives in real, imagined or observed conditions. Separate March-3 exclusion and combined-imagery checks do not establish a new corrected grasp temporal-change/task difference.",
        "Intermediate-window and adjacent-window global curves describe the trajectory; the original global pipeline did not add a formal significance test for every transition. Regional gesture-information tests are a separate analysis and are not imported into these conclusions.",
    ]
    third = [
        "These are EXPLORATORY follow-ups. Band contrasts compare the same recording dates, with Holm across six band/metric tests per task/paradigm. Threshold tests use all 25 follow-ups. All other tables retain their original full families."
    ]
    for r in bands[bands.PHolm.lt(0.05)].itertuples():
        metric = (
            "movement-specific share"
            if r.Metric == "SpecificShare"
            else "normalized separation gain"
        )
        greater = r.BandB if r.MedianPairedDifference > 0 else r.BandA
        smaller = r.BandA if r.MedianPairedDifference > 0 else r.BandB
        third.append(
            f"Robot / {LABELS[r.Paradigm]}: {BAND_LABELS[greater]} > {BAND_LABELS[smaller]} for {metric}; p={fmt(r.PHolm)}."
        )
    for r in thresholds[thresholds.SignPHolm.lt(0.05)].itertuples():
        direction = "above" if r.MedianChange > 0 else "below"
        count = r.Increasing if direction == "above" else r.Decreasing
        third.append(
            f"Imagined Robot beta: shared fraction is {direction} {r.Threshold:.0%} on {int(count)}/{int(r.Days)} days; sign-test p={fmt(r.SignPHolm)}."
        )
    third += [
        "Complete listing: statistics/original/global_significant_test_inventory.csv includes every significant canonical original-cohort test, each individual action/pair, rank sensitivities, and exploratory follow-ups. Alternative tests are not independent replications. Nonsignificant controls remain in the corresponding full source CSVs.",
        "The older selected-six-resume-claims correction is not substituted for the broader canonical families. Conclusions here use those full families; this avoids promoting a result solely because a smaller test family gives a lower adjusted p-value.",
    ]
    blocks = [
        ("Global PCA results: what changed within trials?", first),
        ("Global PCA results: task differences and interpretation", second),
        ("Global PCA follow-ups: bands, shared beta and full inventory", third),
    ]
    text = []
    with PdfPages(REPORTS / "07_Global_PCA_Results_Explained.pdf") as pdf:
        for title, paragraphs in blocks:
            text.extend([title, "", *paragraphs, ""])
            wrapped = [textwrap.wrap(paragraph, 147) for paragraph in paragraphs]
            total_lines = sum(map(len, wrapped)) + 0.65 * len(wrapped)
            size = min(11.5, 330 / total_lines)
            fig = page(
                title,
                "Global representations only — regional results are explained separately. All reported p-values are corrected.",
            )
            y, step = 0.845, size * 1.37 / (8.4 * 72)
            for lines in wrapped:
                for line in lines:
                    fig.text(0.045, y, line, fontsize=size, va="top")
                    y -= step
                y -= 0.65 * step
            assert y > 0.075, (title, y)
            finish(
                pdf,
                fig,
                "Source: original-cohort PCA227 statistics. Recording day is the global inference unit. The inventory preserves every named correction family and test variant.",
            )
    (pca.RESULTS / "Global_PCA_Results_Explained.txt").write_text(
        "\n\n".join(text) + "\n"
    )
    print(
        f"Saved global-only explainer and {len(inventory)} significant test outcomes.",
        flush=True,
    )


def build_reports():
    REPORTS.mkdir(parents=True, exist_ok=True)
    for task in pca.PARADIGMS:
        task_report(task)
    comparison_report()
    summary_tables()
    window_report()
    save_findings()
    build_global_explainer()
    print(f"Saved PCA reports and consistent source figures: {REPORTS}", flush=True)

"""Plots and PDFs for core anatomical and regional follow-up results."""

from pathlib import Path
from itertools import combinations
import hashlib
import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from shared import CHANNEL_MAP, REGION_MAP


# --- 1. Core regional report ---


ROOT = Path(__file__).resolve().parent
REGIONS = ["M1", "S1", "MFGc", "Pars_Oper", "SMG", "STG", "MTG"]
REGION_LABELS = ["M1", "S1", "MFGc", "Pars Oper.", "SMG", "STG", "MTG"]
BANDS = ["Delta", "Beta", "HG"]
CONDITIONS = [
    ("Grasp", "RealMovement", "Grasp: real (6 days)"),
    ("Grasp", "Imagined", "Grasp: imagined (4)"),
    ("Grasp", "Observed", "Grasp: observed (3)"),
    ("Robot", "RealMovement", "Robot: real (8)"),
    ("Robot", "Imagined", "Robot: imagined (39)"),
]
BLUE, ORANGE, GRAY = "#245B80", "#B97135", "#79858E"

CORE_STYLE = {
    "font.family": "Liberation Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
}


def read_results(results_dir):
    tables = {}
    tables["settings"] = {
        task: json.loads((results_dir / folder / "manifest.json").read_text())
        for task, folder in [("Grasp", "object_grasp"), ("Robot", "robot_state3")]
    }
    for name in ["endpoints", "balanced_summary"]:
        tables[name] = pd.concat(
            [
                pd.read_csv(results_dir / folder / f"{name}.csv", dtype={"Day": str})
                for folder in ["object_grasp", "robot_state3"]
            ],
            ignore_index=True,
        )
    for name in [
        "within_condition_tests",
        "comparison_tests",
        "region_difference_tests",
        "action_tests",
        "pair_tests",
    ]:
        tables[name] = pd.read_csv(results_dir / "statistics" / f"{name}.csv")
    tables["electrodes"] = pd.read_csv(results_dir / "electrode_regions.csv")
    return tables


def endpoint_view(table):
    return table[table.View.isin(["State3Endpoint", "ActualEndpoint"])]


def primary_days(tables):
    table = endpoint_view(tables["endpoints"])
    return table[table.Metric.eq("FullCovariance") & table.Scope.eq("Day")]


def condition_matrix(table, band, column, statistic="median"):
    rows = []
    for task, paradigm, _ in CONDITIONS:
        current = table[
            table.Task.eq(task) & table.Paradigm.eq(paradigm) & table.Band.eq(band)
        ]
        grouped = current.groupby("Region")[column]
        values = grouped.median() if statistic == "median" else grouped.first()
        rows.append(values.reindex(REGIONS).to_numpy())
    return np.array(rows, dtype=float)


def p_text(value):
    return f"{value:.2g}" if value < 0.001 else f"{value:.3f}"


def new_page(title, subtitle):
    fig = plt.figure(figsize=(13.4, 8.4))
    fig.text(0.045, 0.955, title, fontsize=20, fontweight="bold", va="top")
    fig.text(0.045, 0.906, subtitle, fontsize=11, color="#444444", va="top")
    return fig


def finish_page(pdf, fig, output, name, caption, number):
    fig.text(0.045, 0.075, caption, fontsize=10, va="top", linespacing=1.35)
    fig.text(0.96, 0.025, str(number), ha="right", fontsize=9, color=GRAY)
    fig.savefig(output / f"{name}.png", dpi=160)
    pdf.savefig(fig)
    plt.close(fig)


def heatmap(ax, values, title, limit=1, row_labels=True, stars=None, fmt=".2f"):
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_title(title, pad=11)
    ax.set_xticks(range(7), REGION_LABELS, rotation=35, ha="right")
    ax.set_yticks(range(5), [item[2] for item in CONDITIONS] if row_labels else [])
    ax.tick_params(length=0)
    for (row, column), value in np.ndenumerate(values):
        label = format(value, fmt)
        if stars is not None and stars[row, column]:
            label += "*"
        ax.text(
            column,
            row,
            label,
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(value) > 0.65 * limit else "#161616",
        )
    return image


def overview_page(pdf, tables, figures, global_representation="227D PCA"):
    fig = new_page(
        "Regional electrode analysis",
        "One participant | Original final-analysis cohorts | Direct electrode features, without latent compression",
    )
    within = endpoint_view(tables["within_condition_tests"])
    robot_hg = within[
        within.Task.eq("Robot")
        & within.Paradigm.eq("Imagined")
        & within.Band.eq("HG")
        & within.SignPHolm.lt(0.05)
    ]
    region_names = ", ".join(robot_hg.Region.tolist()).replace(
        "Pars_Oper", "Pars Opercularis"
    )
    comparisons = tables["comparison_tests"]
    share_tests = comparisons[
        comparisons.Comparison.eq("Robot minus grasp")
        & comparisons.Paradigm.eq("RealMovement")
        & comparisons.Band.eq("HG")
        & comparisons.Metric.eq("SpecificShare")
    ].set_index("Region")
    regional = tables["region_difference_tests"]
    regional_test = regional[
        regional.Task.eq("Robot")
        & regional.Paradigm.eq("Imagined")
        & regional.Band.eq("HG")
        & regional.View.eq("ActualEndpoint")
        & regional.RegionA.eq("M1")
        & regional.RegionB.eq("S1")
        & regional.Metric.eq("SpecificChange")
    ].iloc[0]
    assert share_tests.loc[["M1", "S1"], "PHolm"].lt(0.05).all()
    assert regional_test.PHolm < 0.05 and regional_test.Effect > 0
    assert not within[within.Task.eq("Grasp")].SignPHolm.lt(0.05).any()
    findings = [
        f"Imagined Robot: high-gamma separation increases reliably in {region_names}.",
        "Real movement: Robot has a higher high-gamma action-specific share than grasp in "
        + ", ".join(
            f"{region} (Holm p = {p_text(share_tests.loc[region, 'PHolm'])})"
            for region in ["M1", "S1"]
        )
        + ".",
        "Imagined Robot: S1 has larger high-gamma action-specific temporal change than M1 "
        f"(direct paired regional test; Holm p = {p_text(regional_test.PHolm)}).",
        "No grasp band/region has a corrected significant day-level separation change. This does not test whether grasps are distinguishable at baseline.",
    ]
    for index, finding in enumerate(findings):
        fig.text(
            0.05,
            0.83 - index * 0.107,
            textwrap.fill(finding, 75),
            fontsize=12,
            va="top",
            linespacing=1.4,
        )

    ax = fig.add_axes([0.64, 0.40, 0.32, 0.42])
    electrodes = tables["electrodes"]
    grid = np.empty((11, 23), dtype=int)
    for row in electrodes.itertuples():
        grid[row.MapRow, row.MapColumn] = REGIONS.index(row.Region)
    colors = [
        "#70A6C9",
        "#91C5A6",
        "#C7A2D5",
        "#E7B57D",
        "#D98A8B",
        "#A1B3CE",
        "#C3BF87",
    ]
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=-0.5, vmax=6.5)
    ax.set(title="Supplied anatomical layout", xticks=[], yticks=[])
    counts = electrodes.groupby("Region").size()
    for index, (region, label, color) in enumerate(zip(REGIONS, REGION_LABELS, colors)):
        fig.text(
            0.65 + (index // 4) * 0.165,
            0.43 - (index % 4) * 0.032,
            f"{label}: {counts[region]} electrodes",
            color=color,
            fontsize=11,
            fontweight="bold",
        )

    fig.text(0.05, 0.32, "How it was measured", fontsize=13, fontweight="bold")
    repeat_counts = {value["repeats"] for value in tables["settings"].values()}
    if len(repeat_counts) != 1:
        raise ValueError("Use the same repeat count for both tasks before comparison.")
    repeats = repeat_counts.pop()
    methods = (
        "Average each trial's electrode features in complete State 3 windows; estimate action patterns in independent trial folds A/B.\n"
        f"Fold C fits standardized Ledoit-Wolf noise covariance within each region. Rotate C; average {repeats} seeded partitions.\n"
        "Crossnobis = difference_A' x precision_C x difference_B / number of regional electrodes.\n"
        "Grasp: first/final 0.6 s; Robot: first/actual final 0.4 s. Robot also retains the first 35-bin view in the tables."
    )
    fig.text(0.05, 0.28, methods, fontsize=10.5, va="top", linespacing=1.55)
    finish_page(
        pdf,
        fig,
        figures,
        "01_overview",
        "The map labels 253 channel IDs; channels 107, 112 and 117 (zero-based) are excluded. Orientation is reproduced as supplied.\n"
        f"Regional distances use physical electrodes within each region; global {global_representation} components are not assigned to individual regions.",
        1,
    )
    return findings


def separation_page(pdf, tables, figures):
    fig = new_page(
        "Which regions gain action separation?",
        "Cells show the median recording-day normalized beginning-to-end separation change.",
    )
    grid = fig.add_gridspec(
        1, 3, left=0.18, right=0.96, bottom=0.23, top=0.81, wspace=0.15
    )
    days = primary_days(tables)
    tests = endpoint_view(tables["within_condition_tests"])
    last_image = None
    for index, band in enumerate(BANDS):
        values = condition_matrix(days, band, "NormalizedChange")
        stars = condition_matrix(tests, band, "SignPHolm", statistic="first") < 0.05
        last_image = heatmap(
            fig.add_subplot(grid[0, index]),
            values,
            band,
            row_labels=index == 0,
            stars=stars,
        )
    colorbar = fig.colorbar(
        last_image,
        ax=fig.axes,
        location="bottom",
        fraction=0.035,
        pad=0.15,
        shrink=0.65,
    )
    colorbar.set_label("(Endpoint - beginning) / (|endpoint| + |beginning|)")
    finish_page(
        pdf,
        fig,
        figures,
        "02_separation",
        "Red/positive = actions become more distinct; blue/negative = less distinct. This is not decoding accuracy or band amplitude.\n"
        "* Two-sided day sign test, Holm across all 7 regions x 3 bands x reported views (21 grasp / 42 Robot tests per condition).",
        2,
    )


def components_page(pdf, tables, figures):
    fig = new_page(
        "Where is temporal change shared or action-specific?",
        "Each cell is a recording-day median in crossnobis units per electrode; shared and specific use the same scale within each band.",
    )
    grid = fig.add_gridspec(
        2, 3, left=0.18, right=0.95, bottom=0.22, top=0.81, hspace=0.48, wspace=0.23
    )
    days = primary_days(tables)
    for column, band in enumerate(BANDS):
        shared = condition_matrix(days, band, "SharedChange")
        specific = condition_matrix(days, band, "SpecificChange")
        limit = max(np.max(abs(shared)), np.max(abs(specific)), 1e-8)
        for row, (name, values) in enumerate(
            [("Shared", shared), ("Action-specific", specific)]
        ):
            ax = fig.add_subplot(grid[row, column])
            image = heatmap(
                ax,
                values,
                f"{band}: {name}",
                limit=limit,
                row_labels=column == 0,
                fmt=".3f",
            )
            fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    finish_page(
        pdf,
        fig,
        figures,
        "03_components",
        "Each action's change vector = endpoint - beginning. Shared = mean vector across actions; specific = action vector minus shared.\n"
        "Both sizes use independent-fold cross-products. Shared + mean specific = mean net change; they do not describe pair separation.",
        3,
    )


def comparisons_page(pdf, tables, figures):
    fig = new_page(
        "Real movement: which regions differ across tasks?",
        "High-gamma action-specific share | Dots = individual recording days; horizontal lines = medians",
    )
    ax = fig.add_axes([0.10, 0.39, 0.85, 0.42])
    days = primary_days(tables)
    selected = days[days.Band.eq("HG") & days.Paradigm.eq("RealMovement")]
    for offset, task, color in [(-0.16, "Grasp", ORANGE), (0.16, "Robot", BLUE)]:
        for index, region in enumerate(REGIONS):
            current = selected[selected.Task.eq(task) & selected.Region.eq(region)]
            current = current[(current.SharedChange + current.SpecificChange) > 1e-12]
            values = current.SpecificShare.to_numpy() * 100
            x = index + offset
            ax.scatter(
                x + np.linspace(-0.065, 0.065, len(values)),
                values,
                color=color,
                s=19,
                label=task if index == 0 else None,
            )
            ax.plot([x - 0.10, x + 0.10], [np.median(values)] * 2, color=color, lw=2)
    ax.set_xticks(range(7), REGION_LABELS)
    ax.set_ylabel("Action-specific share (%)")
    ax.axhline(0, color=GRAY, lw=0.7)
    ax.grid(axis="y", alpha=0.15)
    ax.legend(frameon=False, loc="upper right", ncol=2)

    comparisons = tables["comparison_tests"]
    selected_tests = comparisons[
        comparisons.Comparison.eq("Robot minus grasp")
        & comparisons.Paradigm.eq("RealMovement")
        & comparisons.Band.eq("HG")
        & comparisons.Metric.eq("SpecificShare")
    ]
    lines = []
    for row in selected_tests[selected_tests.PHolm.lt(0.05)].itertuples():
        lines.append(
            f"{row.Region}: grasp median {100*row.MedianA:.0f}% vs Robot {100*row.MedianB:.0f}%; Holm p = {p_text(row.PHolm)}."
        )
    lines.append(
        "Tests compare 6 grasp with 8 Robot days; Holm correction covers 63 region/band/metric task comparisons."
    )
    regional = tables["region_difference_tests"]
    example = regional[
        regional.Task.eq("Robot")
        & regional.Paradigm.eq("Imagined")
        & regional.Band.eq("HG")
        & regional.View.eq("ActualEndpoint")
        & regional.RegionA.eq("M1")
        & regional.RegionB.eq("S1")
        & regional.Metric.eq("SpecificChange")
    ].iloc[0]
    lines.append(
        f"Direct regional contrast during imagined Robot: S1 > M1 in HG-specific change; Holm p = {p_text(example.PHolm)}."
    )
    fig.text(0.065, 0.29, "\n".join(lines), fontsize=11, va="top", linespacing=1.6)
    finish_page(
        pdf,
        fig,
        figures,
        "04_comparisons",
        "Share = specific / (shared + specific). Signed estimates can extend beyond 0-100%; ratios need positive total change for inference.\n"
        "Different task repertoires and State 3 durations remain part of this observational task comparison; this does not isolate repetition.",
        4,
    )


def significance_counts(table):
    selected = endpoint_view(table)
    selected = selected[selected.Task.eq("Robot") & selected.Paradigm.eq("Imagined")]
    counts = selected.assign(Significant=selected.SignPHolm.lt(0.05))
    return (
        counts.groupby(["Region", "Band"])
        .Significant.sum()
        .unstack()
        .reindex(index=REGIONS, columns=BANDS)
    )


def actions_page(pdf, tables, figures):
    fig = new_page(
        "Which individual action changes survive correction?",
        "Imagined Robot: counts of significant beginning-to-actual-endpoint separation increases within each recorded region",
    )
    for left, name, maximum in [(0.13, "action_tests", 7), (0.58, "pair_tests", 21)]:
        ax = fig.add_axes([left, 0.36, 0.29, 0.44])
        counts = significance_counts(tables[name])
        image = ax.imshow(counts, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
        ax.set_xticks(range(3), BANDS)
        ax.set_yticks(range(7), REGION_LABELS)
        ax.set_title("Actions (out of 7)" if maximum == 7 else "Pairs (out of 21)")
        for (row, column), value in np.ndenumerate(counts.to_numpy()):
            ax.text(
                column,
                row,
                f"{value}/{maximum}",
                ha="center",
                va="center",
                color="white" if value > maximum * 0.55 else "black",
                fontsize=11,
            )
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    lines = [
        "No individual grasp action or grasp pair passes correction in any paradigm; no real-Robot action or pair passes."
    ]
    pairs = endpoint_view(tables["pair_tests"])
    for band in BANDS:
        selected = pairs[
            pairs.Task.eq("Robot")
            & pairs.Paradigm.eq("Imagined")
            & pairs.Band.eq(band)
            & pairs.SignPHolm.lt(0.05)
        ].sort_values("SignPHolm")
        if not selected.empty:
            row = selected.iloc[0]
            lines.append(
                f"Example: {band}, {row.Region}, targets {int(row.Action1)}-{int(row.Action2)}: {int(row.Increasing)}/{int(row.Days)} days increase; Holm p = {p_text(row.SignPHolm)}."
            )
    fig.text(0.065, 0.28, "\n".join(lines), fontsize=10.5, va="top", linespacing=1.55)
    finish_page(
        pdf,
        fig,
        figures,
        "05_actions_pairs",
        "Action test: average pair-distance change from that action to all other actions. Pair test: change for one specific pair.\n"
        "Holm spans all regions, bands, views and actions/pairs (294 action / 882 pair tests for Robot). Body-part names are not inferred from IDs.",
        5,
    )


def sensitivity_page(pdf, tables, figures, global_representation="227D PCA"):
    fig = new_page(
        "Does the regional pattern depend on electrode count?",
        "Imagined Robot: pooled separation change | Full covariance per electrode versus diagonal and equal-count sensitivity estimates",
    )
    endpoint = endpoint_view(tables["endpoints"])
    endpoint = endpoint[
        endpoint.Task.eq("Robot")
        & endpoint.Paradigm.eq("Imagined")
        & endpoint.Scope.eq("Pooled")
    ]
    balanced = endpoint_view(tables["balanced_summary"])
    balanced = balanced[
        balanced.Task.eq("Robot")
        & balanced.Paradigm.eq("Imagined")
        & balanced.Scope.eq("Pooled")
    ]
    grid = fig.add_gridspec(
        1, 3, left=0.075, right=0.96, bottom=0.39, top=0.80, wspace=0.20
    )
    for column, band in enumerate(BANDS):
        ax = fig.add_subplot(grid[0, column])
        for offset, metric, label, color in [
            (-0.18, "FullCovariance", "Full covariance", BLUE),
            (0, "Diagonal", "Diagonal", ORANGE),
        ]:
            current = (
                endpoint[endpoint.Band.eq(band) & endpoint.Metric.eq(metric)]
                .set_index("Region")
                .reindex(REGIONS)
            )
            ax.scatter(
                np.arange(7) + offset,
                current.NormalizedChange,
                color=color,
                s=23,
                label=label,
            )
        current = balanced[balanced.Band.eq(band)].set_index("Region").reindex(REGIONS)
        median = current.NormalizedChangeMedian.to_numpy()
        errors = np.vstack(
            [median - current.NormalizedChangeQ25, current.NormalizedChangeQ75 - median]
        )
        ax.errorbar(
            np.arange(7) + 0.18,
            median,
            yerr=errors,
            fmt="o",
            color=GRAY,
            ms=4,
            capsize=2,
            label="3 electrodes",
        )
        ax.axhline(0, color=GRAY, lw=0.7)
        ax.set(ylim=(-1.08, 1.08), title=band)
        ax.set_xticks(range(7), REGION_LABELS, rotation=40, ha="right")
        if column == 0:
            ax.set_ylabel("Normalized separation change")
            ax.legend(loc="lower left", frameon=False, fontsize=9)
    notes = (
        "Primary: full covariance within each region, divided by its electrode count; this reduces simple feature-count scaling.\n"
        "Sensitivity: the diagonal metric averages noise-normalized electrode estimates and omits cross-electrode covariance.\n"
        "Equal count: 100 fixed three-electrode subsets per region, using the same trial folds and independent noise estimates.\n"
        "Gray points/bars show subset medians/interquartile ranges, not confidence intervals or additional independent recordings.\n"
        "MTG contains only three electrodes: every subset is the same. Regional sampling and covariance structure still matter."
    )
    fig.text(0.055, 0.30, notes, fontsize=10.5, va="top", linespacing=1.5)
    fig.text(
        0.055,
        0.135,
        "S1's larger median HG-specific change than M1 also persists in the diagonal and equal-count summaries (descriptive).",
        fontsize=10.5,
    )
    finish_page(
        pdf,
        fig,
        figures,
        "06_sensitivity",
        "All 253 electrode-level estimates and balanced summaries are saved for every condition. Sensitivity checks have no extra p-value searches.\n"
        f"Recording days are the independent units. Global {global_representation} and regional distances use their own feature-count normalizations.",
        6,
    )


@plt.rc_context(CORE_STYLE)
def build_report(results_dir, global_representation="227D PCA"):
    results_dir = Path(results_dir)
    figures = results_dir / "figures"
    figures.mkdir(exist_ok=True)
    tables = read_results(results_dir)
    with PdfPages(results_dir / "Regional_Electrode_Results.pdf") as pdf:
        findings = overview_page(pdf, tables, figures, global_representation)
        separation_page(pdf, tables, figures)
        components_page(pdf, tables, figures)
        comparisons_page(pdf, tables, figures)
        actions_page(pdf, tables, figures)
        sensitivity_page(pdf, tables, figures, global_representation)
    (results_dir / "Findings.txt").write_text(
        "REGIONAL ELECTRODE FINDINGS\n\n" + "\n\n".join(findings) + "\n"
    )
    sources = list(ROOT.glob("*.py")) + [
        results_dir / "electrode_regions.csv",
        REGION_MAP,
        CHANNEL_MAP,
        ROOT.parent / "shared.py",
        ROOT.parent / "regional.py",
    ]
    (results_dir / "source_hashes.json").write_text(
        json.dumps(
            {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sources
            },
            indent=2,
        )
        + "\n"
    )
    print("Saved six-page Regional_Electrode_Results.pdf", flush=True)


# --- 2. Regional follow-up report ---


REGION_LABEL_MAP = {
    "M1": "M1",
    "S1": "S1",
    "MFGc": "MFGc",
    "Pars_Oper": "Pars oper.",
    "SMG": "SMG",
    "STG": "STG",
    "MTG": "MTG",
}
PARADIGMS = ["RealMovement", "Imagined", "Observed"]
PRETTY = {
    "RealMovement": "Real movement",
    "Imagined": "Imagined",
    "Observed": "Observed",
    "HG": "High gamma",
    "Delta": "Delta",
    "Beta": "Beta",
}
GESTURES = {0: "Bottle", 1: "Pen", 2: "Ball", 3: "Coin", 4: "Card", 5: "Book"}
COLORS = ["#225B85", "#D46A32", "#33866C", "#865A9B", "#A18E25", "#7496A7", "#B78395"]

FOLLOWUP_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.titleweight": "bold",
}


def page(title, subtitle):
    fig = plt.figure(figsize=(13.4, 8.4))
    fig.text(0.045, 0.96, title, fontsize=21, weight="bold", va="top", color="#18364C")
    fig.text(0.045, 0.904, subtitle, fontsize=10.5, va="top", linespacing=1.5)
    return fig


def finish(pdf, fig, output, filename, caption, number):
    fig.text(
        0.045,
        0.067,
        "\n".join(textwrap.wrap(caption, 178)),
        fontsize=8.5,
        va="top",
        color="#424A50",
    )
    fig.text(0.956, 0.025, str(number), ha="right", fontsize=9, color="#68747D")
    fig.savefig(output / "figures" / (filename + ".png"), dpi=180)
    pdf.savefig(fig)
    plt.close(fig)


def read_tables(source, output):
    tables = {}
    for name in [
        "grasp_identity_tests",
        "grasp_identity_window_tests",
        "grasp_pair_identity_tests",
        "geometry_tests",
        "geometry_window_tests",
        "geometry_days",
        "trajectory_tests",
        "window_change_tests",
        "regional_trajectory_contrasts",
    ]:
        tables[name] = pd.read_csv(output / (name + ".csv"), dtype={"Day": str})
    tables["time"] = pd.concat(
        [
            pd.read_csv(source / folder / "time.csv", dtype={"Day": str})
            for folder in ["object_grasp", "robot_state3"]
        ],
        ignore_index=True,
    )
    tables["time"] = tables["time"][
        tables["time"].Metric.eq("FullCovariance") & tables["time"].Scope.eq("Day")
    ]
    return tables


def identity_page(pdf, tables, output):
    tests = tables["grasp_identity_tests"]
    fig = page(
        "Grasps carry action information without reliable temporal strengthening",
        "High-gamma gesture information survives correction in all three paradigms.\n"
        "That tests which grasp is represented; the earlier endpoint tests asked whether separation changes.",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.21, top=0.76, wspace=0.34)
    maximum = max(abs(tests.MeanSeparation).max(), 1e-8)
    for axis, band in zip(axes, BANDS):
        current = tests[tests.Band.eq(band)]
        values = current.pivot(
            index="Region", columns="Paradigm", values="MeanSeparation"
        ).reindex(index=REGIONS, columns=PARADIGMS)
        adjusted = current.pivot(
            index="Region", columns="Paradigm", values="PHolm"
        ).reindex(index=REGIONS, columns=PARADIGMS)
        image = axis.imshow(
            values, cmap="RdBu_r", vmin=-maximum, vmax=maximum, aspect="auto"
        )
        axis.set(
            title=PRETTY[band],
            xticks=range(3),
            xticklabels=["Real · 6 days", "Imagined · 4", "Observed · 3"],
            yticks=range(7),
            yticklabels=[REGION_LABEL_MAP[r] for r in REGIONS],
        )
        axis.tick_params(axis="x", labelrotation=18)
        for row in range(7):
            for col in range(3):
                value = values.iloc[row, col]
                text = f"{value:.3f}" + (" *" if adjusted.iloc[row, col] < 0.05 else "")
                axis.text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(value) > maximum * 0.6 else "#1D2B34",
                )
    colorbar = fig.colorbar(image, ax=list(axes), fraction=0.018, pad=0.025)
    colorbar.set_label("Held-out crossnobis separation per electrode")
    fig.text(
        0.09,
        0.13,
        "* Holm p < .05 across 7 regions × 3 bands within each paradigm. M1: motor; S1: somatosensory; MFGc: caudal middle frontal.",
        fontsize=9,
    )
    finish(
        pdf,
        fig,
        output,
        "01_grasp_action_information",
        "A estimates gesture patterns, C estimates noise, and independent B trials test action information. Shuffle B labels within day/session; keep all seven windows together. Equal-day/window averages; 49,999 shuffles; positive one-sided tests. These are recording-conditional information tests, not tests of temporal change or new-day decoding.",
        1,
    )


def trajectory_page(pdf, tables, output, task, number):
    paradigms = PARADIGMS if task == "Grasp" else PARADIGMS[:2]
    table = tables["time"]
    current = table[table.Task.eq(task) & table.Seconds.ge(0)]
    title = (
        "Grasp: regional separation through the complete action interval"
        if task == "Grasp"
        else "Robot: regional separation during the common first 35 frames"
    )
    subtitle = (
        "Seven nonoverlapping 0.6-s windows cover State 3. No region/band has a corrected significant overall trend."
        if task == "Grasp"
        else "Six overlapping 0.4-s windows cover 1.4 s. Actual variable endpoints are tested separately, not plotted at a fixed time."
    )
    fig = page(title, subtitle)
    axes = fig.subplots(len(paradigms), 3, squeeze=False)
    fig.subplots_adjust(
        left=0.075, right=0.965, bottom=0.20, top=0.80, hspace=0.63, wspace=0.29
    )
    means = (
        current.groupby(["Paradigm", "Band", "Region", "Window", "Seconds"])
        .Distance.mean()
        .reset_index()
    )
    for row, paradigm in enumerate(paradigms):
        for col, band in enumerate(BANDS):
            axis = axes[row, col]
            selected = means[means.Paradigm.eq(paradigm) & means.Band.eq(band)]
            for region, color in zip(REGIONS, COLORS):
                values = selected[selected.Region.eq(region)].sort_values("Window")
                axis.plot(
                    values.Seconds,
                    values.Distance,
                    marker="o",
                    ms=2.5,
                    lw=1.8 if region in ["M1", "S1", "MFGc"] else 1.0,
                    color=color,
                    label=REGION_LABEL_MAP[region],
                )
            axis.axhline(0, color="#B0B7BC", lw=0.6)
            axis.set_title(f"{PRETTY[paradigm]} · {PRETTY[band]}", fontsize=10)
            if row == len(paradigms) - 1:
                axis.set_xlabel("Window center (s from State 3 onset)")
            if col == 0:
                axis.set_ylabel("Crossnobis / electrode")
            limits = means[means.Band.eq(band)].Distance
            lower, upper = min(limits.min(), 0), max(limits.max(), 0)
            padding = max((upper - lower) * 0.12, 0.001)
            axis.set_ylim(lower - padding, upper + padding)
            axis.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.105),
        ncol=7,
        frameon=False,
    )
    finish(
        pdf,
        fig,
        output,
        f"0{number}_{task.lower()}_window_trajectories",
        "Lines average within-day estimates equally across recording days; each point averages all action pairs. Same y-axis limits across paradigms within each task/band. Days, not windows, are inference units. Trend tests use the whole trajectory; from-start and adjacent-window tests retain their complete correction families. A nonsignificant trend does not mean absent gesture information.",
        number,
    )


def geometry_page(pdf, tables, output):
    tests = tables["geometry_tests"]
    conditions = [
        ("Grasp", "RealMovement"),
        ("Grasp", "Imagined"),
        ("Grasp", "Observed"),
        ("Robot", "RealMovement"),
        ("Robot", "Imagined"),
    ]
    region_pairs = list(combinations(REGIONS, 2))
    fig = page(
        "Cross-region geometry: agreement about which action pairs differ",
        "Spearman correlation compares the ordering of 15 grasp or 21 Robot pair distances.\n"
        "The two regional RDMs use disjoint trials; modest positive agreement does not mean identical representations.",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.15, right=0.94, bottom=0.20, top=0.76, wspace=0.31)
    maximum = max(0.1, abs(tests.MeanRho).max())
    for axis, band in zip(axes, BANDS):
        values, significant = np.zeros((len(region_pairs), len(conditions))), np.zeros(
            (len(region_pairs), len(conditions)), dtype=bool
        )
        for row, (first, second) in enumerate(region_pairs):
            for col, (task, paradigm) in enumerate(conditions):
                selected = tests[
                    tests.Band.eq(band)
                    & tests.Task.eq(task)
                    & tests.Paradigm.eq(paradigm)
                    & tests.RegionA.eq(first)
                    & tests.RegionB.eq(second)
                ].iloc[0]
                values[row, col] = selected.MeanRho
                significant[row, col] = selected.PHolm < 0.05
        image = axis.imshow(
            values, cmap="RdBu_r", vmin=-maximum, vmax=maximum, aspect="auto"
        )
        axis.set(
            title=PRETTY[band],
            xticks=range(5),
            xticklabels=[
                "Grasp\nreal",
                "Grasp\nimag.",
                "Grasp\nobs.",
                "Robot\nreal",
                "Robot\nimag.",
            ],
            yticks=range(len(region_pairs)),
            yticklabels=(
                [
                    f"{REGION_LABEL_MAP[a]} / {REGION_LABEL_MAP[b]}"
                    for a, b in region_pairs
                ]
                if band == "Delta"
                else []
            ),
        )
        axis.tick_params(axis="y", labelsize=8)
        axis.tick_params(axis="x", labelsize=8)
        for row, col in zip(*np.where(significant)):
            axis.text(
                col,
                row,
                "•",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if abs(values[row, col]) > maximum * 0.6 else "#111111",
            )
    colorbar = fig.colorbar(image, ax=list(axes), fraction=0.018, pad=0.025)
    colorbar.set_label("Mean independent-trial Spearman correlation")
    fig.text(
        0.15,
        0.125,
        "• Holm p < .05 across all 21 region pairs × 3 bands within each task/paradigm. All fixed windows are averaged equally.",
        fontsize=9,
    )
    finish(
        pdf,
        fig,
        output,
        "04_independent_regional_geometry",
        "Split each day/action into four disjoint pattern sets plus independent noise set C. Build one crossnobis RDM from sets 1/2 and the other from 3/4; correlate ranks, swap region directions, and average 20 splits. Relabel complete action RDMs independently per day (49,999 permutations, positive alternative). No independent-entry Pearson p-values are used. Similarity does not establish connectivity or information transfer.",
        4,
    )


def pair_page(pdf, tables, output):
    tests = tables["grasp_pair_identity_tests"]
    tests = tests[tests.Band.eq("HG")]
    fig = page(
        "Which grasp pairs have reproducible high-gamma differences?",
        "Each cell tests positive held-out separation for that pair, averaged over the seven windows.\n"
        "This establishes pair identity information; it does not establish that their separation grows during the trial.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.10, right=0.94, bottom=0.18, top=0.77, hspace=0.67, wspace=0.36
    )
    maximum = max(abs(tests.MeanSeparation).max(), 0.001)
    for row, region in enumerate(["S1", "MFGc"]):
        for col, paradigm in enumerate(PARADIGMS):
            axis = axes[row, col]
            selected = tests[tests.Region.eq(region) & tests.Paradigm.eq(paradigm)]
            matrix, adjusted = np.full((6, 6), np.nan), np.ones((6, 6))
            for item in selected.itertuples():
                matrix[item.Action1, item.Action2] = matrix[
                    item.Action2, item.Action1
                ] = item.MeanSeparation
                adjusted[item.Action1, item.Action2] = adjusted[
                    item.Action2, item.Action1
                ] = item.PHolm
            image = axis.imshow(matrix, cmap="RdBu_r", vmin=-maximum, vmax=maximum)
            count = int(selected.PHolm.lt(0.05).sum())
            axis.set(
                title=f"{region} · {PRETTY[paradigm]} · {count}/15 pairs",
                xticks=range(6),
                yticks=range(6),
                xticklabels=list(GESTURES.values()),
                yticklabels=list(GESTURES.values()),
            )
            axis.tick_params(axis="x", labelrotation=45, labelsize=8)
            axis.tick_params(axis="y", labelsize=8)
            for first, second in combinations(range(6), 2):
                if adjusted[first, second] < 0.05:
                    for x, y in [(first, second), (second, first)]:
                        axis.text(
                            x,
                            y,
                            "•",
                            ha="center",
                            va="center",
                            fontsize=13,
                            color=(
                                "white"
                                if abs(matrix[x, y]) > maximum * 0.6
                                else "#111111"
                            ),
                        )
    colorbar = fig.colorbar(image, ax=list(axes.ravel()), fraction=0.018, pad=0.025)
    colorbar.set_label("Held-out crossnobis separation per electrode")
    finish(
        pdf,
        fig,
        output,
        "05_named_grasp_pairs",
        "• Holm p < .05 across 7 regions × 3 bands × 15 pairs (315 tests) per paradigm. For each pair, shuffle ONLY those two labels within each held-out session; other gestures stay fixed. S1/MFGc are shown consistently across paradigms; the CSV retains every region and band. Colors share one scale; mirrored cells represent the same test.",
        5,
    )


def write_findings(tables, output):
    lines = [
        "REGIONAL EXTENSIONS — CURRENT FINDINGS",
        "",
        "GRASP ACTION IDENTITY (conditional held-out trial tests; not temporal-change tests)",
    ]
    for paradigm in PARADIGMS:
        selected = tables["grasp_identity_tests"]
        selected = selected[selected.Paradigm.eq(paradigm) & selected.PHolm.lt(0.05)]
        for band in BANDS:
            current = selected[selected.Band.eq(band)]
            description = (
                "; ".join(
                    f"{r.Region} (Holm p={p_text(r.PHolm)})"
                    for r in current.itertuples()
                )
                or "none"
            )
            lines.append(f"{paradigm} / {band}: {description}.")
    lines += [
        "",
        "INDEPENDENT-TRIAL REGIONAL GEOMETRY (overall fixed-window correspondence)",
    ]
    for row in tables["geometry_tests"].query("PHolm < .05").itertuples():
        lines.append(
            f"{row.Task}/{row.Paradigm}/{row.Band}: {row.RegionA}–{row.RegionB}, mean rho={row.MeanRho:.3f}, {row.PositiveDays}/{row.Days} positive days; Holm p={p_text(row.PHolm)}."
        )
    lines += ["", "REGIONAL TEMPORAL TRENDS (day-level, two-sided sign tests)"]
    for row in (
        tables["trajectory_tests"]
        .query("Metric == 'LinearSlope' and SignPHolm < .05")
        .itertuples()
    ):
        lines.append(
            f"{row.Task}/{row.Paradigm}/{row.Band}/{row.Region}: increasing on {row.Increasing}/{row.Days} days; Holm p={p_text(row.SignPHolm)}."
        )
    lines += ["", "NAMED GRASP PAIRS (all seven windows; pair-specific shuffled null)"]
    for row in tables["grasp_pair_identity_tests"].query("PHolm < .05").itertuples():
        lines.append(
            f"{row.Paradigm}/{row.Band}/{row.Region}: {GESTURES[row.Action1]}–{GESTURES[row.Action2]}, Holm p={p_text(row.PHolm)}."
        )
    lines += [
        "",
        "Interpretation: grasp information can be present without consistent temporal strengthening. These tests add anatomical information and do not overturn the earlier nonsignificant grasp temporal-change result. Independent-trial geometry correspondence describes pair relationships, not connectivity. One participant; conditional identity tests do not establish unseen-day generalization.",
    ]
    (output / "Findings.txt").write_text("\n".join(lines) + "\n")


@plt.rc_context(FOLLOWUP_STYLE)
def build_followup_report(source, output):
    source, output = Path(source), Path(output)
    (output / "figures").mkdir(exist_ok=True)
    tables = read_tables(source, output)
    with PdfPages(output / "Regional_Trajectories_and_Geometry.pdf") as pdf:
        identity_page(pdf, tables, output)
        trajectory_page(pdf, tables, output, "Grasp", 2)
        trajectory_page(pdf, tables, output, "Robot", 3)
        geometry_page(pdf, tables, output)
        pair_page(pdf, tables, output)
    write_findings(tables, output)

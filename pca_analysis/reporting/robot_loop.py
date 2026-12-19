"""Plots and PDF for the Robot feedback-mode comparison."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

import robot_loop as loop


# --- 1. Feedback comparison report ---


OPEN, CLOSED = "Imagined_OpenLoop", "Imagined_ClosedLoop"
COLORS = {OPEN: "#245B80", CLOSED: "#C16A36"}
PRETTY = {
    "Imagined_OpenLoop": "Imagined · open",
    "Imagined_ClosedLoop": "Imagined · closed",
    "Real_OpenLoop": "Real · open",
    "Real_ClosedLoop": "Real · closed (1 day)",
}
VIEWS = {"Primary35": "Same first 1.4 s", "ActualEndpoint": "Each actual endpoint"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def read(name):
    return pd.read_csv(loop.STATISTICS / f"{name}.csv", dtype={"Day": str})


def p_text(p):
    return f"{p:.3g}"


def page(title, subtitle):
    fig = plt.figure(figsize=(13.4, 8.4))
    fig.text(0.045, 0.96, title, fontsize=20, weight="bold", va="top", color="#18364C")
    fig.text(0.045, 0.908, subtitle, fontsize=10.5, va="top")
    return fig


def finish(pdf, fig, name, caption, number):
    fig.text(
        0.045,
        0.073,
        "\n".join(textwrap.wrap(caption, 174)),
        fontsize=8.5,
        va="top",
        color="#414A52",
    )
    fig.text(0.956, 0.025, str(number), ha="right", fontsize=9)
    fig.savefig(loop.RESULTS / "figures" / (name + ".png"), dpi=170)
    pdf.savefig(fig)
    plt.close(fig)


def matching(frame, metric):
    parts = []
    for condition in [OPEN, CLOSED]:
        x = frame[frame.Condition.eq(condition)].copy()
        if metric.endswith("Share"):
            x = x[x.TotalChange.gt(1e-12)]
        parts.append(x[["Day", metric]])
    return parts[0].merge(
        parts[1], on="Day", suffixes=("_Open", "_Closed"), validate="one_to_one"
    )


def findings_lines():
    comparisons = read("global_mode_comparisons")
    balanced = read("balanced_global_mode_comparisons")
    lines = [
        "ROBOT LOOP COMPARISON — MAIN FINDINGS",
        "",
        "Primary contrast: imagined BCI_Fixed (closed) minus Imagined (open), paired shared recording dates.",
    ]
    within = read("global_within")
    for condition in [OPEN, CLOSED]:
        for view in loop.PRIMARY_VIEWS:
            selected = within[within.Condition.eq(condition) & within.View.eq(view)]
            text = "; ".join(
                f"{r.Band} {int(r.Increasing)}/{int(r.Days)} increases, Holm p={p_text(r.SignPHolm)}"
                for r in selected.itertuples()
            )
            lines.append(f"{PRETTY[condition]} / {view}: {text}.")
    for view in loop.PRIMARY_VIEWS:
        selected = comparisons[comparisons.View.eq(view) & comparisons.PHolm.lt(0.05)]
        lines.append(f"\nGLOBAL MODE DIFFERENCES — {view}")
        if selected.empty:
            lines.append(
                "No corrected difference in normalized gain, specific share or fraction of decreasing pairs."
            )
        for r in selected.itertuples():
            control = balanced[
                balanced.Band.eq(r.Band)
                & balanced.View.eq(view)
                & balanced.Metric.eq(r.Metric)
            ].iloc[0]
            lines.append(
                f"{r.Band}/{r.Metric}: open median={r.MedianA:.5g}, closed={r.MedianB:.5g}; paired days={r.MatchedDays}; Holm p={p_text(r.PHolm)}; matched-count p={p_text(control.PHolm)}."
            )
    for name, label in [
        ("global_trajectory_mode_comparisons", "WHOLE-PREFIX TRAJECTORY DIFFERENCES"),
        ("regional_mode_comparisons", "REGIONAL MODE DIFFERENCES"),
        ("regional_geometry_mode_comparisons", "REGIONAL GEOMETRY MODE DIFFERENCES"),
        (
            "common_noise_regional_mode_comparisons",
            "MATCHED-COUNT COMMON-NOISE REGIONAL CONTROL",
        ),
    ]:
        lines.append("\n" + label)
        table = read(name)
        selected = table[table.PHolm.lt(0.05)]
        if selected.empty:
            lines.append("No corrected comparisons.")
        for r in selected.itertuples():
            identity = "/".join(
                str(getattr(r, c))
                for c in [
                    "Region",
                    "RegionA",
                    "RegionB",
                    "Band",
                    "View",
                    "Window",
                    "Metric",
                ]
                if hasattr(r, c)
            )
            lines.append(
                f"{identity}: open={r.MedianA:.5g}, closed={r.MedianB:.5g}, matched={r.MatchedDays}, p={p_text(r.PHolm)}."
            )
    lines += [
        "\nDIRECT SAME-MOVEMENT MODE SHIFTS (COMMON PREFIX)",
        "SharedChange and SpecificChange measure closed-minus-open neural-pattern vectors at the same time, not beginning-to-end changes. Change measures the difference in movement separation.",
    ]
    table = read("direct_mode_shift_tests")
    for r in table[
        table.View.eq("MeanFixedPrefix") & table.PHolm.lt(0.05)
    ].itertuples():
        lines.append(
            f"{r.Region}/{r.Band}/{r.Metric}: median={r.MedianChange:.5g}, positive={r.Increasing}/{r.Days}, Holm p={p_text(r.PHolm)}."
        )
    lines.append("\nDIRECT SHARED-VERSUS-SPECIFIC MODE SHIFT")
    components = read("direct_mode_component_comparisons")
    for r in components[
        components.View.eq("MeanFixedPrefix") & components.SignPHolm.lt(0.05)
    ].itertuples():
        lines.append(
            f"{r.Region}/{r.Band}: shared median={r.MedianShared:.5g}, specific={r.MedianSpecific:.5g}; shared larger {r.Increasing}/{r.Days} dates, Holm sign p={p_text(r.SignPHolm)}."
        )
    lines += ["\nGRASP REFERENCES / OPEN-LOOP REAL VERSUS IMAGINED"]
    for name in [
        "global_grasp_comparisons",
        "regional_grasp_comparisons",
        "global_real_imagined_comparisons",
        "regional_real_imagined_comparisons",
    ]:
        table = read(name)
        selected = table[table.PHolm.lt(0.05)]
        lines.append(f"{name}: {len(selected)} corrected contrasts.")
        for r in selected.itertuples():
            lines.append(
                "/".join(
                    str(getattr(r, c))
                    for c in ["Condition", "Region", "Band", "View", "Metric"]
                    if hasattr(r, c)
                )
                + f": p={p_text(r.PHolm)}."
            )
    lines += [
        "\nOpen-loop trials have no online success outcome; no recorded success is not failure. Actual endpoints occur at different elapsed times. Separate PCA fits retain >=99% in each mode/band; regional features remain physical electrodes. The one real closed-loop day is descriptive, not evidence for a general real-movement mode effect."
    ]
    return lines


def overview(pdf, lines):
    cohorts = pd.read_csv(loop.RESULTS / "cohorts.csv")
    fig = page(
        "Robot open loop versus BCI Fixed closed loop",
        "Same task and movements; different feedback setting. Main mode comparisons pair 15 recording dates.",
    )
    ax = fig.add_axes([0.045, 0.61, 0.91, 0.23])
    ax.axis("off")
    rows = [
        [
            PRETTY[r.Condition],
            f"{r.AllTrials} / {r.AllDays}",
            f"{r.AnalysisTrials} / {r.AnalysisDays}",
            f"{r.MedianState3Seconds:.1f} s",
        ]
        for r in cohorts.itertuples()
    ]
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Condition",
            "All trials / days",
            "Eligible trials / days",
            "Median State 3",
        ],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.0)
    highlights = [
        "Both imagined modes show reliable within-trial differentiation; the old pooled result was not exclusive to BCI Fixed.",
        "Global normalized gain, specific share and decreasing-pair fraction show no corrected mode difference during the identical first 1.4 seconds.",
        "At actual endpoints, HG specific share stays higher closed-loop after equal-count control: 43% versus 28%, corrected p=.0011. Endpoint times differ.",
        "Early HG differences between modes are mainly shared in M1 and S1: shared change exceeds movement-specific change on 15/15 dates (p=.0026).",
    ]
    for y, text in zip([0.50, 0.40, 0.30, 0.20], highlights):
        fig.text(
            0.055,
            y,
            "• " + "\n".join(textwrap.wrap(text, 139)),
            fontsize=11.5,
            va="top",
        )
    retained = pd.read_csv(
        loop.RESULTS / "pca_retained_variance.csv"
    ).RetainedVariance.min()
    finish(
        pdf,
        fig,
        "01_overview",
        f"227 PCs fitted separately per condition/band after excluding channels 107/112/117 (zero-based); lowest retained variance {retained:.3%}. Estimation requires at least six trials of every movement on a condition/day; excluded combinations remain in trial_audit.csv. Real closed loop has one day. Open-loop success is not assessed.",
        1,
    )


def global_comparison(pdf, metric, number):
    endpoints = read("global_day_endpoints")
    tests = read("global_mode_comparisons")
    control = read("balanced_global_mode_comparisons")
    title = (
        "Does separation grow differently between modes?"
        if metric == "NormalizedChange"
        else "Does the movement-specific share differ between modes?"
    )
    fig = page(
        title,
        "Blue = open loop; orange = closed loop. Every panel uses the same matched-date comparison.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.075, right=0.965, top=0.80, bottom=0.19, wspace=0.32, hspace=0.52
    )
    for row, view in enumerate(loop.PRIMARY_VIEWS):
        for col, band in enumerate(loop.BANDS):
            axis = axes[row, col]
            frame = endpoints[endpoints.Band.eq(band) & endpoints.View.eq(view)]
            matched = matching(frame, metric)
            if metric == "NormalizedChange":
                for r in matched.itertuples():
                    axis.plot(
                        [0, 1],
                        [r.NormalizedChange_Open, r.NormalizedChange_Closed],
                        color="#B8BEC4",
                        lw=0.7,
                        alpha=0.65,
                    )
                for x, name, color in [
                    (0, metric + "_Open", COLORS[OPEN]),
                    (1, metric + "_Closed", COLORS[CLOSED]),
                ]:
                    axis.scatter(
                        np.full(len(matched), x),
                        matched[name],
                        s=17,
                        color=color,
                        zorder=3,
                    )
                axis.set_ylim(-1.05, 1.05)
            else:
                for x, name, color in [
                    (0, metric + "_Open", COLORS[OPEN]),
                    (1, metric + "_Closed", COLORS[CLOSED]),
                ]:
                    q = matched[name].quantile([0.25, 0.5, 0.75])
                    axis.vlines(x, q.iloc[0], q.iloc[2], color=color, lw=5, alpha=0.65)
                    axis.scatter(x, q.iloc[1], s=45, color=color, zorder=3)
                axis.set_ylim(-0.15, 1.05)
            result = tests[
                tests.Band.eq(band) & tests.View.eq(view) & tests.Metric.eq(metric)
            ].iloc[0]
            sensitivity = control[
                control.Band.eq(band)
                & control.View.eq(view)
                & control.Metric.eq(metric)
            ].iloc[0]
            axis.set_title(
                f"{band} | {VIEWS[view]}\np={p_text(result.PHolm)}; count-balanced p={p_text(sensitivity.PHolm)}",
                fontsize=10,
            )
            axis.set(xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=["Open", "Closed"])
            axis.axhline(0, color="gray", lw=0.6)
            axis.grid(axis="y", alpha=0.15)
            if col == 0:
                axis.set_ylabel(
                    "Normalized separation gain"
                    if metric == "NormalizedChange"
                    else "Movement-specific share"
                )
    caption = (
        "Dots = days; connecting lines pair the same date. Gain=(end−start)/(|end|+|start|), not ordinary percentage growth. "
        if metric == "NormalizedChange"
        else "Dots = matched-day medians; thick bars = middle 50% of days, not confidence intervals. Share=specific/(shared+specific). "
    )
    finish(
        pdf,
        fig,
        f"0{number}_global_{metric}",
        caption
        + "First 1.4 s compares 0–0.4 with 1.0–1.4 s; actual endpoint compares first and each final 0.4 s. Holm across all 18 band/metric/view tests. Count-balanced controls retain equal trials per day/movement on the same 15 dates; PCA bases are reused.",
        number,
    )


def regional_comparison(pdf):
    tests = read("regional_mode_comparisons")
    tests = tests[tests.Metric.eq("SpecificShare")]
    low = min(0.0, tests.MedianA.min(), tests.MedianB.min()) - 0.05
    high = max(1.0, tests.MedianA.max(), tests.MedianB.max()) + 0.05
    fig = page(
        "Where does the movement-specific share differ?",
        "All seven mapped regions and all three bands; matched dates. * Corrected closed-versus-open difference.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.10, right=0.965, top=0.80, bottom=0.18, wspace=0.35, hspace=0.50
    )
    for i, view in enumerate(loop.PRIMARY_VIEWS):
        for j, band in enumerate(loop.BANDS):
            axis = axes[i, j]
            frame = (
                tests[tests.View.eq(view) & tests.Band.eq(band)]
                .set_index("Region")
                .reindex(loop.REGIONS)
            )
            y = np.arange(7)
            axis.hlines(y, frame.MedianA, frame.MedianB, color="#B2BAC2")
            axis.scatter(frame.MedianA, y, color=COLORS[OPEN], label="Open", s=22)
            axis.scatter(
                frame.MedianB, y, color=COLORS[CLOSED], label="Closed", s=22, marker="s"
            )
            for k, r in enumerate(frame.itertuples()):
                if r.PHolm < 0.05:
                    axis.annotate(
                        "*",
                        (max(r.MedianA, r.MedianB), k),
                        xytext=(5, 0),
                        textcoords="offset points",
                    )
            axis.set(
                yticks=y, yticklabels=loop.REGIONS, title=f"{band} | {VIEWS[view]}"
            )
            axis.invert_yaxis()
            axis.axvline(0, color="gray", lw=0.6)
            axis.grid(axis="x", alpha=0.15)
            axis.set_xlim(low, high)
            if i == 1:
                axis.set_xlabel("Median movement-specific share")
    finish(
        pdf,
        fig,
        "04_regional_share",
        "Blue = open, orange = closed; lines join matched-date medians. All panels share an axis. Regional physical-electrode estimates, not PCA contributions. Signed ratios can leave 0–1; none are clipped. Holm includes all 126 region/band/metric/view contrasts. Specific magnitude and normalized gain are also retained in the CSV. Stars compare modes directly.",
        4,
    )


def regional_trajectories(pdf):
    time = loop.read_stage("regional", "time")
    time = time[time.Scope.eq("Day") & time.Band.eq("HG")]
    dates = set(json_dates())
    time = time[time.Day.isin(dates) & time.Condition.isin([OPEN, CLOSED])]
    fig = page(
        "Regional high gamma through the trial",
        "Same 15 dates. Top: identical elapsed times. Bottom: eight equal fractions of each complete variable State 3.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.08, right=0.965, top=0.80, bottom=0.19, wspace=0.30, hspace=0.48
    )
    for col, region in enumerate(["M1", "S1", "MFGc"]):
        for row, kind in enumerate(["Fixed", "Relative"]):
            axis = axes[row, col]
            for condition in [OPEN, CLOSED]:
                frame = time[time.Region.eq(region) & time.Condition.eq(condition)]
                frame = (
                    frame[frame.Window.lt(6)]
                    if kind == "Fixed"
                    else frame[frame.Window.ge(7)]
                )
                mean = frame.groupby("Window").Distance.mean()
                x = (
                    np.arange(len(mean)) * 0.2 + 0.18
                    if kind == "Fixed"
                    else (np.arange(8) + 0.5) / 8
                )
                axis.plot(
                    x,
                    mean,
                    color=COLORS[condition],
                    marker="o",
                    ms=3,
                    label="Open" if condition == OPEN else "Closed",
                )
            axis.set_title(region + " | " + kind, fontsize=11)
            axis.axhline(0, color="gray", lw=0.6)
            axis.grid(alpha=0.15)
            axis.set_xlabel(
                "Seconds from State 3 onset"
                if kind == "Fixed"
                else "Fraction of complete State 3"
            )
            if col == 0:
                axis.set_ylabel("Movement separation / electrode")
    axes[0, 0].legend(fontsize=9)
    finish(
        pdf,
        fig,
        "05_regional_trajectories",
        "Each point averages 21 movement-pair distances, then days equally. Bottom rows are descriptive: open-loop median duration is 5.0 s, closed-loop 1.8 s, and their relative bins have different physical widths. These curves do not compare equivalent elapsed times. All seven regions and three bands are retained in time.csv; HG examples use the same three predefined regions.",
        5,
    )


def json_dates():
    import json

    return json.loads((loop.RESULTS / "matched_dates.json").read_text())


def information_geometry(pdf):
    identity = read("regional_movement_identity_tests")
    limit = max(
        identity[identity.Condition.isin([OPEN, CLOSED])].MeanSeparation.abs().max(),
        0.001,
    )
    geometry = read("regional_geometry_mode_comparisons")
    days = read("regional_geometry_days")
    days = days[days.Window.eq(-1) & days.Day.isin(json_dates())]
    fig = page(
        "Movement information and regional agreement",
        "Top: does each mode carry movement information? Bottom: do modes differ in cross-region agreement on the SAME dates?",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.10, right=0.965, top=0.80, bottom=0.18, wspace=0.32, hspace=0.52
    )
    for col, band in enumerate(loop.BANDS):
        axis = axes[0, col]
        selected = identity[
            identity.Band.eq(band) & identity.Condition.isin([OPEN, CLOSED])
        ]
        values = selected.pivot(
            index="Region", columns="Condition", values="MeanSeparation"
        ).reindex(index=loop.REGIONS, columns=[OPEN, CLOSED])
        p = selected.pivot(
            index="Region", columns="Condition", values="PHolm"
        ).reindex_like(values)
        axis.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        for i in range(7):
            for j in range(2):
                axis.text(
                    j,
                    i,
                    f"{values.iloc[i,j]:.3f}" + ("*" if p.iloc[i, j] < 0.05 else ""),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(values.iloc[i, j]) > 0.6 * limit else "black",
                )
        axis.set(
            yticks=range(7),
            yticklabels=loop.REGIONS,
            xticks=[0, 1],
            xticklabels=["Open (17 days)", "Closed (37)"],
            title=band + " | information",
        )
        axis = axes[1, col]
        for i, (a, b) in enumerate([("M1", "S1"), ("M1", "MFGc"), ("S1", "MFGc")]):
            frame = days[days.Band.eq(band) & days.RegionA.eq(a) & days.RegionB.eq(b)]
            matched = matching(frame, "Rho")
            for x, c in [(-0.12, OPEN), (0.12, CLOSED)]:
                axis.scatter(
                    i + x,
                    matched["Rho_Open" if c == OPEN else "Rho_Closed"].mean(),
                    color=COLORS[c],
                    s=35,
                )
            r = geometry[
                geometry.Band.eq(band)
                & geometry.RegionA.eq(a)
                & geometry.RegionB.eq(b)
                & geometry.Window.eq(-1)
            ].iloc[0]
            axis.text(
                i,
                0.98,
                "*" if r.PHolm < 0.05 else "ns",
                transform=axis.get_xaxis_transform(),
                ha="center",
                fontsize=9,
            )
        axis.set(
            xticks=range(3),
            xticklabels=["M1/S1", "M1/MFGc", "S1/MFGc"],
            ylim=(-0.12, 0.7),
            title=band + " | agreement",
        )
        axis.axhline(0, color="gray", lw=0.6)
        if col == 0:
            axis.set_ylabel("Independent-trial rank correlation")
    finish(
        pdf,
        fig,
        "06_information_geometry",
        "Information averages the same first six windows (1.4 s): shuffle whole-trial labels within sessions; Holm across 21 regional band tests per condition. Stars at top show information within a mode, not a difference between modes. Bottom: rank agreement on 21 movement pairs from disjoint trials; mode stars test the difference directly, Holm across 126 region-pair/band/view contrasts. Individual movement-pair information and all per-window tests are saved separately.",
        6,
    )


def common_noise(pdf):
    tests = read("direct_mode_shift_tests")
    days = read("direct_mode_shift_days")
    days = days[days.View.eq("MeanFixedPrefix")]
    fig = page(
        "Do the SAME movement patterns differ between modes?",
        "Closed minus open at the same six fixed windows, with equal trial counts and ONE jointly estimated regional noise metric.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.08, right=0.965, top=0.80, bottom=0.19, wspace=0.33, hspace=0.53
    )
    for col, band in enumerate(loop.BANDS):
        frame = days[days.Band.eq(band)]
        for row, metrics in enumerate([["SharedChange", "SpecificChange"], ["Change"]]):
            axis = axes[row, col]
            for metric, color, offset in zip(
                metrics, ["#8B959F", "#245B80"], [-0.14, 0.14] if row == 0 else [0]
            ):
                values = frame.groupby("Region")[metric].median().reindex(loop.REGIONS)
                axis.bar(
                    np.arange(7) + offset,
                    values,
                    width=0.28 if row == 0 else 0.5,
                    color=color,
                    label=metric,
                )
                for i, region in enumerate(loop.REGIONS):
                    r = tests[
                        tests.Region.eq(region)
                        & tests.Band.eq(band)
                        & tests.View.eq("MeanFixedPrefix")
                        & tests.Metric.eq(metric)
                    ].iloc[0]
                    if r.PHolm < 0.05:
                        axis.annotate(
                            "*",
                            (i + offset, values.iloc[i]),
                            xytext=(0, 4),
                            textcoords="offset points",
                            ha="center",
                            fontsize=9,
                        )
            axis.set_xticks(range(7), loop.REGIONS, rotation=50, ha="right")
            axis.set_title(band, fontsize=11)
            axis.axhline(0, color="gray", lw=0.6)
            axis.grid(axis="y", alpha=0.15)
            if col == 0:
                axis.set_ylabel(
                    "Mode-pattern shift / electrode"
                    if row == 0
                    else "Closed − open movement separation"
                )
    axes[0, 0].legend(
        labels=["Shared mode shift", "Movement-specific mode shift"], fontsize=7
    )
    finish(
        pdf,
        fig,
        "07_common_noise",
        "Top: shared = mode shift common across seven movements; specific = remaining action-specific shift. These are closed-minus-open vectors AT THE SAME TIME, not temporal drift within a trial. Bottom: direct difference in movement separation under that same common covariance; positive means closed is more distinct. Matched dates and counts, independent A/B/C trial groups; 126-test family (all regions, bands, components, prefix and actual endpoint).",
        7,
    )


def movement_reference_page(pdf):
    actions, pairs = read("global_action_changes"), read("global_pair_changes")
    rows = []
    for condition in [OPEN, CLOSED]:
        for band in loop.BANDS:
            record = [PRETTY[condition], band]
            for view in loop.PRIMARY_VIEWS:
                a = actions[
                    actions.Condition.eq(condition)
                    & actions.Band.eq(band)
                    & actions.View.eq(view)
                ]
                p = pairs[
                    pairs.Condition.eq(condition)
                    & pairs.Band.eq(band)
                    & pairs.View.eq(view)
                ]
                record.append(
                    f"{a.SignPHolm.lt(.05).sum()}/7; {p.SignPHolm.lt(.05).sum()}/21"
                )
            rows.append(record)
    fig = page(
        "Which movements change, and what happens to the task references?",
        "Temporal-change counts include corrected tests; individual IDs and all estimates remain in the CSVs.",
    )
    ax = fig.add_axes([0.045, 0.43, 0.91, 0.40])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Condition",
            "Band",
            "First 1.4 s: actions; pairs",
            "Actual end: actions; pairs",
        ],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    messages = []
    for name, label in [
        ("global_grasp_comparisons", "Global Robot-versus-grasp"),
        ("regional_grasp_comparisons", "Regional Robot-versus-grasp"),
        ("global_real_imagined_comparisons", "Global open-loop real-versus-imagined"),
        (
            "regional_real_imagined_comparisons",
            "Regional open-loop real-versus-imagined",
        ),
    ]:
        data = read(name)
        n = int(data.PHolm.lt(0.05).sum())
        messages.append(
            f"{label}: {n} corrected contrasts. Full effect sizes, paired-day counts and nonsignificant controls are saved."
        )
    for y, text in zip([0.36, 0.29, 0.22, 0.15], messages):
        fig.text(0.055, y, textwrap.fill(text, 145), fontsize=11, va="top")
    finish(
        pdf,
        fig,
        "08_movements_and_references",
        "Movement IDs 1–7 retain the verified source mapping; no unverified body-part labels are assigned. Pair/action changes use both endpoint views in their full families. Grasp references use the original PCA fits and physical regional results with all original days; no unnecessary grasp refit is performed. Open-loop success is unmeasured; the real closed-loop condition remains descriptive (one day).",
        8,
    )


def build_report():
    (loop.RESULTS / "figures").mkdir(exist_ok=True)
    lines = findings_lines()
    (loop.RESULTS / "Findings.txt").write_text("\n".join(lines) + "\n")
    with PdfPages(loop.RESULTS / "Robot_Open_vs_Closed_Loop.pdf") as pdf:
        overview(pdf, lines)
        global_comparison(pdf, "NormalizedChange", 2)
        global_comparison(pdf, "SpecificShare", 3)
        regional_comparison(pdf)
        regional_trajectories(pdf)
        information_geometry(pdf)
        common_noise(pdf)
        movement_reference_page(pdf)
    print("Saved eight-page loop report and complete findings", flush=True)

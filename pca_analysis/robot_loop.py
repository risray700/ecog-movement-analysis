"""Compare Robot open-loop Imagined with closed-loop BCI Fixed."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import pca
from regional import (
    estimate_regions,
    make_result_tables,
    make_balanced_summary,
    region_difference_tests,
)
from regional_followups import geometry_condition, grasp_identity_condition
from shared import (
    RESULTS_ROOT,
    adjust_families,
    describe_change,
    estimate_condition,
    rank_permutation,
    signed_rank_test,
)


# --- 1. Trial groups and windows ---


ROOT = Path(__file__).resolve().parent
RESULTS = RESULTS_ROOT / "robot_loop"
REGIONAL_RESULTS = pca.RESULTS / "regional"
CONDITIONS = {
    "Imagined_OpenLoop": ("Imagined", "Imagined"),
    "Imagined_ClosedLoop": ("Imagined", "BCI_Fixed"),
    "Real_OpenLoop": ("RealMovement", "Imagined"),
    "Real_ClosedLoop": ("RealMovement", "BCI_Fixed"),
}
BANDS = list(pca.BANDS)
REPEATS = 50
GEOMETRY_REPEATS = 20
PERMUTATIONS = 49999
SEED = 20261215
REGIONS = ["M1", "S1", "MFGc", "Pars_Oper", "SMG", "STG", "MTG"]
RELATIVE_WINDOWS = 8
BASE_WINDOWS, ENDPOINTS, NOISE, VIEWS = pca.windows_and_views("Robot")
WINDOWS = BASE_WINDOWS + [
    dict(
        Window=7 + i,
        StartFrame=-2,
        StopFrameExclusive=-2,
        Seconds=-2,
        Label=f"State3 fraction {i}/8–{i+1}/8",
        RelativeCenter=(i + 0.5) / 8,
    )
    for i in range(RELATIVE_WINDOWS)
]


# --- 2. Measure each mode and run the controls ---


def audit_cohorts():
    tables, summaries = [], []
    for label, (paradigm, raw_condition) in CONDITIONS.items():
        table = pca.read_metadata("Robot", paradigm)
        table = table[table.raw_condition.eq(raw_condition)].copy()
        table["Condition"] = label
        table["Mode"] = "ClosedLoop" if raw_condition == "BCI_Fixed" else "OpenLoop"
        # Confirm source-folder labels independently of the metadata column.
        assert table.raw_file.map(lambda x: f"/{raw_condition}/" in str(x)).all()
        counts = (
            table.groupby(["Day", "Target"])
            .size()
            .unstack("Target")
            .reindex(columns=range(1, 8), fill_value=0)
            .fillna(0)
        )
        good_days = counts.index[counts.min(axis=1).ge(6)]
        table["AnalysisEligible"] = table.Day.isin(good_days)
        table["ExclusionReason"] = np.where(
            table.AnalysisEligible,
            "",
            "Fewer than six trials for at least one movement on this condition/day",
        )
        tables.append(table)
        selected = table[table.AnalysisEligible]
        summaries.append(
            dict(
                Condition=label,
                Paradigm=paradigm,
                Mode=table.Mode.iloc[0],
                AllTrials=len(table),
                AllDays=table.Day.nunique(),
                AnalysisTrials=len(selected),
                AnalysisDays=selected.Day.nunique(),
                MedianState3Seconds=selected.State3Bins.median() / 25,
                MinState3Seconds=selected.State3Bins.min() / 25,
                MaxState3Seconds=selected.State3Bins.max() / 25,
                RecordedSuccesses=int(selected.success.sum()),
            )
        )
    full = pd.concat(tables, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    full.to_csv(RESULTS / "trial_audit.csv", index=False)
    pd.DataFrame(summaries).to_csv(RESULTS / "cohorts.csv", index=False)
    full[~full.AnalysisEligible].to_csv(RESULTS / "excluded_trials.csv", index=False)
    summary = full.groupby(["Condition", "Day"]).agg(
        Trials=("Trial", "size"),
        Eligible=("AnalysisEligible", "first"),
        MedianState3Seconds=("State3Bins", lambda x: x.median() / 25),
    )
    summary.to_csv(RESULTS / "day_audit.csv")
    eligible = full[full.AnalysisEligible]
    first = set(eligible[eligible.Condition.eq("Imagined_OpenLoop")].Day)
    second = set(eligible[eligible.Condition.eq("Imagined_ClosedLoop")].Day)
    shared = sorted(first & second)
    assert len(shared) == 15
    (RESULTS / "matched_dates.json").write_text(json.dumps(shared, indent=2) + "\n")
    # Use the same 253 mapped electrodes as the main analysis.
    electrodes = pd.read_csv(REGIONAL_RESULTS / "electrode_regions.csv")
    np.testing.assert_array_equal(electrodes.Channel, pca.CHANNELS)
    electrodes.to_csv(RESULTS / "electrode_regions.csv", index=False)
    return full


def condition_metadata(label):
    data = pd.read_csv(RESULTS / "trial_audit.csv", dtype={"Day": str, "Session": str})
    return data[data.Condition.eq(label) & data.AnalysisEligible].reset_index(drop=True)


def physical_windows(metadata, band):
    """Average the fixed prefix, actual ending, and duration-scaled windows in State 3."""
    vectors = np.empty((len(metadata), len(WINDOWS), 253))
    for indices, block, valid in pca.feature_blocks("Robot", band, metadata):
        lengths = metadata.loc[indices, "State3Bins"].to_numpy(int)
        for j, trial in enumerate(block):
            n = lengths[j]
            assert valid[j].sum() == n
            for window in BASE_WINDOWS:
                start, stop = window["StartFrame"], window["StopFrameExclusive"]
                if start == -1:
                    start, stop = n - 10, n
                assert 0 <= start < stop <= n
                vectors[indices[j], window["Window"]] = trial[start:stop].mean(axis=0)
            bounds = np.linspace(0, n, RELATIVE_WINDOWS + 1).astype(int)
            assert bounds[0] == 0 and bounds[-1] == n and np.all(np.diff(bounds) > 0)
            for i in range(RELATIVE_WINDOWS):
                vectors[indices[j], 7 + i] = trial[bounds[i] : bounds[i + 1]].mean(
                    axis=0
                )
    assert np.isfinite(vectors).all()
    return vectors


def save_tables(tables, folder, condition, band):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table.empty:
            continue
        table = table.assign(Condition=condition, Band=band)
        table.to_csv(folder / f"{name}.csv", index=False)


def estimate_global():
    variance = []
    for condition in CONDITIONS:
        metadata = condition_metadata(condition)
        folder = RESULTS / "windows" / condition
        folder.mkdir(parents=True, exist_ok=True)
        metadata.to_csv(folder / "metadata.csv", index=False)
        for band in BANDS:
            print(f"{condition}/{band}: fit PCA and calculate windows", flush=True)
            model, rows = pca.fit_model(
                "Robot", band, {condition: metadata}, condition, results_dir=RESULTS
            )
            variance.extend(rows)
            physical = physical_windows(metadata, band)
            projected = (physical - model["mean"]) @ model["components"].T
            np.savez_compressed(
                folder / f"{band}.npz",
                physical=physical,
                projected=projected,
                labels=metadata.Target.to_numpy(),
                days=metadata.Day.to_numpy(str),
            )
            tables = estimate_condition(
                projected,
                metadata.Target,
                metadata.Day,
                WINDOWS,
                VIEWS,
                NOISE,
                repeats=REPEATS,
                seed=SEED,
            )
            save_tables(tables, RESULTS / "global" / condition / band, condition, band)
            print(f"{condition}/{band}: global finished", flush=True)
    pd.DataFrame(variance).to_csv(RESULTS / "pca_retained_variance.csv", index=False)


def estimate_regional():
    electrodes = pd.read_csv(RESULTS / "electrode_regions.csv")
    balanced = pd.read_csv(REGIONAL_RESULTS / "balanced_channel_sets.csv")
    for condition in CONDITIONS:
        metadata = condition_metadata(condition)
        for band in BANDS:
            print(f"{condition}/{band}: regional estimation", flush=True)
            with np.load(RESULTS / "windows" / condition / f"{band}.npz") as data:
                physical = data["physical"]
            estimates = estimate_regions(
                physical,
                metadata.Target,
                metadata.Day,
                electrodes,
                WINDOWS,
                VIEWS,
                NOISE,
                repeats=REPEATS,
                seed=SEED,
            )
            tables = make_result_tables(estimates, electrodes, WINDOWS, VIEWS)
            tables["balanced_summary"] = make_balanced_summary(
                tables["electrodes"], balanced
            )
            save_tables(
                tables, RESULTS / "regional" / condition / band, condition, band
            )
            # Geometry includes fixed prefix and a separate actual-endpoint estimate.
            output = RESULTS / "regional_extensions" / "Robot" / condition / band
            output.mkdir(parents=True, exist_ok=True)
            geometry_condition(
                physical[:, :7],
                metadata,
                electrodes,
                BASE_WINDOWS,
                NOISE,
                output,
                GEOMETRY_REPEATS,
                PERMUTATIONS,
                SEED,
            )
            # Compare action information over the same first 1.4 s in both modes.
            # The grasp estimator also works with seven Robot actions.
            grasp_identity_condition(
                physical[:, :6],
                metadata,
                electrodes,
                BASE_WINDOWS[:6],
                [0, 5],
                output,
                PERMUTATIONS,
                SEED,
            )
            for path in output.glob("grasp_*.csv"):
                path.replace(
                    path.with_name(path.name.replace("grasp_", "movement_", 1))
                )
            print(
                f"{condition}/{band}: regional geometry and information finished",
                flush=True,
            )


def balanced_pair_indices():
    first, second = (
        condition_metadata(c) for c in ["Imagined_OpenLoop", "Imagined_ClosedLoop"]
    )
    dates = sorted(set(first.Day) & set(second.Day))
    rng = np.random.default_rng(SEED)
    a, b = [], []
    for day in dates:
        for target in range(1, 8):
            ia = first.index[first.Day.eq(day) & first.Target.eq(target)].to_numpy()
            ib = second.index[second.Day.eq(day) & second.Target.eq(target)].to_numpy()
            count = min(len(ia), len(ib))
            assert count >= 6
            a.extend(rng.choice(ia, count, replace=False))
            b.extend(rng.choice(ib, count, replace=False))
    return np.array(a), np.array(b)


def estimate_controls():
    indices = balanced_pair_indices()
    conditions = ["Imagined_OpenLoop", "Imagined_ClosedLoop"]
    electrodes = pd.read_csv(RESULTS / "electrode_regions.csv")
    paired_metadata = []
    for condition, ids in zip(conditions, indices):
        metadata = condition_metadata(condition).iloc[ids].reset_index(drop=True)
        paired_metadata.append(metadata)
        for band in BANDS:
            with np.load(RESULTS / "windows" / condition / f"{band}.npz") as data:
                projected = data["projected"][ids, :7]
            tables = estimate_condition(
                projected,
                metadata.Target,
                metadata.Day,
                BASE_WINDOWS,
                ENDPOINTS,
                NOISE,
                repeats=REPEATS,
                seed=SEED,
            )
            save_tables(
                tables, RESULTS / "balanced_global" / condition / band, condition, band
            )
    for column in ["Day", "Target"]:
        np.testing.assert_array_equal(
            paired_metadata[0][column], paired_metadata[1][column]
        )
    pairs = pd.DataFrame(
        dict(
            OpenTrial=paired_metadata[0].Trial,
            ClosedTrial=paired_metadata[1].Trial,
            Day=paired_metadata[0].Day,
            Target=paired_metadata[0].Target,
        )
    )
    pairs.to_csv(RESULTS / "balanced_trial_pairs.csv", index=False)
    # Pair rows to balance counts within each date and action. Each row contains
    # two separate recordings and each source trial is used once.
    joint_windows = [dict(w) for w in BASE_WINDOWS] + [
        dict(w, Window=w["Window"] + 7) for w in BASE_WINDOWS
    ]
    mode_views = [(f"ModeWindow_{i}", i, i + 7) for i in range(6)] + [
        ("ModeActualEndpoint", 6, 13)
    ]
    temporal = [
        ("Open_Primary35", 0, 5),
        ("Open_ActualEndpoint", 0, 6),
        ("Closed_Primary35", 7, 12),
        ("Closed_ActualEndpoint", 7, 13),
    ]
    views = temporal + mode_views
    for band in BANDS:
        pieces = []
        for condition, ids in zip(conditions, indices):
            with np.load(RESULTS / "windows" / condition / f"{band}.npz") as data:
                pieces.append(data["physical"][ids, :7])
        joint = np.concatenate(pieces, axis=1)
        estimates = estimate_regions(
            joint,
            paired_metadata[0].Target,
            paired_metadata[0].Day,
            electrodes,
            joint_windows,
            views,
            [0, 5, 6, 7, 12, 13],
            repeats=REPEATS,
            seed=SEED,
        )
        tables = make_result_tables(estimates, electrodes, joint_windows, views)
        save_tables(
            tables, RESULTS / "common_noise_regional" / band, "MatchedModes", band
        )
    print("Matched-count and common-noise controls finished", flush=True)


def write_methods():
    methods = dict(
        conditions=CONDITIONS,
        bands=BANDS,
        components=227,
        excluded_channels=[107, 112, 117],
        repeats=REPEATS,
        seed=SEED,
        geometry_splits=GEOMETRY_REPEATS,
        permutations=PERMUTATIONS,
        primary="Same first 35 frames / 1.4 seconds; mode contrasts paired on shared dates",
        actual_endpoint="Each trial's actual last 0.4 s; durations differ, so complementary",
        relative_windows="Eight equal fractions of each whole valid State 3; descriptive, not equal elapsed times",
        regional_identity="All 21 movement pairs averaged within the same six fixed windows; trials shuffled within sessions",
        real_closed="Only one recording day: descriptive and conditional trial information, no day-generalized mode inference",
        controls="Equal trials per movement/day across imagined modes; shared regional noise covariance and direct same-movement mode shifts",
        source_hashes={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                ROOT / "pca.py",
                ROOT / "shared.py",
                ROOT / "regional.py",
                ROOT / "regional_followups.py",
            ]
        },
    )
    (RESULTS / "methods.json").write_text(json.dumps(methods, indent=2) + "\n")


# --- 3. Compare the two modes ---


STATISTICS = RESULTS / "statistics"
PRIMARY_VIEWS = ["Primary35", "ActualEndpoint"]


def read_stage(stage, name):
    parts = []
    for path in sorted((RESULTS / stage).glob(f"*/*/{name}.csv")):
        table = pd.read_csv(path, dtype={"Day": str})
        table["Day"] = table.Day.fillna("")
        if "Metric" in table:
            table = table[table.Metric.eq("FullCovariance")]
        parts.append(table)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def endpoints(stage):
    table = read_stage(stage, "endpoints")
    if table.empty:
        return table
    table["TotalChange"] = table.SharedChange + table.SpecificChange
    table["SpecificShare"] = table.SpecificChange / table.TotalChange
    table["SharedShare"] = table.SharedChange / table.TotalChange
    table["NormalizedChange"] = table.Change / (
        table.Beginning.abs() + table.Endpoint.abs()
    )
    if "PairsDecreasing" in table:
        table["PairFractionDecreasing"] = table.PairsDecreasing / 21
    else:
        table["PairFractionDecreasing"] = (21 - table.PairsIncreasing) / 21
    return table


def describe(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return dict(
            Days=0,
            Increasing=0,
            Decreasing=0,
            MedianChange=np.nan,
            SignP=1.0,
            SignedRankP=1.0,
            Status="No finite days",
        )
    result = describe_change(values)
    result["Status"] = (
        "Day-level test" if len(values) >= 3 else "Descriptive: fewer than three days"
    )
    if len(values) < 3:
        result.update(SignP=1.0, SignedRankP=1.0)
    return result


def compare(first, second, metric, allow_independent=False):
    """Compare modes on matching dates by default and require positive totals for shares."""
    counts = (len(first), len(second))
    groups = []
    for frame in [first, second]:
        keep = np.isfinite(frame[metric])
        if metric.endswith("Share") and "TotalChange" in frame:
            keep &= frame.TotalChange.gt(1e-12)
        groups.append(frame[keep])
    a, b = groups
    matched = a[["Day", metric]].merge(
        b[["Day", metric]], on="Day", suffixes=("_A", "_B"), validate="one_to_one"
    )
    result = dict(
        DaysA=len(a),
        DaysB=len(b),
        MatchedDays=len(matched),
        DroppedDaysA=counts[0] - len(a),
        DroppedDaysB=counts[1] - len(b),
        MedianA=np.nan,
        MedianB=np.nan,
        MedianDifference=np.nan,
        P=1.0,
        Test="Insufficient matched recording days",
    )
    if len(matched) >= 3:
        difference = matched[metric + "_B"] - matched[metric + "_A"]
        result.update(
            MedianA=matched[metric + "_A"].median(),
            MedianB=matched[metric + "_B"].median(),
            MedianDifference=difference.median(),
            P=signed_rank_test(difference.to_numpy()),
            Test="Two-sided exact paired signed rank",
        )
    elif allow_independent and len(matched) == 0 and min(len(a), len(b)) >= 3:
        result.update(
            MedianA=a[metric].median(),
            MedianB=b[metric].median(),
            MedianDifference=b[metric].median() - a[metric].median(),
            P=rank_permutation(a[metric].to_numpy(), b[metric].to_numpy()),
            Test="Two-sided independent exact rank permutation",
        )
    return result


def write(name, rows, columns=("P",)):
    table = pd.DataFrame(rows) if isinstance(rows, list) else rows
    if table.empty:
        return
    adjust_families(table, columns).to_csv(STATISTICS / f"{name}.csv", index=False)


def core_statistics(stage):
    data = endpoints(stage)
    data = data[data.Scope.eq("Day") & data.View.isin(PRIMARY_VIEWS)]
    regional = "Region" in data
    regions = ["Region"] if regional else []
    within = []
    for identity, frame in data.groupby(["Condition", "Band", "View"] + regions):
        values = dict(zip(["Condition", "Band", "View"] + regions, identity))
        within.append(
            dict(
                values,
                Family=f"{stage}/{identity[0]}/bands-regions-both-views",
                **describe(frame.Change),
            )
        )
    write(stage + "_within", within, ["SignP", "SignedRankP"])
    comparisons = []
    metrics = (
        ["NormalizedChange", "SpecificChange", "SpecificShare"]
        if regional
        else ["NormalizedChange", "SpecificShare", "PairFractionDecreasing"]
    )
    for identity, frame in data.groupby(["Band", "View"] + regions):
        values = dict(zip(["Band", "View"] + regions, identity))
        for paradigm in ["Imagined", "Real"]:
            if paradigm == "Real":
                continue  # One closed-loop real day cannot support this contrast.
            first = frame[frame.Condition.eq(paradigm + "_OpenLoop")]
            second = frame[frame.Condition.eq(paradigm + "_ClosedLoop")]
            for metric in metrics:
                comparisons.append(
                    dict(
                        values,
                        Paradigm=paradigm,
                        GroupA=paradigm + "_OpenLoop",
                        GroupB=paradigm + "_ClosedLoop",
                        Metric=metric,
                        Family=f"{stage}/{paradigm}/loop-all-bands-regions-metrics-views",
                        **compare(first, second, metric),
                    )
                )
    write(stage + "_mode_comparisons", comparisons)
    bands = []
    for identity, frame in data.groupby(["Condition", "View"] + regions):
        if frame.Day.nunique() < 3:
            continue
        values = dict(zip(["Condition", "View"] + regions, identity))
        for first, second in combinations(BANDS, 2):
            for metric in ["NormalizedChange", "SpecificShare"]:
                bands.append(
                    dict(
                        values,
                        BandA=first,
                        BandB=second,
                        Metric=metric,
                        Family=f"{stage}/{identity[0]}/exploratory-all-band-regional-metric-view-contrasts",
                        **compare(
                            frame[frame.Band.eq(first)],
                            frame[frame.Band.eq(second)],
                            metric,
                        ),
                    )
                )
    write(stage + "_band_comparisons", bands)
    if regional:
        adapted = data.assign(Task="Robot", Paradigm=data.Condition)
        direct = region_difference_tests(adapted)
        # Real closed-loop has one recording day, so report the estimates as descriptive.
        direct.loc[direct.DaysA.lt(3) | direct.DaysB.lt(3), ["P", "PHolm"]] = 1.0
        direct.to_csv(STATISTICS / "regional_direct_region_tests.csv", index=False)
    data.to_csv(STATISTICS / f"{stage}_day_endpoints.csv", index=False)
    return data


def pair_action_statistics(stage):
    data = read_stage(stage, "pairs")
    data = data[data.Scope.eq("Day")]
    regions = ["Region"] if "Region" in data else []
    keys = ["Condition", "Band", "Day", "Action1", "Action2"] + regions
    first = data[data.Window.eq(0)][keys + ["Distance"]]
    joined = []
    for view, window in [("Primary35", 5), ("ActualEndpoint", 6)]:
        second = data[data.Window.eq(window)][keys + ["Distance"]]
        frame = first.merge(
            second, on=keys, suffixes=("_Beginning", "_Endpoint"), validate="one_to_one"
        )
        frame["Change"] = frame.Distance_Endpoint - frame.Distance_Beginning
        frame["View"] = view
        joined.append(frame)
    changes = pd.concat(joined, ignore_index=True)
    pairs = []
    actions = []
    for identity, frame in changes.groupby(["Condition", "Band", "View"] + regions):
        values = dict(zip(["Condition", "Band", "View"] + regions, identity))
        family = (
            f"{stage}/{identity[0]}/all-regions-bands-pairs-both-views"
            if regions
            else f"{stage}/{identity[0]}/{identity[1]}/pairs-both-views"
        )
        for (a, b), group in frame.groupby(["Action1", "Action2"]):
            pairs.append(
                dict(
                    values,
                    Action1=a,
                    Action2=b,
                    Family=family,
                    **describe(group.Change),
                )
            )
        for target in range(1, 8):
            group = (
                frame[frame.Action1.eq(target) | frame.Action2.eq(target)]
                .groupby("Day")
                .Change.mean()
            )
            actions.append(
                dict(
                    values,
                    Action=target,
                    Family=family.replace("pairs", "actions"),
                    **describe(group),
                )
            )
    write(stage + "_pair_changes", pairs, ["SignP", "SignedRankP"])
    write(stage + "_action_changes", actions, ["SignP", "SignedRankP"])


def trajectory_statistics(stage):
    time = read_stage(stage, "time")
    time = time[time.Scope.eq("Day") & time.Window.lt(6)]
    regions = ["Region"] if "Region" in time else []
    rows = []
    keys = ["Condition", "Band"] + regions
    for identity, frame in time.groupby(keys):
        common = dict(zip(keys, identity))
        for day, current in frame.groupby("Day"):
            current = current.sort_values("Window")
            t = current.Seconds.to_numpy()
            y = current.Distance.to_numpy()
            slope = ((t - t.mean()) @ y) / np.sum((t - t.mean()) ** 2)
            rows.append(
                dict(
                    common,
                    Day=day,
                    LinearSlope=slope,
                    MeanChangeFromStart=np.mean(y[1:] - y[0]),
                )
            )
    days = pd.DataFrame(rows)
    days.to_csv(STATISTICS / f"{stage}_trajectory_days.csv", index=False)
    tests = []
    for identity, frame in days.groupby(keys):
        for metric in ["LinearSlope", "MeanChangeFromStart"]:
            tests.append(
                dict(
                    zip(keys, identity),
                    Metric=metric,
                    Family=f"{stage}/{identity[0]}/trajectory-all-regions-bands-metrics",
                    **describe(frame[metric]),
                )
            )
    write(stage + "_trajectory_tests", tests, ["SignP", "SignedRankP"])
    contrasts = []
    for identity, frame in days.groupby(["Band"] + regions):
        for metric in ["LinearSlope", "MeanChangeFromStart"]:
            contrasts.append(
                dict(
                    zip(["Band"] + regions, identity),
                    Metric=metric,
                    Family=f"{stage}/imagined-mode-trajectory-contrasts",
                    **compare(
                        frame[frame.Condition.eq("Imagined_OpenLoop")],
                        frame[frame.Condition.eq("Imagined_ClosedLoop")],
                        metric,
                    ),
                )
            )
    write(stage + "_trajectory_mode_comparisons", contrasts)


def reference_comparisons(data, stage):
    regional = "Region" in data
    if regional:
        reference = pd.read_csv(
            REGIONAL_RESULTS / "object_grasp/endpoints.csv",
            dtype={"Day": str},
        )
        reference = reference[reference.Metric.eq("FullCovariance")]
    else:
        reference = pd.read_csv(
            pca.RESULTS / "object_grasp/crossnobis/endpoints.csv",
            dtype={"Day": str},
        )
    reference = reference[reference.Scope.eq("Day")]
    reference["TotalChange"] = reference.SharedChange + reference.SpecificChange
    reference["SpecificShare"] = reference.SpecificChange / reference.TotalChange
    reference["NormalizedChange"] = reference.Change / (
        reference.Beginning.abs() + reference.Endpoint.abs()
    )
    reference["PairFractionDecreasing"] = (
        (15 - reference.PairsIncreasing) / 15
        if regional
        else reference.PairsDecreasing / 15
    )
    regions = ["Region"] if regional else []
    metrics = (
        ["NormalizedChange", "SpecificChange", "SpecificShare"]
        if regional
        else ["NormalizedChange", "SpecificShare", "PairFractionDecreasing"]
    )
    rows = []
    for condition, (paradigm, _) in CONDITIONS.items():
        if condition == "Real_ClosedLoop":
            continue
        current = data[data.Condition.eq(condition) & data.View.eq("ActualEndpoint")]
        for identity, frame in current.groupby(["Band"] + regions):
            selected = reference[
                reference.Paradigm.eq(paradigm) & reference.Band.eq(identity[0])
            ]
            if regional:
                selected = selected[selected.Region.eq(identity[1])]
            for metric in metrics:
                rows.append(
                    dict(
                        zip(["Band"] + regions, identity),
                        Condition=condition,
                        Reference="Grasp/" + paradigm,
                        Metric=metric,
                        Family=f"{stage}/{paradigm}/grasp-all-loop-bands-regions-metrics",
                        **compare(selected, frame, metric, True),
                    )
                )
    write(stage + "_grasp_comparisons", rows)
    rows = []
    for identity, frame in data.groupby(["Band", "View"] + regions):
        for metric in metrics:
            rows.append(
                dict(
                    zip(["Band", "View"] + regions, identity),
                    Mode="OpenLoop",
                    Metric=metric,
                    Family=f"{stage}/open-loop-real-imagined-all-metrics-bands-regions-views",
                    **compare(
                        frame[frame.Condition.eq("Imagined_OpenLoop")],
                        frame[frame.Condition.eq("Real_OpenLoop")],
                        metric,
                    ),
                )
            )
    write(stage + "_real_imagined_comparisons", rows)


def extension_statistics():
    for name in [
        "geometry_tests",
        "geometry_window_tests",
        "geometry_days",
        "movement_identity_tests",
        "movement_identity_window_tests",
        "movement_pair_identity_tests",
        "movement_identity_days",
        "movement_trial_roles",
    ]:
        chunks = []
        for path in sorted(
            (RESULTS / "regional_extensions/Robot").glob(f"*/*/{name}.csv")
        ):
            table = pd.read_csv(path, dtype={"Day": str})
            table["Condition"] = path.parts[-3]
            table["Band"] = path.parts[-2]
            chunks.append(table)
        if not chunks:
            continue
        table = pd.concat(chunks, ignore_index=True)
        if "P" in table:
            table = adjust_families(table)
        table.to_csv(STATISTICS / f"regional_{name}.csv", index=False)
    days = pd.read_csv(STATISTICS / "regional_geometry_days.csv", dtype={"Day": str})
    days = days[days.Window.isin([-1, 6])]
    rows = []
    for identity, frame in days.groupby(["RegionA", "RegionB", "Band", "Window"]):
        rows.append(
            dict(
                zip(["RegionA", "RegionB", "Band", "Window"], identity),
                Family="regional/geometry-mode-all-region-pairs-bands-views",
                **compare(
                    frame[frame.Condition.eq("Imagined_OpenLoop")],
                    frame[frame.Condition.eq("Imagined_ClosedLoop")],
                    "Rho",
                ),
            )
        )
    write("regional_geometry_mode_comparisons", rows)


def controls_statistics():
    rows = []
    for path in sorted((RESULTS / "common_noise_regional").glob("*/endpoints.csv")):
        table = pd.read_csv(path, dtype={"Day": str})
        rows.append(table[table.Metric.eq("FullCovariance") & table.Scope.eq("Day")])
    full = pd.concat(rows, ignore_index=True)
    full["TotalChange"] = full.SharedChange + full.SpecificChange
    full["SpecificShare"] = full.SpecificChange / full.TotalChange
    temporal = full[full.View.str.startswith(("Open_", "Closed_"))].copy()
    temporal["Condition"] = np.where(
        temporal.View.str.startswith("Open_"),
        "Imagined_OpenLoop",
        "Imagined_ClosedLoop",
    )
    temporal["View"] = temporal.View.str.replace(r"^(Open_|Closed_)", "", regex=True)
    contrasts = []
    for identity, frame in temporal.groupby(["Region", "Band", "View"]):
        for metric in ["NormalizedChange", "SpecificChange", "SpecificShare"]:
            contrasts.append(
                dict(
                    zip(["Region", "Band", "View"], identity),
                    Metric=metric,
                    Family="control/common-noise-mode-all-regions-bands-metrics-views",
                    **compare(
                        frame[frame.Condition.eq("Imagined_OpenLoop")],
                        frame[frame.Condition.eq("Imagined_ClosedLoop")],
                        metric,
                    ),
                )
            )
    write("common_noise_regional_mode_comparisons", contrasts)
    mode = full[full.View.str.startswith("Mode")].copy()
    means = (
        mode[mode.View.ne("ModeActualEndpoint")]
        .groupby(["Region", "Band", "Day"])[
            ["SharedChange", "SpecificChange", "Change"]
        ]
        .mean()
        .reset_index()
    )
    means["View"] = "MeanFixedPrefix"
    actual = mode[mode.View.eq("ModeActualEndpoint")].copy()
    actual["View"] = "ActualEndpoint"
    summary = pd.concat([means, actual], ignore_index=True)
    summary.to_csv(STATISTICS / "direct_mode_shift_days.csv", index=False)
    tests = []
    for identity, frame in summary.groupby(["Region", "Band", "View"]):
        for metric in ["SharedChange", "SpecificChange", "Change"]:
            result = describe(frame[metric])
            alternative = "two-sided" if metric == "Change" else "greater"
            finite = frame[metric].to_numpy()
            finite = finite[np.abs(finite) > 1e-14]
            p = (
                float(
                    binomtest(
                        int((finite > 0).sum()),
                        len(finite),
                        0.5,
                        alternative=alternative,
                    ).pvalue
                )
                if len(finite)
                else 1.0
            )
            tests.append(
                dict(
                    zip(["Region", "Band", "View"], identity),
                    Metric=metric,
                    Alternative=alternative,
                    P=p,
                    Family="direct-mode/all-regions-bands-components-views",
                    **result,
                )
            )
    write("direct_mode_shift_tests", tests)
    component_rows = []
    for identity, frame in summary.groupby(["Region", "Band", "View"]):
        difference = frame.SharedChange - frame.SpecificChange
        result = describe(difference)
        component_rows.append(
            dict(
                zip(["Region", "Band", "View"], identity),
                MedianShared=frame.SharedChange.median(),
                MedianSpecific=frame.SpecificChange.median(),
                Family="direct-mode/shared-versus-specific-all-regions-bands-views",
                **result,
            )
        )
    write("direct_mode_component_comparisons", component_rows, ["SignP", "SignedRankP"])


def run_statistics():
    STATISTICS.mkdir(exist_ok=True)
    for stage in ["global", "regional", "balanced_global"]:
        data = core_statistics(stage)
        if stage != "balanced_global":
            pair_action_statistics(stage)
            trajectory_statistics(stage)
            reference_comparisons(data, stage)
    extension_statistics()
    controls_statistics()
    (STATISTICS / "methods.json").write_text(
        json.dumps(
            dict(
                day_unit=True,
                primary_mode_contrast="Closed minus open imagined, paired shared dates; Primary35 and ActualEndpoint corrected together",
                one_day_real_closed="Not a day-level mode comparison",
                share_guard="Require finite ratio and positive shared+specific for share inference; record dropped days",
                mode_families="Global 3 bands x 3 metrics x 2 views=18; regional adds 7 regions=126",
                identity_families="21 overall, 126 fixed-window, 441 individual pair hypotheses per condition",
                geometry_families="63 overall; 441 window-localization; 126 direct mode comparisons",
                controls="Matched counts on 15 dates; regional covariance jointly estimated from independent C trials of BOTH modes",
                mode_shift="At same fixed windows, measure closed minus open pattern vectors; shared/specific positive alternatives, separation difference two-sided; Holm across 126",
                mode_component_comparison="Direct shared-minus-specific day contrasts: two-sided sign test, rank sensitivity; Holm across 42 region/band/view contrasts",
            ),
            indent=2,
        )
        + "\n"
    )
    print("All loop comparisons and controls saved", flush=True)


# --- 4. Run the analysis ---


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "audit",
            "global",
            "regional",
            "controls",
            "statistics",
            "report",
        ],
        default="all",
    )
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage in ["all", "audit"]:
        audit_cohorts()
    if args.stage in ["all", "global"]:
        estimate_global()
    if args.stage in ["all", "regional"]:
        estimate_regional()
    if args.stage in ["all", "controls"]:
        estimate_controls()
    if args.stage in ["all", "statistics"]:
        run_statistics()
    if args.stage in ["all", "report"]:
        from reporting.robot_loop import build_report

        build_report()
    write_methods()

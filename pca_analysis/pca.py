"""Fit PCA and compare movement patterns in the Grasp and Robot tasks."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from shared import (
    CHANNEL_MAP,
    GRASP_FEATURES,
    REPO_ROOT,
    RESULTS_ROOT,
    ROBOT_CACHE,
    ROBOT_METADATA,
    array_view,
    describe_change,
    estimate_condition,
    exploratory_day_tests,
    holm,
    rank_permutation,
    signed_rank_test,
)


# --- 1. Trial groups, electrodes, and windows ---


RESULTS = RESULTS_ROOT / "pca227"

BAD_CHANNELS = np.array([107, 112, 117])  # Zero-based, before any PCA fit.
CHANNELS = np.setdiff1d(np.arange(256), BAD_CHANNELS)
COMPONENTS = 227
REPEATS = 50
SEED = 20261115
FEATURE_HZ = 25
BANDS = {"Delta": "delta", "Beta": "beta", "HG": "gamma2"}
PARADIGMS = {
    "Grasp": ["RealMovement", "Imagined", "Observed"],
    "Robot": ["RealMovement", "Imagined"],
}
FOLDERS = {"Grasp": "object_grasp", "Robot": "robot_state3"}
GRASP_FILES = {
    "RealMovement": "all_bandsRealmovement25hzwithSessions.npz",
    "Imagined": "all_bandsImagined25hzwithSessions.npz",
    "Observed": "all_bandsObserved25hzwithSessions.npz",
}
EXPECTED = {
    ("Grasp", "RealMovement"): (936, 6),
    ("Grasp", "Imagined"): (503, 4),
    ("Grasp", "Observed"): (456, 3),
    ("Robot", "RealMovement"): (378, 8),
    ("Robot", "Imagined"): (5626, 39),
}
GRASP_NAMES = {0: "Bottle", 1: "Pen", 2: "Ball", 3: "Coin", 4: "Card", 5: "Book"}


def windows_and_views(task):
    width = 15 if task == "Grasp" else 10
    starts = list(range(0, 105, 15)) if task == "Grasp" else list(range(0, 26, 5))
    windows = [
        dict(
            Window=i,
            StartFrame=s,
            StopFrameExclusive=s + width,
            Seconds=(s + (width - 1) / 2) / FEATURE_HZ,
            Label=f"{s / FEATURE_HZ:.1f}-{(s + width) / FEATURE_HZ:.1f} s",
        )
        for i, s in enumerate(starts)
    ]
    if task == "Grasp":
        endpoints, noise = [("State3Endpoint", 0, 6)], [0, 6]
    else:
        windows.append(
            dict(
                Window=6,
                StartFrame=-1,
                StopFrameExclusive=-1,
                Seconds=-1,
                Label="Actual final 0.4 s",
            )
        )
        endpoints, noise = [("Primary35", 0, 5), ("ActualEndpoint", 0, 6)], [0, 5, 6]
    adjacent = [(f"Adjacent_{i}_{i+1}", i, i + 1) for i in range(len(starts) - 1)]
    from_start = [(f"FromStart_0_{i}", 0, i) for i in range(1, len(starts))]
    return windows, endpoints, noise, adjacent + from_start + endpoints


def output_folder(task, cohort="original"):
    if task == "Robot" or cohort == "original":
        return RESULTS / FOLDERS[task]
    return RESULTS / (
        "combined_imagery" if cohort == "combined" else "sensitivity/excluded_march3"
    )


# --- 2. Read feature windows and fit PCA ---


def read_metadata(task, paradigm):
    if task == "Grasp":
        path = GRASP_FEATURES / GRASP_FILES[paradigm]
        with np.load(path, allow_pickle=True) as saved:
            labels, days = saved["y"].astype(int), saved["days"].astype(str)
            table = pd.DataFrame(
                dict(
                    Trial=np.arange(len(labels)),
                    SourceTrial=np.arange(len(labels)),
                    Target=labels,
                    Day=days,
                    Session=saved["session_times"].astype(str),
                    State3Bins=105,
                    SourceParadigm=paradigm,
                )
            )
    else:
        path = ROBOT_METADATA
        saved = pd.read_csv(path, dtype={"day": str, "session": str})
        table = saved[saved.paradigm.eq(paradigm) & saved.passes_35].copy()
        table = table.rename(
            columns={
                "trial": "Trial",
                "local_trial": "SourceTrial",
                "target": "Target",
                "day": "Day",
                "session": "Session",
                "state3_bins": "State3Bins",
            }
        )
        table["SourceParadigm"] = paradigm
    if (len(table), table.Day.nunique()) != EXPECTED[(task, paradigm)]:
        raise ValueError(
            "Original analysis cohort differs from the saved production cohort."
        )
    return table.reset_index(drop=True)


def cohort_metadata(task, paradigm, cohort):
    if cohort == "combined":
        parts = [read_metadata("Grasp", p) for p in ["Imagined", "Observed"]]
        table = pd.concat(parts, ignore_index=True)
        table["Trial"] = np.arange(len(table))
        assert len(table) == 959 and table.Day.nunique() == 7
    else:
        table = read_metadata(task, paradigm)
        if cohort == "excluded" and paradigm == "Imagined":
            table = table[~table.Day.eq("20260303")].reset_index(drop=True)
            assert table.Day.nunique() == 3
    return table


def feature_blocks(task, band, metadata):
    """Read trials in batches and keep the mask for padded Robot bins."""
    for source_paradigm, part in metadata.groupby("SourceParadigm", sort=False):
        if task == "Grasp":
            path = GRASP_FEATURES / GRASP_FILES[source_paradigm]
            with np.load(path, allow_pickle=True) as saved:
                names = [str(x).lower() for x in saved["group_names"]]
            array = array_view(path, "X_state3")
            band_index = names.index(BANDS[band])
        else:
            array = np.load(ROBOT_CACHE / f"{band}_features.npy", mmap_mode="r")
        for start in range(0, len(part), 64):
            current = part.iloc[start : start + 64]
            if task == "Grasp":
                block = np.asarray(
                    array[current.SourceTrial.to_numpy(int), band_index]
                ).transpose(0, 2, 1)
            else:
                block = np.asarray(array[current.Trial.to_numpy(int)])
            # Drop unmapped and bad electrodes before fitting PCA or averaging windows.
            block = np.asarray(block[:, :, CHANNELS], dtype=np.float64)
            valid = (
                np.arange(block.shape[1])[None, :]
                < current.State3Bins.to_numpy()[:, None]
            )
            if not np.isfinite(block[valid]).all():
                raise ValueError(
                    "Invalid recorded frame or unexpected electrode ordering."
                )
            if task == "Robot" and not np.isnan(block[~valid]).all():
                raise ValueError("Unexpected values beyond actual State 3.")
            yield current.index.to_numpy(), block, valid


class Moments:
    """Build the covariance in batches without holding all trials in memory."""

    def __init__(self, features):
        self.count = 0
        self.mean = np.zeros(features, dtype=np.float64)
        self.scatter = np.zeros((features, features), dtype=np.float64)

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("PCA input must contain finite, recorded frames.")
        mean = values.mean(axis=0)
        centered = values - mean
        other = Moments(values.shape[1])
        other.count = len(values)
        other.mean = mean
        other.scatter = centered.T @ centered
        self.merge(other)

    def merge(self, other):
        if other.count == 0:
            return
        total = self.count + other.count
        difference = other.mean - self.mean
        self.scatter += other.scatter + np.outer(difference, difference) * (
            self.count * other.count / total
        )
        self.mean += difference * (other.count / total)
        self.count = total

    def covariance(self):
        if self.count < 2:
            raise ValueError("At least two frames are needed.")
        return self.scatter / (self.count - 1)


def fit_model(task, band, parts, model_name, *, results_dir=RESULTS):
    mapped_channels = np.sort(np.load(CHANNEL_MAP, allow_pickle=False).ravel())
    np.testing.assert_array_equal(CHANNELS, mapped_channels)
    moments = {}
    for paradigm, metadata in parts.items():
        moment = Moments(len(CHANNELS))
        for _, block, valid in feature_blocks(task, band, metadata):
            moment.update(block[valid])
        moments[paradigm] = moment
    pooled = Moments(len(CHANNELS))
    for moment in moments.values():
        pooled.merge(moment)
    values, vectors = np.linalg.eigh(pooled.covariance())
    order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    # Fix the sign of each axis so saved projections are reproducible.
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(len(values))])
    vectors *= np.where(signs == 0, 1, signs)
    components = vectors[:, :COMPONENTS].T
    model = dict(
        mean=pooled.mean,
        components=components,
        channels=CHANNELS,
        eigenvalues=values,
        explained_variance_ratio=values / values.sum(),
    )
    folder = results_dir / "models" / task
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{model_name}_{band}.npz", **model)
    rows = []
    for paradigm, moment in moments.items():
        covariance = moment.covariance()
        retained = np.trace(components @ covariance @ components.T) / np.trace(
            covariance
        )
        own_values = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
        minimum = int(
            np.searchsorted(np.cumsum(own_values / own_values.sum()), 0.99) + 1
        )
        if retained < 0.99:
            raise ValueError(
                f"227 PCs fail 99% for {task}/{paradigm}/{band}: {retained:.8f}"
            )
        rows.append(
            dict(
                Task=task,
                Paradigm=paradigm,
                Model=model_name,
                Band=band,
                InputDimensions=len(CHANNELS),
                KeptDimensions=COMPONENTS,
                RemovedGoodDimensions=len(CHANNELS) - COMPONENTS,
                MinimumOwnPCA99=minimum,
                RetainedVariance=retained,
                Frames=moment.count,
                ModelFile=str(folder / f"{model_name}_{band}.npz"),
            )
        )
    print(
        f"PCA {task}/{model_name}/{band}: retained minimum {min(r['RetainedVariance'] for r in rows):.5%}",
        flush=True,
    )
    return model, rows


def project_windows(task, band, metadata, model, full_state=False):
    windows, _, _, _ = windows_and_views(task)
    vectors = np.empty((len(metadata), len(windows), COMPONENTS), dtype=float)
    full = None
    if full_state:
        starts = list(range(0, int(metadata.State3Bins.max()) - 10 + 1, 5))
        full = np.full((len(metadata), len(starts), COMPONENTS), np.nan)
    for indices, block, valid in feature_blocks(task, band, metadata):
        lengths = metadata.loc[indices, "State3Bins"].to_numpy(int)
        for window in windows:
            start, stop = window["StartFrame"], window["StopFrameExclusive"]
            if start == -1:
                means = np.stack(
                    [
                        trial[length - 10 : length].mean(axis=0)
                        for trial, length in zip(block, lengths)
                    ]
                )
            else:
                if not (lengths >= stop).all():
                    raise ValueError("A window extends beyond recorded State 3.")
                means = block[:, start:stop].mean(axis=1)
            vectors[indices, window["Window"]] = (means - model["mean"]) @ model[
                "components"
            ].T
        if full_state:
            for step, start in enumerate(starts):
                present = lengths >= start + 10
                if present.any():
                    means = block[present, start : start + 10].mean(axis=1)
                    full[indices[present], step] = (means - model["mean"]) @ model[
                        "components"
                    ].T
    if not np.isfinite(vectors).all():
        raise ValueError("Incomplete projected trial windows.")
    return vectors, full


def save_projected_windows(task, paradigm, band, cohort, metadata, vectors):
    folder = output_folder(task, cohort) / "trial_windows" / paradigm
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / f"{band}.npz",
        vectors=vectors,
        labels=metadata.Target.to_numpy(),
        days=metadata.Day.to_numpy(dtype=str),
    )
    metadata.to_csv(folder / "trial_metadata.csv", index=False)


# --- 3. Measure separation and drift ---


def transition_bounds(views, windows):
    rows = []
    for name, first, last in views:
        kind = (
            "Adjacent"
            if name.startswith("Adjacent")
            else "FromStart" if name.startswith("FromStart") else "EndpointReference"
        )
        rows.append(
            dict(
                View=name,
                Kind=kind,
                FromWindow=first,
                ToWindow=last,
                FromStartFrame=windows[first]["StartFrame"],
                FromStopFrameExclusive=windows[first]["StopFrameExclusive"],
                ToStartFrame=windows[last]["StartFrame"],
                ToStopFrameExclusive=windows[last]["StopFrameExclusive"],
            )
        )
    return pd.DataFrame(rows)


def make_extras(metadata, vectors, full):
    selectors = {
        "BCI_Fixed_All": metadata.raw_condition.eq("BCI_Fixed"),
        "ImaginedFolder_All": metadata.raw_condition.eq("Imagined"),
        "EarlySuccess": metadata.success & metadata.decoder_bins.le(7),
        "LaterSuccess": metadata.success & metadata.decoder_bins.gt(7),
        "NoRecordedSuccess": ~metadata.success,
    }
    extras = {
        name: np.where(mask.to_numpy()[:, None, None], vectors, np.nan)
        for name, mask in selectors.items()
    }
    extras["OnsetFull"] = full
    return extras


def save_condition(task, paradigm, band, cohort, result):
    folder = output_folder(task, cohort) / "conditions" / paradigm / band
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        if not table.empty:
            table.to_csv(folder / f"{name}.csv", index=False)


def consolidate(task, cohort, conditions):
    windows, endpoint_views, noise, all_views = windows_and_views(task)
    endpoint_names = [v[0] for v in endpoint_views]
    output = output_folder(task, cohort) / "crossnobis"
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ["pairs", "time", "endpoints", "actions", "extras"]:
        chunks = []
        for paradigm, band in conditions:
            path = (
                output_folder(task, cohort)
                / "conditions"
                / paradigm
                / band
                / f"{name}.csv"
            )
            if path.exists():
                table = pd.read_csv(path, dtype={"Day": str})
                table.insert(0, "Band", band)
                table.insert(0, "Paradigm", paradigm)
                chunks.append(table)
        tables[name] = (
            pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        )
    bounds = transition_bounds(all_views, windows)
    if cohort == "original":
        window_folder = RESULTS / "windows" / FOLDERS[task]
        window_folder.mkdir(parents=True, exist_ok=True)
        for name in ["pairs", "time", "endpoints", "actions"]:
            data = tables[name]
            if "View" in data:
                data = data.merge(bounds, on="View", validate="many_to_one")
            data.to_csv(window_folder / f"{name}.csv", index=False)
    endpoint_results = {}
    for name, table in tables.items():
        if "View" in table:
            table = table[table.View.isin(endpoint_names)]
        endpoint_results[name] = table
        if not table.empty:
            table.to_csv(output / f"{name}.csv", index=False)
    tests, actions = exploratory_day_tests(endpoint_results, endpoint_views, windows)
    tests.to_csv(output / "day_sign_tests.csv", index=False)
    actions.to_csv(output / "action_separation_sign_tests.csv", index=False)
    manifest = dict(
        task=task,
        cohort=cohort,
        representation="Centered PCA",
        input_channels=CHANNELS.tolist(),
        excluded_channels_zero_based=BAD_CHANNELS.tolist(),
        input_features=253,
        components=227,
        metric="Signed crossnobis / 227",
        repeats=REPEATS,
        seed=SEED,
        windows=windows,
        views=endpoint_views,
        noise_windows=noise,
        folds="Three disjoint trial folds within day/action; rotate C noise fold; preserve complete trial windows",
        covariance="Fold-C Ledoit-Wolf on trial residuals; fixed across temporal comparisons",
        pca_fit="Full valid State 3, global centering, no channel standardization. Separate PCA per task/paradigm/band; combined imagery fits both grasp collections together.",
        scope="Descriptive, conditional on PCA fitted to these recordings; not held-out decoding",
        sources={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                REPO_ROOT / "shared.py",
            ]
        },
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def estimate_all():
    variance_rows = []
    jobs = [
        ("Grasp", "original"),
        ("Robot", "original"),
        ("Grasp", "excluded"),
        ("Grasp", "combined"),
    ]
    for task, cohort in jobs:
        paradigms = PARADIGMS[task] if cohort == "original" else ["Imagined"]
        metadata = {p: cohort_metadata(task, p, cohort) for p in paradigms}
        completed = []
        for band in BANDS:
            for paradigm, current in metadata.items():
                model, rows = fit_model(
                    task, band, {paradigm: current}, f"{cohort}_{paradigm}"
                )
                variance_rows.extend(rows)
                completed.append((paradigm, band))
                started = time.monotonic()
                vectors, full = project_windows(
                    task, band, current, model, full_state=task == "Robot"
                )
                save_projected_windows(task, paradigm, band, cohort, current, vectors)
                windows, endpoints, noise, views = windows_and_views(task)
                extras = (
                    make_extras(current, vectors, full) if task == "Robot" else None
                )
                result = estimate_condition(
                    vectors,
                    current.Target,
                    current.Day,
                    windows,
                    views,
                    noise,
                    repeats=REPEATS,
                    seed=SEED,
                    extras=extras,
                )
                save_condition(task, paradigm, band, cohort, result)
                print(
                    f"Completed {task}/{cohort}/{paradigm}/{band}: {len(current)} trials, {time.monotonic()-started:.1f} s",
                    flush=True,
                )
                del result, vectors, full, extras
        consolidate(task, cohort, completed)
    pd.DataFrame(variance_rows).to_csv(
        RESULTS / "pca_retained_variance.csv", index=False
    )


# --- 4. Compare recording days ---


METRICS = ["NormalizedChange", "SpecificShare", "PairFractionDecreasing"]
DEFAULT_PARADIGMS = ["Imagined", "Observed", "RealMovement"]
DEFAULT_BANDS = ["Delta", "Beta", "HG"]
DEFAULT_THRESHOLDS = [0.5, 0.6, 0.8, 0.85, 0.9]
PAIR_COUNTS = {"Grasp": 15, "Robot": 21}
BEGINNING_WINDOW = 0
ENDPOINT_WINDOW = 6  # Both saved workflows use window 6 for the actual endpoint.


def load_endpoints(paths, paradigms, bands):
    """Read endpoint estimates and calculate the quantities used in our tests."""
    tables = []
    for task, folder in paths.items():
        data = pd.read_csv(folder / "endpoints.csv", dtype={"Day": str})
        view = "State3Endpoint" if task == "Grasp" else "ActualEndpoint"
        data = data.loc[
            data.View.eq(view) & data.Paradigm.isin(paradigms) & data.Band.isin(bands)
        ].copy()
        total_change = data.SharedChange + data.SpecificChange
        if not (total_change > 0).all():
            raise ValueError(
                f"Nonpositive total change in {task}: cannot interpret shares."
            )
        data["Task"] = task
        data["Day"] = data.Day.str.replace(r"\.0$", "", regex=True)
        # Keep signed estimates, including ratios outside 0–1.
        data["SpecificShare"] = data.SpecificChange / total_change
        data["SharedShare"] = data.SharedChange / total_change

        # Divide by the sum of the absolute endpoint distances to handle near-zero starts.
        distance_scale = data.Beginning.abs() + data.Endpoint.abs()
        data["NormalizedChange"] = data.Change / distance_scale
        data["PairFractionDecreasing"] = data.PairsDecreasing / PAIR_COUNTS[task]
        tables.append(data)
    return pd.concat(tables, ignore_index=True)


def within_task(day):
    """Test beginning-to-end separation change across days within each condition."""
    rows = []
    for (task, paradigm, band), group in day.groupby(["Task", "Paradigm", "Band"]):
        rows.append(
            dict(
                Task=task,
                Paradigm=paradigm,
                Band=band,
                Family=f"{task}/{paradigm}/bands",
                **describe_change(group.Change),
            )
        )
    return pd.DataFrame(rows)


def shared_thresholds(day, thresholds):
    """Compare daily shared beta fractions with each cutoff using two-sided tests."""
    rows = []
    for (task, paradigm), group in day.loc[day.Band.eq("Beta")].groupby(
        ["Task", "Paradigm"]
    ):
        values = group.SharedShare.to_numpy()
        for threshold in thresholds:
            rows.append(
                dict(
                    Task=task,
                    Paradigm=paradigm,
                    Band="Beta",
                    Threshold=threshold,
                    MedianSharedShare=float(np.median(values)),
                    EstimatesAbove100=int((values > 1).sum()),
                    Family="beta/shared-threshold-followups",
                    **describe_change(values - threshold),
                )
            )
    return pd.DataFrame(rows)


def pair_changes(paths, paradigms, bands):
    """Match each action pair's beginning and ending distance within each day."""
    tables = []
    for task, folder in paths.items():
        data = pd.read_csv(folder / "pairs.csv", dtype={"Day": str})
        data = data.loc[
            data.Scope.eq("Day") & data.Paradigm.isin(paradigms) & data.Band.isin(bands)
        ]
        keys = ["Paradigm", "Band", "Day", "Action1", "Action2"]
        beginning = data.loc[data.Window.eq(BEGINNING_WINDOW), keys + ["Distance"]]
        endpoint = data.loc[data.Window.eq(ENDPOINT_WINDOW), keys + ["Distance"]]
        joined = beginning.merge(
            endpoint,
            on=keys,
            suffixes=("_Beginning", "_Endpoint"),
            validate="one_to_one",
        )
        joined["Change"] = joined.Distance_Endpoint - joined.Distance_Beginning
        joined["Task"] = task
        tables.append(joined)
    return pd.concat(tables, ignore_index=True)


def action_and_pair_tests(changes):
    """Test individual pairs and each action's average separation from others."""
    action_rows, pair_rows = [], []
    for (task, paradigm, band), group in changes.groupby(["Task", "Paradigm", "Band"]):
        common = dict(Task=task, Paradigm=paradigm, Band=band)
        for (action_1, action_2), pair in group.groupby(["Action1", "Action2"]):
            pair_rows.append(
                dict(
                    **common,
                    Action1=action_1,
                    Action2=action_2,
                    Family=f"{task}/{paradigm}/{band}/pairs",
                    **describe_change(pair.Change),
                )
            )
        for action in np.unique(group[["Action1", "Action2"]].to_numpy()):
            selected = group.loc[group.Action1.eq(action) | group.Action2.eq(action)]
            # Average all pairs involving this action to get one number per day.
            values = selected.groupby("Day").Change.mean()
            action_rows.append(
                dict(
                    **common,
                    Action=action,
                    Family=f"{task}/{paradigm}/{band}/actions",
                    **describe_change(values),
                )
            )
    return pd.DataFrame(action_rows), pd.DataFrame(pair_rows)


def compare_groups(group_a, group_b, metric):
    """Use paired dates when available; otherwise compare independent days.

    A positive paired difference means group B has the larger metric. Unmatched
    dates do not enter a paired test, but remain in within-task summaries.
    """
    matched = group_a[["Day", metric]].merge(
        group_b[["Day", metric]], on="Day", suffixes=("_A", "_B"), validate="one_to_one"
    )
    if len(matched):
        paired_difference = matched[f"{metric}_B"] - matched[f"{metric}_A"]
        return dict(
            Test="Paired exact signed rank",
            DaysA=len(group_a),
            DaysB=len(group_b),
            MatchedDays=len(matched),
            HigherB=int((paired_difference > 1e-14).sum()),
            MedianA=float(matched[f"{metric}_A"].median()),
            MedianB=float(matched[f"{metric}_B"].median()),
            MedianPairedDifference=float(paired_difference.median()),
            P=signed_rank_test(paired_difference),
        )

    return dict(
        Test="Independent exact rank permutation",
        DaysA=len(group_a),
        DaysB=len(group_b),
        MatchedDays=0,
        HigherB=np.nan,
        MedianA=float(group_a[metric].median()),
        MedianB=float(group_b[metric].median()),
        MedianPairedDifference=np.nan,
        P=rank_permutation(group_a[metric].to_numpy(), group_b[metric].to_numpy()),
    )


def compare_tasks(day):
    """Compare grasp and robot metrics within the same paradigm and band."""
    rows = []
    for (paradigm, band), group in day.groupby(["Paradigm", "Band"]):
        grasp_days = group.loc[group.Task.eq("Grasp")]
        robot_days = group.loc[group.Task.eq("Robot")]
        if grasp_days.empty or robot_days.empty:
            continue
        for metric in METRICS:
            rows.append(
                dict(
                    Paradigm=paradigm,
                    Band=band,
                    Metric=metric,
                    GroupA="Grasp",
                    GroupB="Robot",
                    Family=f"{paradigm}/task-comparison",
                    **compare_groups(grasp_days, robot_days, metric),
                )
            )
    return pd.DataFrame(rows)


def compare_robot_paradigms(day):
    """Compare robot imagery with actual robot movement on matching dates."""
    rows = []
    for band, group in day.loc[day.Task.eq("Robot")].groupby("Band"):
        imagined_days = group.loc[group.Paradigm.eq("Imagined")]
        real_days = group.loc[group.Paradigm.eq("RealMovement")]
        if imagined_days.empty or real_days.empty:
            continue
        for metric in ["SharedShare", "NormalizedChange", "SpecificShare"]:
            rows.append(
                dict(
                    Task="Robot",
                    Band=band,
                    Metric=metric,
                    GroupA="Imagined",
                    GroupB="RealMovement",
                    Family="Robot/imagined-real",
                    **compare_groups(imagined_days, real_days, metric),
                )
            )
    return pd.DataFrame(rows)


def original_resume_claims(day):
    """Group the six original real-movement tests for Holm correction."""
    rows = []
    real = day.loc[day.Paradigm.eq("RealMovement")]
    for band, metric in [
        ("HG", "SpecificShare"),
        ("HG", "NormalizedChange"),
        ("Beta", "NormalizedChange"),
        ("HG", "PairFractionDecreasing"),
    ]:
        group = real.loc[real.Band.eq(band)]
        grasp_days = group.loc[group.Task.eq("Grasp")]
        robot_days = group.loc[group.Task.eq("Robot")]
        if grasp_days.empty or robot_days.empty:
            continue
        rows.append(
            dict(
                Claim=f"{band}/{metric}/task difference",
                Family="original-six-resume-claims",
                **compare_groups(grasp_days, robot_days, metric),
            )
        )
    for task in ["Grasp", "Robot"]:
        group = real.loc[real.Task.eq(task) & real.Band.eq("Beta")]
        if not group.empty:
            rows.append(
                dict(
                    Claim=f"{task}/Beta/shared fraction vs .5",
                    Family="original-six-resume-claims",
                    P=signed_rank_test(group.SharedShare.to_numpy() - 0.5),
                )
            )
    return pd.DataFrame(rows)


def save_table(table, path, correction):
    """Save raw p-values alongside the Holm-adjusted values, when used."""
    if table.empty:
        return
    if correction == "holm":
        for column in ["P", "SignP", "SignedRankP"]:
            if column in table:
                table[f"{column}Holm"] = table.groupby("Family")[column].transform(
                    lambda values: holm(values.to_numpy())
                )
    table.to_csv(path, index=False)
    print(f"{path.name}: {len(table)} rows", flush=True)


def run_cohort(cohort):
    paths = {task: output_folder(task, cohort) / "crossnobis" for task in PARADIGMS}
    estimates = load_endpoints(paths, DEFAULT_PARADIGMS, list(BANDS))
    day = estimates[estimates.Scope.eq("Day")]
    cohort_day = day if cohort == "original" else day[day.Task.eq("Grasp")]
    changes = pair_changes(paths, DEFAULT_PARADIGMS, list(BANDS))
    if cohort != "original":
        changes = changes[changes.Task.eq("Grasp")]
    actions, pairs = action_and_pair_tests(changes)
    tables = {
        "within_task_tests": within_task(cohort_day),
        "beta_shared_threshold_tests": shared_thresholds(
            cohort_day, DEFAULT_THRESHOLDS
        ),
        "action_tests": actions,
        "pair_tests": pairs,
        "task_comparison_tests": compare_tasks(day),
    }
    if cohort == "original":
        tables["robot_paradigm_comparison_tests"] = compare_robot_paradigms(day)
        tables["original_resume_claim_tests"] = original_resume_claims(day)
        tables["band_comparison_tests"] = compare_bands(day)
    output = RESULTS / "statistics" / cohort
    output.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(output / "derived_endpoints.csv", index=False)
    for name, table in tables.items():
        save_table(table, output / f"{name}.csv", "holm")
    notes = dict(
        cohort=cohort,
        representation="227D centered PCA of 253 retained electrodes",
        independent_unit="Recording day; no frame, trial-pair or random-split pseudoreplication",
        tests="Two-sided exact day sign and signed rank; matched-date signed rank for task/paradigm differences; exact rank permutation when dates do not overlap",
        correction="Raw values and Holm per named Family are saved. Within: 3 bands per condition. Actions/pairs: 6/15 grasp or 7/21 Robot per band. Task: 9 comparisons per paradigm. Robot paradigms: 9. Beta thresholds: 25 original follow-ups.",
        band_followup="Additional exploratory paired band contrasts: 3 band pairs x 2 metrics per task/paradigm; Holm across all 6",
        interpretation="Changes in separation, not baseline decoding accuracy; specific/shared shares refer to change estimates, not neuron counts",
        assumptions="Independent recording-day errors; signed rank assumes symmetric paired differences. Single-participant, conditional on fitted PCA.",
        inputs={task: str(path) for task, path in paths.items()},
    )
    (output / "methods.json").write_text(json.dumps(notes, indent=2) + "\n")


def compare_bands(day):
    rows = []
    for (task, paradigm), group in day.groupby(["Task", "Paradigm"]):
        for first, second in [("Delta", "Beta"), ("Delta", "HG"), ("Beta", "HG")]:
            for metric in ["SpecificShare", "NormalizedChange"]:
                a, b = group[group.Band.eq(first)], group[group.Band.eq(second)]
                rows.append(
                    dict(
                        Task=task,
                        Paradigm=paradigm,
                        BandA=first,
                        BandB=second,
                        Metric=metric,
                        Family=f"{task}/{paradigm}/exploratory-band-contrasts",
                        **compare_groups(a, b, metric),
                    )
                )
    return pd.DataFrame(rows)


def run_statistics():
    for cohort in ["original", "excluded", "combined"]:
        run_cohort(cohort)


# --- 5. Run the analysis ---


def run_regions():
    """Run the mapped-electrode analysis with the same number of trial splits."""
    from regional import main as regional_main

    regional_main(["--repeats", str(REPEATS)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "estimate",
            "statistics",
            "regions",
            "reports",
            "verify",
        ],
        default="all",
    )
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage == "verify":
        from validation import verify_pca

        verify_pca()
        return
    if args.stage == "all":
        from validation import verify_methods

        verify_methods()
    if args.stage in ["all", "estimate"]:
        estimate_all()
    if args.stage in ["all", "statistics"]:
        run_statistics()
    if args.stage in ["all", "regions"]:
        run_regions()
    if args.stage in ["all", "reports"]:
        from reporting.pca import build_reports

        build_reports()
    if args.stage == "all":
        from validation import verify_pca

        verify_pca()

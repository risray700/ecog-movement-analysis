"""Measure movement separation and drift within each electrode region."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

from pca import BANDS, CHANNELS, FEATURE_HZ, RESULTS as PCA_RESULTS
from shared import (
    CHANNEL_MAP as CHANNEL_MAP_PATH,
    GRASP_FEATURES as GRASP_DATA_DIR,
    REGION_MAP as REGION_MAP_PATH,
    ROBOT_EXPORTS,
    ROBOT_METADATA as ROBOT_METADATA_PATH,
    adjust_families,
    array_view,
    describe_change,
    rank_permutation,
    signed_rank_test,
)


# --- 1. Load electrodes and trial windows ---


RESULTS_DIR = PCA_RESULTS / "regional"

FILE_CONFIGS = [
    {
        "task": "Grasp",
        "paradigm": "Imagined",
        "npz_path": GRASP_DATA_DIR / "all_bandsImagined25hzwithSessions.npz",
        "trials": 503,
        "days": 4,
    },
    {
        "task": "Grasp",
        "paradigm": "Observed",
        "npz_path": GRASP_DATA_DIR / "all_bandsObserved25hzwithSessions.npz",
        "trials": 456,
        "days": 3,
    },
    {
        "task": "Grasp",
        "paradigm": "RealMovement",
        "npz_path": GRASP_DATA_DIR / "all_bandsRealmovement25hzwithSessions.npz",
        "trials": 936,
        "days": 6,
    },
    {
        "task": "Robot",
        "paradigm": "Imagined",
        "npz_path": (
            ROBOT_EXPORTS / "all_bandsimaginedRobot3DArrow25hz_variable_state3.npz"
        ),
        "trials": 5626,
        "days": 39,
    },
    {
        "task": "Robot",
        "paradigm": "RealMovement",
        "npz_path": (
            ROBOT_EXPORTS / "realmovementrobot3darrow_25hz_variable_state3.npz"
        ),
        "trials": 378,
        "days": 8,
    },
]

REGION_ORDER = ["M1", "S1", "MFGc", "Pars_Oper", "SMG", "STG", "MTG"]
REPEATS = 50
RANDOM_SEED = 20261115
BALANCED_DRAWS = 100


def load_electrode_map():
    """Match channel IDs to region labels at the same grid locations."""
    region_map = np.load(REGION_MAP_PATH, allow_pickle=True)
    channel_map = np.load(CHANNEL_MAP_PATH, allow_pickle=False)

    if region_map.shape != (11, 23) or channel_map.shape != region_map.shape:
        raise ValueError("Both supplied maps must have shape 11 x 23.")
    if len(np.unique(channel_map)) != 253:
        raise ValueError("The supplied map must contain 253 unique channel IDs.")
    if set(np.unique(region_map)) != set(REGION_ORDER):
        raise ValueError("Unexpected region names in the supplied map.")
    if not np.array_equal(np.setdiff1d(np.arange(256), channel_map), [107, 112, 117]):
        raise ValueError("The original excluded channel IDs have changed.")
    np.testing.assert_array_equal(np.sort(channel_map.ravel()), CHANNELS)

    rows = []
    for (row, column), channel in np.ndenumerate(channel_map):
        rows.append(
            {
                "Channel": int(channel),
                "Region": str(region_map[row, column]),
                "MapRow": row,
                "MapColumn": column,
            }
        )
    return pd.DataFrame(rows).sort_values("Channel").reset_index(drop=True)


def make_balanced_channel_sets(electrodes):
    """Use three electrodes per region, the size of the smallest region."""
    count = int(electrodes.groupby("Region").size().min())
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for region in REGION_ORDER:
        channels = electrodes.loc[electrodes.Region.eq(region), "Channel"].to_numpy()
        for draw in range(BALANCED_DRAWS):
            subset = np.sort(rng.choice(channels, size=count, replace=False))
            rows.append(
                {
                    "Region": region,
                    "Draw": draw,
                    "Channels": ";".join(map(str, subset)),
                    "Electrodes": count,
                }
            )
    return pd.DataFrame(rows)


def window_settings(task):
    """Set the task windows and keep a separate view of the Robot trial's actual end."""
    width = 15 if task == "Grasp" else 10
    starts = range(0, 105, 15) if task == "Grasp" else range(0, 26, 5)
    windows = [
        {
            "Window": index,
            "StartFrame": start,
            "StopFrameExclusive": start + width,
            "Seconds": (start + (width - 1) / 2) / FEATURE_HZ,
        }
        for index, start in enumerate(starts)
    ]
    if task == "Grasp":
        return windows, [("State3Endpoint", 0, 6)], [0, 6]

    windows.append(
        {"Window": 6, "StartFrame": -1, "StopFrameExclusive": -1, "Seconds": -1}
    )
    return windows, [("Primary35", 0, 5), ("ActualEndpoint", 0, 6)], [0, 5, 6]


def read_trial_metadata(config):
    """Validate the raw NPZ identities against the saved trial metadata."""
    with np.load(config["npz_path"], allow_pickle=True) as saved:
        labels = saved["y"].astype(int)
        days = saved["days"].astype(str)
        sessions = saved["session_times"].astype(str)
        band_names = [str(value).lower() for value in saved["group_names"]]
        metadata = pd.DataFrame(
            {
                "SourceTrial": np.arange(len(labels)),
                "Target": labels,
                "Day": days,
                "Session": sessions,
            }
        )

        if config["task"] == "Grasp":
            metadata["Trial"] = metadata.SourceTrial
            metadata["State3Bins"] = 105
        else:
            lengths = saved["state3_lengths"].astype(int)
            valid_mask = saved["state3_valid_mask"]
            expected_mask = np.arange(valid_mask.shape[1])[None, :] < lengths[:, None]
            if not np.array_equal(valid_mask, expected_mask):
                raise ValueError(
                    "Robot valid-frame mask disagrees with State 3 lengths."
                )
            if float(saved["bin_hz"]) != FEATURE_HZ:
                raise ValueError("Robot feature rate is not 25 Hz.")
            cached = pd.read_csv(ROBOT_METADATA_PATH, dtype={"day": str})
            cached = cached[cached.paradigm.eq(config["paradigm"])]
            cached = cached.set_index("local_trial").loc[metadata.SourceTrial]
            for expected, actual in [
                (labels, cached.target.to_numpy()),
                (days, cached.day.to_numpy()),
                (lengths, cached.state3_bins.to_numpy()),
                (saved["source_files"], cached.raw_file.to_numpy()),
            ]:
                np.testing.assert_array_equal(expected, actual)
            metadata["Trial"] = cached.trial.to_numpy()
            metadata["State3Bins"] = lengths
            metadata = metadata[metadata.State3Bins.ge(35)].reset_index(drop=True)

    if len(metadata) != config["trials"] or metadata.Day.nunique() != config["days"]:
        raise ValueError("The original production cohort has changed.")

    return metadata, band_names


def average_electrode_windows(config, metadata, band_index, channels, windows):
    """Average valid electrode features within each trial before any inference."""
    raw = array_view(config["npz_path"], "X_state3")
    if raw.ndim != 4 or raw.shape[2] != 256:
        raise ValueError("Expected trial x band x 256 channels x time.")
    if config["task"] == "Grasp" and raw.shape[-1] != 105:
        raise ValueError("Grasp State 3 must have exactly 105 feature frames.")

    vectors = np.empty((len(metadata), len(windows), len(channels)), dtype=float)
    for trial_index, trial in enumerate(metadata.itertuples()):
        for window_index, window in enumerate(windows):
            stop = window["StopFrameExclusive"]
            if stop == -1:
                stop = trial.State3Bins
                start = stop - 10
            else:
                start = window["StartFrame"]
            if not 0 <= start < stop <= trial.State3Bins:
                raise ValueError("A requested window extends beyond recorded State 3.")
            values = raw[trial.SourceTrial, band_index, :, start:stop][channels]
            if not np.isfinite(values).all():
                raise ValueError(
                    "A trial window contains NaN padding or invalid values."
                )
            vectors[trial_index, window_index] = values.mean(axis=1, dtype=float)
    return vectors


# --- 2. Regional distances and matched electrode counts ---


METRICS = ["FullCovariance", "Diagonal"]


def validate_inputs(vectors, labels, days, electrodes):
    """Require finite windows and at least two trials in each of three folds."""
    vectors = np.asarray(vectors, dtype=float)
    labels = np.asarray(labels)
    days = np.asarray(days).astype(str)
    if vectors.ndim != 3 or vectors.shape[-1] != len(electrodes):
        raise ValueError("Expected trial x window x mapped-electrode vectors.")
    if len(labels) != len(vectors) or len(days) != len(vectors):
        raise ValueError("Trial metadata and feature rows differ.")
    if not np.isfinite(vectors).all():
        raise ValueError("Every included trial must supply every requested window.")

    targets, dates = np.unique(labels), np.unique(days)
    groups = []
    for day_index, day in enumerate(dates):
        for target_index, target in enumerate(targets):
            indices = np.flatnonzero((days == day) & (labels == target))
            if len(indices) < 6:
                raise ValueError(f"{day}, action {target}: fewer than six trials.")
            groups.append((day_index, target_index, indices))
    return vectors, targets, dates, groups


def make_centers(vectors, groups, partitions, day_count, target_count):
    """Use identical day weights in the two independent evaluation folds."""
    feature_count = vectors.shape[-1]
    day_centers = np.empty(
        (3, day_count, target_count, vectors.shape[1], feature_count)
    )
    weights = np.zeros((day_count, target_count))
    for (day_index, target_index, indices), parts in zip(groups, partitions):
        weights[day_index, target_index] = len(indices)
        for fold, trial_indices in enumerate(parts):
            day_centers[fold, day_index, target_index] = vectors[trial_indices].mean(
                axis=0
            )
    weights /= weights.sum(axis=0, keepdims=True)
    pooled = np.einsum("fdatc,da->fatc", day_centers, weights)
    equal_day = day_centers.mean(axis=1)
    return np.concatenate([pooled[:, None], equal_day[:, None], day_centers], axis=1)


def training_residuals(vectors, partitions, noise_fold, noise_windows):
    """Estimate trial noise using only fold C, retaining all paired windows."""
    residuals = []
    for parts in partitions:
        current = vectors[parts[noise_fold]][:, noise_windows]
        correction = np.sqrt(len(current) / (len(current) - 1))
        centered = (current - current.mean(axis=0)) * correction
        residuals.append(centered.reshape(-1, vectors.shape[-1]))
    return np.concatenate(residuals)


def fit_region_precision(residuals, variances, indices):
    """Shrink noise correlations after fold-C per-electrode standardization."""
    scales = np.sqrt(variances[indices])
    standardized = residuals[:, indices] / scales
    precision = LedoitWolf(assume_centered=True).fit(standardized).precision_
    return precision / scales[:, None] / scales[None, :]


def cross_product(first, precision, second, dimensions):
    """Signed squared noise-normalized cross-product per recorded electrode."""
    return np.einsum("...i,ij,...j->...", first, precision, second) / dimensions


def estimate_regions(
    vectors,
    labels,
    days,
    electrodes,
    windows,
    views,
    noise_windows,
    repeats=50,
    seed=20261115,
):
    """Use the same trial partitions for every electrode and anatomical region.

    Folds A/B estimate patterns. Independent fold C estimates noise. Rotate C
    three ways, average 50 partitions, and retain days as the inferential units.
    """
    vectors, targets, dates, groups = validate_inputs(vectors, labels, days, electrodes)
    if len(windows) != vectors.shape[1]:
        raise ValueError("Window metadata does not match the feature array.")
    regions = list(dict.fromkeys(electrodes.Region))
    region_indices = [
        np.flatnonzero(electrodes.Region.eq(region)) for region in regions
    ]
    pairs = np.array(list(combinations(range(len(targets)), 2)))
    scopes = [("Pooled", ""), ("EqualDay", "")] + [("Day", day) for day in dates]

    scope_count, window_count = len(scopes), len(windows)
    pair_values = np.zeros((2, len(regions), scope_count, len(pairs), window_count))
    shared_values = np.zeros((2, len(regions), scope_count, len(views)))
    action_values = np.zeros(
        (2, len(regions), scope_count, len(views), len(targets), 2)
    )
    electrode_separation = np.zeros((scope_count, window_count, len(electrodes)))
    electrode_shared = np.zeros((scope_count, len(views), len(electrodes)))
    electrode_specific = np.zeros_like(electrode_shared)
    weight = 1 / (3 * repeats)
    rng = np.random.default_rng(seed)

    with threadpool_limits(limits=1):
        for repeat in range(repeats):
            partitions = [
                np.array_split(rng.permutation(ids), 3) for _, _, ids in groups
            ]
            centers = make_centers(
                vectors, groups, partitions, len(dates), len(targets)
            )

            for noise_fold in range(3):
                residuals = training_residuals(
                    vectors, partitions, noise_fold, noise_windows
                )
                variances = np.mean(residuals**2, axis=0)
                if not np.isfinite(variances).all() or np.any(variances <= 0):
                    raise ValueError(
                        "A mapped electrode has zero or invalid noise variance."
                    )
                fold_a, fold_b = [fold for fold in range(3) if fold != noise_fold]
                difference_a = (
                    centers[fold_a][:, pairs[:, 0]] - centers[fold_a][:, pairs[:, 1]]
                )
                difference_b = (
                    centers[fold_b][:, pairs[:, 0]] - centers[fold_b][:, pairs[:, 1]]
                )
                electrode_separation += weight * np.mean(
                    difference_a * difference_b / variances, axis=1
                )

                shifts = []
                for view_index, (_, first, last) in enumerate(views):
                    change_a = (
                        centers[fold_a, :, :, last] - centers[fold_a, :, :, first]
                    )
                    change_b = (
                        centers[fold_b, :, :, last] - centers[fold_b, :, :, first]
                    )
                    shared_a, shared_b = change_a.mean(axis=1), change_b.mean(axis=1)
                    specific_a = change_a - shared_a[:, None]
                    specific_b = change_b - shared_b[:, None]
                    shifts.append(
                        (change_a, change_b, shared_a, shared_b, specific_a, specific_b)
                    )
                    electrode_shared[:, view_index] += (
                        weight * shared_a * shared_b / variances
                    )
                    electrode_specific[:, view_index] += weight * np.mean(
                        specific_a * specific_b / variances, axis=1
                    )

                for region_index, indices in enumerate(region_indices):
                    precision = fit_region_precision(residuals, variances, indices)
                    diagonal = np.diag(1 / variances[indices])
                    for metric_index, current_precision in enumerate(
                        [precision, diagonal]
                    ):
                        key = (metric_index, region_index)
                        pair_values[key] += weight * cross_product(
                            difference_a[..., indices],
                            current_precision,
                            difference_b[..., indices],
                            len(indices),
                        )
                        for view_index, shift in enumerate(shifts):
                            (
                                change_a,
                                change_b,
                                shared_a,
                                shared_b,
                                specific_a,
                                specific_b,
                            ) = shift
                            shared_values[key][:, view_index] += weight * cross_product(
                                shared_a[..., indices],
                                current_precision,
                                shared_b[..., indices],
                                len(indices),
                            )
                            action_values[key][
                                :, view_index, :, 0
                            ] += weight * cross_product(
                                change_a[..., indices],
                                current_precision,
                                change_b[..., indices],
                                len(indices),
                            )
                            action_values[key][
                                :, view_index, :, 1
                            ] += weight * cross_product(
                                specific_a[..., indices],
                                current_precision,
                                specific_b[..., indices],
                                len(indices),
                            )
            if (repeat + 1) % 10 == 0:
                print(f"  trial partitions: {repeat + 1}/{repeats}", flush=True)

    # The average action-specific change plus shared change gives the mean total change.
    np.testing.assert_allclose(
        shared_values + action_values[..., 1].mean(axis=-1),
        action_values[..., 0].mean(axis=-1),
        rtol=1e-8,
        atol=1e-10,
    )
    for index, indices in enumerate(region_indices):
        np.testing.assert_allclose(
            pair_values[1, index].mean(axis=1),
            electrode_separation[..., indices].mean(axis=-1),
            rtol=1e-8,
            atol=1e-10,
        )
    return {
        "regions": regions,
        "region_indices": region_indices,
        "targets": targets,
        "scopes": scopes,
        "pairs": pairs,
        "pair_values": pair_values,
        "shared_values": shared_values,
        "action_values": action_values,
        "electrode_separation": electrode_separation,
        "electrode_shared": electrode_shared,
        "electrode_specific": electrode_specific,
    }


def change_columns(beginning, endpoint, shared, specific):
    """A valid fraction needs positive total change and a ratio between 0 and 1."""
    separation_total = abs(beginning) + abs(endpoint)
    total_change = shared + specific
    share = specific / total_change if abs(total_change) > 1e-12 else np.nan
    return {
        "Beginning": beginning,
        "Endpoint": endpoint,
        "Change": endpoint - beginning,
        "NormalizedChange": (
            (endpoint - beginning) / separation_total
            if separation_total > 1e-12
            else np.nan
        ),
        "SharedChange": shared,
        "SpecificChange": specific,
        "SpecificShare": share,
        "ShareInUnitInterval": bool(total_change > 0 and 0 <= share <= 1),
    }


def make_result_tables(estimates, electrodes, windows, views):
    """Store region estimates and electrode-level diagonal estimates separately."""
    records = {
        name: [] for name in ["endpoints", "pairs", "time", "actions", "electrodes"]
    }
    targets = estimates["targets"]

    for metric_index, metric in enumerate(METRICS):
        for region_index, region in enumerate(estimates["regions"]):
            indices = estimates["region_indices"][region_index]
            for scope_index, (scope, day) in enumerate(estimates["scopes"]):
                identity = {
                    "Metric": metric,
                    "Region": region,
                    "Electrodes": len(indices),
                    "Scope": scope,
                    "Day": day,
                }
                distances = estimates["pair_values"][
                    metric_index, region_index, scope_index
                ]
                for window_index, window in enumerate(windows):
                    records["time"].append(
                        dict(
                            identity,
                            **window,
                            Distance=distances[:, window_index].mean(),
                        )
                    )
                    for pair_index, (first, second) in enumerate(estimates["pairs"]):
                        records["pairs"].append(
                            dict(
                                identity,
                                **window,
                                Action1=targets[first],
                                Action2=targets[second],
                                Distance=distances[pair_index, window_index],
                            )
                        )
                for view_index, (view, first, last) in enumerate(views):
                    actions = estimates["action_values"][
                        metric_index, region_index, scope_index, view_index
                    ]
                    shared = estimates["shared_values"][
                        metric_index, region_index, scope_index, view_index
                    ]
                    records["endpoints"].append(
                        dict(
                            identity,
                            View=view,
                            PairsIncreasing=int(
                                (distances[:, last] > distances[:, first]).sum()
                            ),
                            **change_columns(
                                distances[:, first].mean(),
                                distances[:, last].mean(),
                                shared,
                                actions[:, 1].mean(),
                            ),
                        )
                    )
                    for action_index, action in enumerate(targets):
                        records["actions"].append(
                            dict(
                                identity,
                                View=view,
                                Action=action,
                                NetChange=actions[action_index, 0],
                                SpecificChange=actions[action_index, 1],
                            )
                        )

    for scope_index, (scope, day) in enumerate(estimates["scopes"]):
        for view_index, (view, first, last) in enumerate(views):
            for channel_index, electrode in enumerate(electrodes.itertuples()):
                separation = estimates["electrode_separation"][
                    scope_index, :, channel_index
                ]
                records["electrodes"].append(
                    dict(
                        Scope=scope,
                        Day=day,
                        View=view,
                        Channel=electrode.Channel,
                        Region=electrode.Region,
                        **change_columns(
                            separation[first],
                            separation[last],
                            estimates["electrode_shared"][
                                scope_index, view_index, channel_index
                            ],
                            estimates["electrode_specific"][
                                scope_index, view_index, channel_index
                            ],
                        ),
                    )
                )
    return {name: pd.DataFrame(rows) for name, rows in records.items()}


def make_balanced_summary(electrode_table, balanced_sets):
    """Describe 100 fixed three-electrode subsets; subsets are not new days.

    This is the diagonal metric with independent fold-C channel variances.
    It is a sensitivity analysis, not a replacement full-covariance estimate.
    """
    rows = []
    columns = ["Beginning", "Endpoint", "SharedChange", "SpecificChange"]
    for (scope, day, view), frame in electrode_table.groupby(
        ["Scope", "Day", "View"], dropna=False
    ):
        frame = frame.set_index("Channel")
        for region, subsets in balanced_sets.groupby("Region", sort=False):
            indices = np.array(
                [[int(ch) for ch in value.split(";")] for value in subsets.Channels]
            )
            selected = frame.loc[indices.ravel(), columns].to_numpy()
            values = selected.reshape(
                len(indices), indices.shape[1], len(columns)
            ).mean(axis=1)
            beginning, endpoint, shared, specific = values.T
            denominator = abs(beginning) + abs(endpoint)
            normalized = np.divide(
                endpoint - beginning,
                denominator,
                out=np.full(len(indices), np.nan),
                where=denominator > 1e-12,
            )
            summary = {
                "Region": region,
                "Scope": scope,
                "Day": day,
                "View": view,
                "Electrodes": indices.shape[1],
                "Draws": len(indices),
                "UniqueSets": len(np.unique(indices, axis=0)),
                "FractionIncreasing": float(np.mean(endpoint > beginning)),
            }
            for name, data in [
                ("NormalizedChange", normalized),
                ("SpecificChange", specific),
                ("SharedChange", shared),
            ]:
                summary[f"{name}Median"] = float(np.nanmedian(data))
                summary[f"{name}Q25"] = float(np.nanquantile(data, 0.25))
                summary[f"{name}Q75"] = float(np.nanquantile(data, 0.75))
            rows.append(summary)
    return pd.DataFrame(rows)


# --- 3. Day-level regional tests ---


def within_condition_tests(endpoints):
    rows = []
    keys = ["Task", "Paradigm", "Region", "Band", "View"]
    for identity, frame in endpoints.groupby(keys):
        task, paradigm = identity[:2]
        rows.append(
            dict(
                zip(keys, identity),
                Family=f"{task}/{paradigm}/all-regions-bands-views",
                **describe_change(frame.Change.to_numpy()),
            )
        )
    return adjust_families(pd.DataFrame(rows), ["SignP", "SignedRankP"])


def make_pair_changes(pairs, manifests):
    """Match beginning and endpoint for the same day and the same action pair."""
    chunks = []
    keys = ["Task", "Paradigm", "Region", "Band", "Day", "Action1", "Action2"]
    for task, manifest in manifests.items():
        current = pairs[pairs.Task.eq(task)]
        for view, first, last in manifest["views"]:
            beginning = current[current.Window.eq(first)][keys + ["Distance"]]
            endpoint = current[current.Window.eq(last)][keys + ["Distance"]]
            joined = beginning.merge(
                endpoint,
                on=keys,
                suffixes=("_Beginning", "_Endpoint"),
                validate="one_to_one",
            )
            joined["View"] = view
            joined["Change"] = joined.Distance_Endpoint - joined.Distance_Beginning
            chunks.append(joined)
    return pd.concat(chunks, ignore_index=True)


def action_and_pair_tests(changes):
    """Average across each action's pairs before testing its change across days."""
    pair_rows, action_rows = [], []
    keys = ["Task", "Paradigm", "Region", "Band", "View"]
    for identity, frame in changes.groupby(keys):
        common = dict(zip(keys, identity))
        task, paradigm = identity[:2]
        for (first, second), pair in frame.groupby(["Action1", "Action2"]):
            pair_rows.append(
                dict(
                    common,
                    Action1=first,
                    Action2=second,
                    Family=f"{task}/{paradigm}/all-region-band-view-pairs",
                    **describe_change(pair.Change.to_numpy()),
                )
            )
        for action in np.unique(frame[["Action1", "Action2"]]):
            selected = frame[frame.Action1.eq(action) | frame.Action2.eq(action)]
            changes_by_day = selected.groupby("Day").Change.mean()
            action_rows.append(
                dict(
                    common,
                    Action=action,
                    Family=f"{task}/{paradigm}/all-region-band-view-actions",
                    **describe_change(changes_by_day.to_numpy()),
                )
            )
    return (
        adjust_families(pd.DataFrame(action_rows), ["SignP", "SignedRankP"]),
        adjust_families(pd.DataFrame(pair_rows), ["SignP", "SignedRankP"]),
    )


def valid_metric(frame, metric):
    """Ratios require a positive total temporal-change estimate for inference."""
    keep = np.isfinite(frame[metric])
    if metric == "SpecificShare":
        keep &= (frame.SharedChange + frame.SpecificChange) > 1e-12
    return frame[keep]


def compare_days(first, second, metric):
    """Positive effect means the second group has a larger day-level estimate."""
    original_counts = (len(first), len(second))
    first, second = valid_metric(first, metric), valid_metric(second, metric)
    matched = first[["Day", metric]].merge(
        second[["Day", metric]], on="Day", suffixes=("_A", "_B"), validate="one_to_one"
    )
    result = {
        "DaysA": len(first),
        "DaysB": len(second),
        "MatchedDays": len(matched),
        "DroppedDaysA": original_counts[0] - len(first),
        "DroppedDaysB": original_counts[1] - len(second),
        "MedianA": np.nan,
        "MedianB": np.nan,
        "Effect": np.nan,
        "P": 1.0,
    }
    if len(matched):
        difference = matched[metric + "_B"] - matched[metric + "_A"]
        result.update(
            Test="Paired exact signed rank",
            MedianA=matched[metric + "_A"].median(),
            MedianB=matched[metric + "_B"].median(),
            Effect=difference.median(),
            P=signed_rank_test(difference.to_numpy()),
        )
    elif len(first) >= 2 and len(second) >= 2:
        result.update(
            Test="Independent exact rank permutation",
            MedianA=first[metric].median(),
            MedianB=second[metric].median(),
            Effect=second[metric].median() - first[metric].median(),
            P=rank_permutation(first[metric].to_numpy(), second[metric].to_numpy()),
        )
    else:
        result["Test"] = "Insufficient valid days"
    return result


def comparison_tests(endpoints):
    rows = []
    endpoints = endpoints[endpoints.View.isin(["State3Endpoint", "ActualEndpoint"])]
    metrics = ["NormalizedChange", "SpecificChange", "SpecificShare"]
    for (paradigm, region, band), frame in endpoints.groupby(
        ["Paradigm", "Region", "Band"]
    ):
        grasp, robot = frame[frame.Task.eq("Grasp")], frame[frame.Task.eq("Robot")]
        if grasp.empty or robot.empty:
            continue
        for metric in metrics:
            rows.append(
                dict(
                    Comparison="Robot minus grasp",
                    Paradigm=paradigm,
                    Region=region,
                    Band=band,
                    Metric=metric,
                    Family=f"{paradigm}/63-task-comparisons",
                    **compare_days(grasp, robot, metric),
                )
            )
    robot = endpoints[endpoints.Task.eq("Robot")]
    for (region, band), frame in robot.groupby(["Region", "Band"]):
        imagined = frame[frame.Paradigm.eq("Imagined")]
        real = frame[frame.Paradigm.eq("RealMovement")]
        if imagined.empty or real.empty:
            continue
        for metric in metrics:
            rows.append(
                dict(
                    Comparison="Real minus imagined robot",
                    Paradigm="Robot paradigms",
                    Region=region,
                    Band=band,
                    Metric=metric,
                    Family="Robot/63-paradigm-comparisons",
                    **compare_days(imagined, real, metric),
                )
            )
    return adjust_families(pd.DataFrame(rows), ["P"])


def region_difference_tests(endpoints):
    """Test the difference between regions on the same recording dates."""
    rows = []
    for (task, paradigm, band, view), frame in endpoints.groupby(
        ["Task", "Paradigm", "Band", "View"]
    ):
        for first, second in combinations(sorted(frame.Region.unique()), 2):
            group_a, group_b = (
                frame[frame.Region.eq(first)],
                frame[frame.Region.eq(second)],
            )
            for metric in ["NormalizedChange", "SpecificChange"]:
                rows.append(
                    dict(
                        Task=task,
                        Paradigm=paradigm,
                        Band=band,
                        View=view,
                        RegionA=first,
                        RegionB=second,
                        Metric=metric,
                        Family=f"{task}/{paradigm}/all-region-contrasts-bands-views-metrics",
                        **compare_days(group_a, group_b, metric),
                    )
                )
    return adjust_families(pd.DataFrame(rows), ["P"])


def run_statistics(results_dir):
    results_dir = Path(results_dir)
    output = results_dir / "statistics"
    output.mkdir(exist_ok=True)
    endpoints, pairs, manifests = [], [], {}
    for task, folder in [("Grasp", "object_grasp"), ("Robot", "robot_state3")]:
        if not (results_dir / folder / "endpoints.csv").exists():
            continue
        manifests[task] = json.loads(
            (results_dir / folder / "manifest.json").read_text()
        )
        for name, chunks in [("endpoints", endpoints), ("pairs", pairs)]:
            table = pd.read_csv(
                results_dir / folder / f"{name}.csv", dtype={"Day": str}
            )
            chunks.append(
                table[table.Metric.eq("FullCovariance") & table.Scope.eq("Day")]
            )
    if not endpoints:
        raise FileNotFoundError("Run an electrode task analysis first.")
    endpoints, pairs = pd.concat(endpoints), pd.concat(pairs)
    changes = make_pair_changes(pairs, manifests)
    actions, pair_tests = action_and_pair_tests(changes)
    tables = {
        "within_condition_tests": within_condition_tests(endpoints),
        "action_tests": actions,
        "pair_tests": pair_tests,
        "comparison_tests": comparison_tests(endpoints),
        "region_difference_tests": region_difference_tests(endpoints),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "methods.json").write_text(
        json.dumps(
            {
                "unit": "Recording day; one participant; trials assumed independent within each fold",
                "primary_estimator": "Full regional covariance, divided by region electrode count",
                "within": "Two-sided exact day sign tests; signed-rank sensitivity retained",
                "families": "Within each task/paradigm, include all regions, bands and views; separate action, pair and direct-region families",
                "task_and_paradigm_families": "63 tests: seven regions x three bands x three metrics",
                "share_rule": "Signed shares are saved; exclude nonpositive total temporal change only from share inference and record dropped days",
                "sensitivity": "Diagonal and equal-count results are descriptive, with no extra p-value searches",
                "comparison_sign": "Robot minus grasp, real minus imagined robot, or RegionB minus RegionA",
            },
            indent=2,
        )
        + "\n"
    )
    print("Saved regional day-level statistics.", flush=True)


# --- 4. Run the analysis ---


def run_task(task, electrodes, balanced_sets, repeats):
    output = RESULTS_DIR / ("object_grasp" if task == "Grasp" else "robot_state3")
    output.mkdir(parents=True, exist_ok=True)
    all_tables = {}
    cohorts = []
    provenance = []

    for config in [item for item in FILE_CONFIGS if item["task"] == task]:
        metadata, band_names = read_trial_metadata(config)
        windows, views, noise_windows = window_settings(task)
        cohorts.append(metadata.assign(Paradigm=config["paradigm"]))
        stat = config["npz_path"].stat()
        provenance.append(
            {
                "path": str(config["npz_path"]),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )

        for band, source_band in BANDS.items():
            started = time.monotonic()
            print(
                f"{task} / {config['paradigm']} / {band}: averaging trial windows",
                flush=True,
            )
            vectors = average_electrode_windows(
                config,
                metadata,
                band_names.index(source_band),
                electrodes.Channel.to_numpy(),
                windows,
            )
            provenance.append(
                {
                    "condition": f"{config['paradigm']}/{band}",
                    "window_vectors_sha256": hashlib.sha256(
                        vectors.tobytes()
                    ).hexdigest(),
                }
            )
            estimates = estimate_regions(
                vectors,
                metadata.Target.to_numpy(),
                metadata.Day.to_numpy(),
                electrodes,
                windows,
                views,
                noise_windows,
                repeats,
                RANDOM_SEED,
            )
            tables = make_result_tables(estimates, electrodes, windows, views)
            tables["balanced_summary"] = make_balanced_summary(
                tables["electrodes"], balanced_sets
            )
            for name, table in tables.items():
                table.insert(0, "Band", band)
                table.insert(0, "Paradigm", config["paradigm"])
                table.insert(0, "Task", task)
                all_tables.setdefault(name, []).append(table)
            print(
                f"  completed all seven regions in {time.monotonic() - started:.1f} s",
                flush=True,
            )

    for name, chunks in all_tables.items():
        pd.concat(chunks, ignore_index=True).to_csv(output / f"{name}.csv", index=False)
    pd.concat(cohorts, ignore_index=True).to_csv(
        output / "trial_metadata.csv", index=False
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "task": task,
                "repeats": repeats,
                "seed": RANDOM_SEED,
                "windows": windows,
                "views": views,
                "noise_windows": noise_windows,
                "sources": provenance,
            },
            indent=2,
        )
        + "\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", "grasp", "robot"], default="all")
    parser.add_argument(
        "--stage",
        choices=["all", "estimate", "statistics", "report"],
        default="all",
        help="Rebuild a saved-results stage without repeating the trial analysis.",
    )
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        from reporting.regional import build_report

        build_report(RESULTS_DIR, global_representation="227D PCA")
        return
    if args.stage == "statistics":
        run_statistics(RESULTS_DIR)
        return

    electrodes = load_electrode_map()
    balanced_sets = make_balanced_channel_sets(electrodes)
    electrodes.to_csv(RESULTS_DIR / "electrode_regions.csv", index=False)
    balanced_sets.to_csv(RESULTS_DIR / "balanced_channel_sets.csv", index=False)
    tasks = ["Grasp", "Robot"] if args.task == "all" else [args.task.title()]
    for task in tasks:
        run_task(task, electrodes, balanced_sets, args.repeats)

    if args.stage == "estimate":
        return

    run_statistics(RESULTS_DIR)
    if all(
        (RESULTS_DIR / folder / "endpoints.csv").exists()
        for folder in ["object_grasp", "robot_state3"]
    ):
        from reporting.regional import build_report

        build_report(RESULTS_DIR, global_representation="227D PCA")

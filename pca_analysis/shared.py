"""Shared input paths, crossnobis, and recording-day tests."""

import os
from itertools import combinations
from pathlib import Path
import struct
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits


# --- 1. Data paths and readers ---


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = (
    Path(os.environ.get("ECOG_DATA_ROOT", REPO_ROOT / "data")).expanduser().resolve()
)
RESULTS_ROOT = (
    Path(os.environ.get("ECOG_RESULTS_ROOT", REPO_ROOT / "results"))
    .expanduser()
    .resolve()
)
GRASP_FEATURES = DATA_ROOT / "ObjectGraspImaginedAnalysis/ObjectGraspImaginedData"
ROBOT_ROOT = DATA_ROOT / "Robot3DArrowAnalysis"
ROBOT_EXPORTS = ROBOT_ROOT / "excluded_day_neighbor_analysis"
ROBOT_CACHE = ROBOT_ROOT / "Current_AE_PCA_Drift25Hz/data_cache"
ROBOT_METADATA = ROBOT_CACHE / "analysis_trial_metadata.csv"
CHANNEL_MAP = DATA_ROOT / "finalchannel_index_map_11x23.npy"
REGION_MAP = DATA_ROOT / "structural_map_wide_11x23.npy"


def array_view(path, key):
    """Memory-map uncompressed NPZ arrays and load compressed arrays normally."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            with np.load(path, allow_pickle=False) as data:
                return data[key]
    with open(path, "rb") as handle:
        handle.seek(info.header_offset)
        header = handle.read(30)
        name_length, extra_length = struct.unpack("<HH", header[26:30])
        handle.seek(name_length + extra_length, 1)
        version = np.lib.format.read_magic(handle)
        shape, fortran, dtype = np.lib.format._read_array_header(handle, version)
        offset = handle.tell()
    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
        offset=offset,
        shape=shape,
        order="F" if fortran else "C",
    )


# --- 2. Crossnobis and change vectors ---


def validate_trial_windows(vectors, labels, days):
    """Require complete matched windows and enough trials for three folds."""
    x = np.asarray(vectors, dtype=float)
    labels, days = np.asarray(labels), np.asarray(days).astype(str)
    if x.ndim != 3 or x.shape[-1] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite trial x window x feature vectors.")
    targets, day_values = np.unique(labels), np.unique(days)
    groups = []
    for day_index, day in enumerate(day_values):
        for target_index, target in enumerate(targets):
            indices = np.flatnonzero((days == day) & (labels == target))
            if len(indices) < 6:
                raise ValueError(
                    f"{day}, action {target}: need at least six trials, found {len(indices)}"
                )
            groups.append((day_index, target_index, indices))
    return x, labels, days, targets, day_values, groups


def estimate_condition(
    vectors,
    labels,
    days,
    windows,
    views,
    noise_indices,
    repeats=50,
    seed=20261115,
    extras=None,
):
    """Measure separation and drift using noise estimated from held-out trials.

    Split trials within each recording day and action. Use A and B for the
    action means and C for noise. Rotate the three roles and average the
    estimates. Keep all windows from a trial in the same fold.
    """
    x, labels, days, targets, day_values, groups = validate_trial_windows(
        vectors, labels, days
    )
    feature_count = x.shape[-1]
    if len(windows) != x.shape[1]:
        raise ValueError("Window metadata does not match vectors.")
    pair_indices = np.array(list(combinations(range(len(targets)), 2)))
    scopes = [("Pooled", ""), ("EqualDay", "")] + [("Day", day) for day in day_values]
    shape = (repeats, len(scopes), len(pair_indices), x.shape[1])
    pairs = np.zeros(shape)
    shifts = np.zeros((repeats, len(scopes), len(views), len(targets), 2))
    common = np.zeros((repeats, len(scopes), len(views)))
    extras = extras or {}
    extra_sums = {
        name: np.zeros((len(pair_indices), value.shape[1]))
        for name, value in extras.items()
    }
    extra_counts = {name: np.zeros_like(value) for name, value in extra_sums.items()}
    rng = np.random.default_rng(seed)
    with threadpool_limits(limits=1):
        for repeat in range(repeats):
            partitions = [
                np.array_split(rng.permutation(indices), 3) for _, _, indices in groups
            ]
            # Start with means per day so both evaluation folds use the same day weights.
            by_day = np.zeros(
                (3, len(day_values), len(targets), x.shape[1], feature_count)
            )
            for (day_index, target_index, _), parts in zip(groups, partitions):
                for fold in range(3):
                    by_day[fold, day_index, target_index] = x[parts[fold]].mean(axis=0)
            pooled = np.zeros((3, len(targets), x.shape[1], feature_count))
            for day_index, target_index, indices in groups:
                weight = len(indices) / np.sum(labels == targets[target_index])
                pooled[:, target_index] += weight * by_day[:, day_index, target_index]
            centers = np.concatenate(
                [pooled[:, None], by_day.mean(axis=1)[:, None], by_day], axis=1
            )
            for covariance_fold in range(3):
                residuals = []
                for parts in partitions:
                    z = x[parts[covariance_fold]][:, noise_indices]
                    # Correct the residuals for estimating the action mean from the same trials.
                    z = (z - z.mean(axis=0)) * np.sqrt(len(z) / (len(z) - 1))
                    residuals.append(z.reshape(-1, feature_count))
                precision = (
                    LedoitWolf(assume_centered=True)
                    .fit(np.concatenate(residuals))
                    .precision_
                )
                a, b = [fold for fold in range(3) if fold != covariance_fold]
                da = (
                    centers[a, :, pair_indices[:, 0]]
                    - centers[a, :, pair_indices[:, 1]]
                )
                db = (
                    centers[b, :, pair_indices[:, 0]]
                    - centers[b, :, pair_indices[:, 1]]
                )
                # Axes are action pair, pooling scheme, window, and feature.
                value = (
                    np.einsum(
                        "psti,ij,pstj->spt",
                        da,
                        precision,
                        db,
                        optimize=feature_count > 32,
                    )
                    / feature_count
                )
                pairs[repeat] += value / 3
                # Reuse fold C's noise estimate for the full State 3 and completion subsets.
                for name, extra in extras.items():
                    extra_centers = []
                    for fold in [a, b]:
                        current = np.full(
                            (len(targets), extra.shape[1], feature_count), np.nan
                        )
                        for target_index, target in enumerate(targets):
                            indices = np.concatenate(
                                [
                                    parts[fold]
                                    for (_, ti, _), parts in zip(groups, partitions)
                                    if ti == target_index
                                ]
                            )
                            z = extra[indices]
                            valid = np.isfinite(z).all(axis=-1)
                            counts = valid.sum(axis=0)
                            sums = np.where(valid[..., None], z, 0).sum(axis=0)
                            np.divide(
                                sums,
                                counts[:, None],
                                out=current[target_index],
                                where=counts[:, None] > 0,
                            )
                        extra_centers.append(current)
                    ea = (
                        extra_centers[0][pair_indices[:, 0]]
                        - extra_centers[0][pair_indices[:, 1]]
                    )
                    eb = (
                        extra_centers[1][pair_indices[:, 0]]
                        - extra_centers[1][pair_indices[:, 1]]
                    )
                    product = (
                        np.einsum(
                            "pti,ij,ptj->pt",
                            ea,
                            precision,
                            eb,
                            optimize=feature_count > 32,
                        )
                        / feature_count
                    )
                    valid = np.isfinite(product)
                    extra_sums[name] += np.where(valid, product, 0)
                    extra_counts[name] += valid
                for view_index, (_, first, last) in enumerate(views):
                    ca = centers[a, :, :, last] - centers[a, :, :, first]
                    cb = centers[b, :, :, last] - centers[b, :, :, first]
                    shared_a, shared_b = ca.mean(axis=1), cb.mean(axis=1)
                    specific_a, specific_b = (
                        ca - shared_a[:, None],
                        cb - shared_b[:, None],
                    )
                    shifts[repeat, :, view_index, :, 0] += np.einsum(
                        "sai,ij,saj->sa", ca, precision, cb, optimize=feature_count > 32
                    ) / (3 * feature_count)
                    shifts[repeat, :, view_index, :, 1] += np.einsum(
                        "sai,ij,saj->sa",
                        specific_a,
                        precision,
                        specific_b,
                        optimize=feature_count > 32,
                    ) / (3 * feature_count)
                    common[repeat, :, view_index] += np.einsum(
                        "si,ij,sj->s",
                        shared_a,
                        precision,
                        shared_b,
                        optimize=feature_count > 32,
                    ) / (3 * feature_count)
    pair_rows, time_rows, endpoint_rows, action_rows = [], [], [], []
    mean_pairs = pairs.mean(axis=0)
    for scope_index, (scope, day) in enumerate(scopes):
        for window_index, window in enumerate(windows):
            for pair_index, (i, j) in enumerate(pair_indices):
                pair_rows.append(
                    dict(
                        Scope=scope,
                        Day=day,
                        **window,
                        Action1=targets[i],
                        Action2=targets[j],
                        Distance=mean_pairs[scope_index, pair_index, window_index],
                    )
                )
            time_rows.append(
                dict(
                    Scope=scope,
                    Day=day,
                    **window,
                    Distance=mean_pairs[scope_index, :, window_index].mean(),
                )
            )
        for view_index, (view, first, last) in enumerate(views):
            start = mean_pairs[scope_index, :, first].mean()
            end = mean_pairs[scope_index, :, last].mean()
            repeat_changes = pairs[:, scope_index, :, last].mean(axis=1) - pairs[
                :, scope_index, :, first
            ].mean(axis=1)
            shift = shifts[:, scope_index, view_index].mean(axis=0)
            endpoint_rows.append(
                dict(
                    Scope=scope,
                    Day=day,
                    View=view,
                    Beginning=start,
                    Endpoint=end,
                    Change=end - start,
                    SplitFractionIncreasing=np.mean(repeat_changes > 0),
                    PairsDecreasing=int(
                        np.sum(
                            mean_pairs[scope_index, :, last]
                            < mean_pairs[scope_index, :, first]
                        )
                    ),
                    SharedChange=common[:, scope_index, view_index].mean(),
                    SpecificChange=shift[:, 1].mean(),
                )
            )
            for action_index, action in enumerate(targets):
                action_rows.append(
                    dict(
                        Scope=scope,
                        Day=day,
                        View=view,
                        Action=action,
                        NetChange=shift[action_index, 0],
                        SpecificChange=shift[action_index, 1],
                    )
                )
    extra_rows = []
    for name, extra in extras.items():
        estimates = np.divide(
            extra_sums[name],
            extra_counts[name],
            out=np.full_like(extra_sums[name], np.nan),
            where=extra_counts[name] > 0,
        )
        for window_index in range(extra.shape[1]):
            for pair_index, (i, j) in enumerate(pair_indices):
                valid_trials = np.isfinite(extra[:, window_index]).all(axis=-1)
                extra_rows.append(
                    dict(
                        Group=name,
                        Window=window_index,
                        Action1=targets[i],
                        Action2=targets[j],
                        Distance=estimates[pair_index, window_index],
                        Products=int(extra_counts[name][pair_index, window_index]),
                        Trials=int(valid_trials.sum()),
                        Targets=int(
                            sum(
                                np.sum(valid_trials & (labels == target)) >= 2
                                for target in targets
                            )
                        ),
                    )
                )
    return dict(
        extras=pd.DataFrame(extra_rows),
        pairs=pd.DataFrame(pair_rows),
        time=pd.DataFrame(time_rows),
        endpoints=pd.DataFrame(endpoint_rows),
        actions=pd.DataFrame(action_rows),
    )


def day_sign_test(values):
    """Two-sided test of equally likely positive/negative recording-day changes."""
    values = np.asarray(values)
    nonzero = values[np.abs(values) > 1e-14]
    n, increases = len(nonzero), int(np.sum(nonzero > 0))
    return dict(
        Days=n,
        Increasing=increases,
        Decreasing=n - increases,
        MedianChange=float(np.median(values)),
        SignP=float(binomtest(increases, n, 0.5).pvalue) if n else 1.0,
    )


def exploratory_day_tests(results, views, windows):
    condition_tests, action_tests = [], []
    endpoints, pairs = results["endpoints"], results["pairs"]
    group_columns = ["Paradigm", "Band", "View"]
    for keys, frame in endpoints[endpoints.Scope.eq("Day")].groupby(group_columns):
        condition_tests.append(
            dict(zip(group_columns, keys), **day_sign_test(frame.Change))
        )
    for view, first, last in views:
        first_id, last_id = windows[first]["Window"], windows[last]["Window"]
        for keys, frame in pairs[pairs.Scope.eq("Day")].groupby(["Paradigm", "Band"]):
            begin = (
                frame[frame.Window.eq(first_id)]
                .set_index(["Day", "Action1", "Action2"])
                .Distance
            )
            end = (
                frame[frame.Window.eq(last_id)]
                .set_index(["Day", "Action1", "Action2"])
                .Distance
            )
            delta = (end - begin).reset_index(name="Change")
            actions = np.unique(delta[["Action1", "Action2"]].to_numpy())
            for action in actions:
                # All pairs involving this action: contribution to its separation.
                selected = delta[delta.Action1.eq(action) | delta.Action2.eq(action)]
                changes = selected.groupby("Day").Change.mean()
                action_tests.append(
                    dict(
                        Paradigm=keys[0],
                        Band=keys[1],
                        View=view,
                        Action=action,
                        **day_sign_test(changes),
                    )
                )
    return pd.DataFrame(condition_tests), pd.DataFrame(action_tests)


# --- 3. Exact day-level statistics and Holm correction ---


def sign_test(values):
    """Ask whether positive and negative recording-day changes are equally likely."""
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-14]
    if len(values) == 0:
        return 1.0

    positive_days = int((values > 0).sum())
    result = binomtest(positive_days, len(values), p=0.5)
    return float(result.pvalue)


def signed_rank_test(values):
    """Exact two-sided signed-rank probability, supporting ties and 39+ days.

    Count possible rank sums by dynamic programming instead of enumerating all
    2**days sign assignments. Doubling ranks makes tied average ranks integers.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-14]
    if not len(values):
        return 1.0
    ranks = np.rint(2 * rankdata(np.abs(values))).astype(int)
    total_rank = int(ranks.sum())
    positive_rank = int(ranks[values > 0].sum())
    observed_imbalance = abs(2 * positive_rank - total_rank)

    # counts[s] stores how many sign assignments give positive-rank sum s.
    counts = [0] * (total_rank + 1)
    counts[0] = 1
    largest_reachable_sum = 0
    for rank in ranks:
        rank = int(rank)
        for position in range(largest_reachable_sum, -1, -1):
            counts[position + rank] += counts[position]
        largest_reachable_sum += rank

    # Count sign assignments at least as imbalanced as the observed result.
    extreme_assignments = 0
    for positive_sum, assignment_count in enumerate(counts):
        null_imbalance = abs(2 * positive_sum - total_rank)
        if null_imbalance >= observed_imbalance:
            extreme_assignments += assignment_count

    possible_assignments = 2 ** len(values)
    return extreme_assignments / possible_assignments


def describe_change(values):
    """Return direction counts, median change, and both day-level p-values."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite recording-day estimates.")
    return dict(
        Days=len(values),
        Increasing=int((values > 1e-14).sum()),
        Decreasing=int((values < -1e-14).sum()),
        MedianChange=float(np.median(values)),
        SignP=sign_test(values),
        SignedRankP=signed_rank_test(values),
    )


def rank_permutation(group_a, group_b):
    """Exact two-sided rank-sum permutation for independent recording dates."""
    group_a = np.asarray(group_a)
    group_b = np.asarray(group_b)
    ranks = rankdata(np.r_[group_a, group_b])
    expected_rank_sum = len(group_a) * ranks.mean()
    observed_difference = abs(ranks[: len(group_a)].sum() - expected_rank_sum)

    extreme_assignments = 0
    total_assignments = 0
    for indices in combinations(range(len(ranks)), len(group_a)):
        total_assignments += 1
        permuted_difference = abs(ranks[list(indices)].sum() - expected_rank_sum)
        if permuted_difference >= observed_difference - 1e-12:
            extreme_assignments += 1

    return float(extreme_assignments / total_assignments)


def holm(pvalues):
    """Adjust one explicitly chosen family of p-values using Holm's method."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    remaining_tests = np.arange(len(pvalues), 0, -1)
    ordered_adjustments = pvalues[order] * remaining_tests
    ordered_adjustments = np.maximum.accumulate(ordered_adjustments)
    adjusted[order] = np.minimum(1, ordered_adjustments)
    return adjusted


def adjust_families(table, p_columns=("P",)):
    """Apply Holm to each family of tests and keep the raw p-values."""
    if table.empty:
        return table
    table = table.copy()
    for _, group in table.groupby("Family"):
        table.loc[group.index, "FamilyTests"] = len(group)
        for column in p_columns:
            table.loc[group.index, column + "Holm"] = holm(group[column].to_numpy())
    return table

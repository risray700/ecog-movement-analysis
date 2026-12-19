"""Track regional patterns over time and test which movements they distinguish."""

import argparse
import hashlib
import json
import shutil
from itertools import combinations, permutations as all_permutations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import regional
from regional import (
    REGION_ORDER as REGIONS,
    cross_product,
    fit_region_precision,
    validate_inputs,
)
from shared import adjust_families, describe_change, signed_rank_test


# --- 1. Settings ---


SOURCE = regional.RESULTS_DIR
OUTPUT = SOURCE / "extensions"
SEED = 20261215
REPEATS = 20
PERMUTATIONS = 49999
BANDS = ["Delta", "Beta", "HG"]


# --- 2. Independent trial splits and permutations ---


def five_parts(groups, seed):
    """Reserve at least two trials for noise and split the rest into four groups per action and day."""
    rng = np.random.default_rng(seed)
    result = []
    for _, _, indices in groups:
        shuffled = rng.permutation(indices)
        noise_count = max(2, len(indices) // 3)
        evaluation = np.array_split(shuffled[noise_count:], 4)
        if any(len(part) == 0 for part in evaluation):
            raise ValueError(
                "Independent geometry needs at least six trials per day/action."
            )
        result.append([*evaluation, shuffled[:noise_count]])
    return result


def noise_precision(vectors, parts, noise_windows, region_indices):
    residuals = []
    for split in parts:
        values = vectors[split[4]][:, noise_windows]
        correction = np.sqrt(len(values) / (len(values) - 1))
        residuals.append(
            ((values - values.mean(axis=0)) * correction).reshape(-1, vectors.shape[-1])
        )
    residuals = np.concatenate(residuals)
    variances = np.mean(residuals**2, axis=0)
    if np.any(variances <= 0) or not np.isfinite(variances).all():
        raise ValueError("Invalid training-noise variance.")
    return [fit_region_precision(residuals, variances, ids) for ids in region_indices]


def four_centers(vectors, groups, parts, day_count, target_count):
    result = np.empty((4, day_count, target_count, vectors.shape[1], vectors.shape[2]))
    for (day, action, _), split in zip(groups, parts):
        for fold in range(4):
            result[fold, day, action] = vectors[split[fold]].mean(axis=0)
    return result


def normalized_ranks(values):
    """Rank the signed crossnobis distances across movement pairs."""
    ranks = rankdata(values, axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(ranks, axis=-1, keepdims=True)
    return np.divide(ranks, norm, out=np.zeros_like(ranks), where=norm > 0)


def label_pair_mappings(target_count):
    """Relabel actions together so pairs that share an action stay linked."""
    pairs = np.array(list(combinations(range(target_count), 2)))
    lookup = np.zeros((target_count, target_count), dtype=int)
    for index, (first, second) in enumerate(pairs):
        lookup[first, second] = lookup[second, first] = index
    labels = np.array(list(all_permutations(range(target_count))))
    return lookup[labels[:, pairs[:, 0]], labels[:, pairs[:, 1]]]


def geometry_condition(
    vectors,
    metadata,
    electrodes,
    windows,
    noise_windows,
    output,
    repeats,
    permutations,
    seed,
):
    labels, days = metadata.Target.to_numpy(), metadata.Day.to_numpy()
    vectors, targets, dates, groups = validate_inputs(vectors, labels, days, electrodes)
    region_indices = [
        np.flatnonzero(electrodes.Region.eq(region)) for region in REGIONS
    ]
    pairs = np.array(list(combinations(range(len(targets)), 2)))
    region_pairs = list(combinations(range(len(REGIONS)), 2))
    ranks = np.empty((2, repeats, len(REGIONS), len(dates), len(windows), len(pairs)))

    with threadpool_limits(limits=1):
        for repeat in range(repeats):
            parts = five_parts(groups, seed + repeat)
            centers = four_centers(vectors, groups, parts, len(dates), len(targets))
            differences = centers[:, :, pairs[:, 0]] - centers[:, :, pairs[:, 1]]
            precisions = noise_precision(vectors, parts, noise_windows, region_indices)
            for region_index, (ids, precision) in enumerate(
                zip(region_indices, precisions)
            ):
                for half, (first, second) in enumerate([(0, 1), (2, 3)]):
                    values = cross_product(
                        differences[first][..., ids],
                        precision,
                        differences[second][..., ids],
                        len(ids),
                    )
                    ranks[half, repeat, region_index] = normalized_ranks(
                        values.swapaxes(-1, -2)
                    )
            if (repeat + 1) % 5 == 0:
                print(
                    f"  independent geometry splits: {repeat + 1}/{repeats}", flush=True
                )

    mappings = label_pair_mappings(len(targets))
    rng = np.random.default_rng(seed + 100000)
    null = np.zeros((permutations, len(region_pairs), len(windows)))
    observed = np.zeros((len(dates), len(region_pairs), len(windows)))
    fixed_windows = np.array([window["Seconds"] >= 0 for window in windows])
    pair_indices = np.arange(len(pairs))
    rows = []
    for day_index, day in enumerate(dates):
        sampled = rng.integers(len(mappings), size=permutations)
        for contrast, (first, second) in enumerate(region_pairs):
            # Average both directions, using separate trials for each side of the comparison.
            product = (
                np.einsum(
                    "rwp,rwq->wpq",
                    ranks[0, :, first, day_index],
                    ranks[1, :, second, day_index],
                )
                + np.einsum(
                    "rwp,rwq->wpq",
                    ranks[1, :, first, day_index],
                    ranks[0, :, second, day_index],
                )
            ) / (2 * repeats)
            value = np.trace(product, axis1=1, axis2=2)
            observed[day_index, contrast] = value
            permuted = product[:, pair_indices[None, :], mappings].sum(axis=-1).T
            null[:, contrast] += permuted[sampled] / len(dates)
            for window_index, window in enumerate(windows):
                rows.append(
                    dict(
                        Day=day,
                        RegionA=REGIONS[first],
                        RegionB=REGIONS[second],
                        Window=window["Window"],
                        Seconds=window["Seconds"],
                        Rho=value[window_index],
                        IndependentTrialGroups=True,
                    )
                )
            rows.append(
                dict(
                    Day=day,
                    RegionA=REGIONS[first],
                    RegionB=REGIONS[second],
                    Window=-1,
                    Seconds=np.nan,
                    Rho=value[fixed_windows].mean(),
                    IndependentTrialGroups=True,
                )
            )
    mean_observed = observed.mean(axis=0)
    test_rows, window_rows = [], []
    task, paradigm = output.parts[-3:-1]
    for contrast, (first, second) in enumerate(region_pairs):
        common = dict(
            RegionA=REGIONS[first],
            RegionB=REGIONS[second],
            Days=len(dates),
            Permutations=permutations,
            Alternative="greater",
            SplitRepeats=repeats,
        )
        day_values = observed[:, contrast, fixed_windows].mean(axis=1)
        value = day_values.mean()
        null_values = null[:, contrast, fixed_windows].mean(axis=1)
        test_rows.append(
            dict(
                common,
                MeanRho=value,
                MedianDayRho=np.median(day_values),
                PositiveDays=int((day_values > 0).sum()),
                P=(1 + np.count_nonzero(null_values >= value - 1e-12))
                / (permutations + 1),
                Family=f"{task}/{paradigm}/geometry-all-region-pairs-bands",
            )
        )
        for window_index, window in enumerate(windows):
            value = mean_observed[contrast, window_index]
            window_rows.append(
                dict(
                    common,
                    **window,
                    MeanRho=value,
                    MedianDayRho=np.median(observed[:, contrast, window_index]),
                    PositiveDays=int((observed[:, contrast, window_index] > 0).sum()),
                    P=(
                        1
                        + np.count_nonzero(
                            null[:, contrast, window_index] >= value - 1e-12
                        )
                    )
                    / (permutations + 1),
                    Family=f"{task}/{paradigm}/geometry-all-region-pairs-bands-windows",
                )
            )
    pd.DataFrame(rows).to_csv(output / "geometry_days.csv", index=False)
    pd.DataFrame(test_rows).to_csv(output / "geometry_tests.csv", index=False)
    pd.DataFrame(window_rows).to_csv(output / "geometry_window_tests.csv", index=False)


def permuted_labels(labels, sessions, count, seed):
    """Shuffle action labels within each session and keep each trial's windows together."""
    rng = np.random.default_rng(seed)
    result = np.tile(labels, (count, 1))
    for session in np.unique(sessions):
        ids = np.flatnonzero(sessions == session)
        order = np.argsort(rng.random((count, len(ids))), axis=1)
        result[:, ids] = labels[ids][order]
    return result


def grasp_identity_condition(
    vectors, metadata, electrodes, windows, noise_windows, output, permutations, seed
):
    """Ask whether true actions predict held-out patterns better than shuffled labels.

    A estimates reference action patterns; C supplies independent noise precision.
    Only B labels are permuted. The positive alternative was chosen because action
    information is a nonnegative population quantity. Days have equal weights.
    This is conditional inference about these recordings, not a new-day test.
    """
    vectors, targets, dates, groups = validate_inputs(
        vectors, metadata.Target.to_numpy(), metadata.Day.to_numpy(), electrodes
    )
    parts = five_parts(groups, seed + 200000)
    indices = [np.flatnonzero(electrodes.Region.eq(region)) for region in REGIONS]
    target_pairs = np.array(list(combinations(range(len(targets)), 2)))
    precisions = noise_precision(vectors, parts, noise_windows, indices)
    target_lookup = {target: i for i, target in enumerate(targets)}
    role_rows, day_rows = [], []
    region_null = np.zeros((permutations, len(REGIONS), len(windows)))
    pair_null = np.zeros((permutations, len(REGIONS), len(target_pairs)))
    region_observed, pair_observed = np.zeros(region_null.shape[1:]), np.zeros(
        pair_null.shape[1:]
    )

    with threadpool_limits(limits=1):
        for day_index, day in enumerate(dates):
            a, b, c = [], [], []
            for (current_day, target_index, _), split in zip(groups, parts):
                if current_day != day_index:
                    continue
                a.append(np.r_[split[0], split[1]])
                b.append(np.r_[split[2], split[3]])
                c.extend(split[4])
            reference = np.stack([vectors[ids].mean(axis=0) for ids in a])
            evaluation_ids = np.concatenate(b)
            true_labels = np.array(
                [target_lookup[t] for t in metadata.iloc[evaluation_ids].Target]
            )
            counts = np.bincount(true_labels, minlength=len(targets))
            sessions = metadata.iloc[evaluation_ids].Session.astype(str).to_numpy()
            shuffled = permuted_labels(
                true_labels, sessions, permutations, seed + day_index + 300000
            )
            if not np.array_equal(
                np.sort(shuffled, axis=1),
                np.tile(np.sort(true_labels), (permutations, 1)),
            ):
                raise AssertionError("Label shuffling changed day/action counts.")
            evaluation = vectors[evaluation_ids]
            all_scores = np.empty(
                (len(evaluation_ids), len(targets), len(REGIONS), len(windows))
            )
            pair_scores = np.empty(
                (len(evaluation_ids), len(REGIONS), len(target_pairs))
            )
            for region_index, (ids, precision) in enumerate(zip(indices, precisions)):
                centered = reference[..., ids] - reference[..., ids].mean(
                    axis=0, keepdims=True
                )
                all_scores[:, :, region_index] = (
                    np.einsum(
                        "awp,pq,twq->taw", centered, precision, evaluation[..., ids]
                    )
                    / len(ids)
                    * (2 / (len(targets) - 1))
                )
                difference = (
                    reference[target_pairs[:, 0]][..., ids]
                    - reference[target_pairs[:, 1]][..., ids]
                )
                pair_scores[:, region_index] = np.einsum(
                    "kwp,pq,twq->tk", difference, precision, evaluation[..., ids]
                ) / (len(ids) * len(windows))
            scores = all_scores / counts[None, :, None, None]
            observed = scores[np.arange(len(evaluation_ids)), true_labels].sum(axis=0)
            region_observed += observed / len(dates)
            weights = (true_labels[:, None] == target_pairs[:, 0]) / counts[
                target_pairs[:, 0]
            ] - (true_labels[:, None] == target_pairs[:, 1]) / counts[
                target_pairs[:, 1]
            ]
            observed_pairs = np.einsum("tk,trk->rk", weights, pair_scores)
            pair_observed += observed_pairs / len(dates)
            np.testing.assert_allclose(
                observed.mean(axis=1), observed_pairs.mean(axis=1), atol=1e-10
            )
            for start in range(0, permutations, 200):
                stop = min(start + 200, permutations)
                assigned = shuffled[start:stop]
                region_null[start:stop] += scores[
                    np.arange(len(evaluation_ids))[None, :], assigned
                ].sum(axis=1) / len(dates)
            # For a two-action test, shuffle just those two labels and leave the others alone.
            for pair_index, (first, second) in enumerate(target_pairs):
                selected = np.flatnonzero(
                    (true_labels == first) | (true_labels == second)
                )
                assigned = permuted_labels(
                    true_labels[selected],
                    sessions[selected],
                    permutations,
                    seed + 400000 + 100 * day_index + pair_index,
                )
                weights = (assigned == first) / counts[first] - (
                    assigned == second
                ) / counts[second]
                pair_null[:, :, pair_index] += (
                    weights @ pair_scores[selected, :, pair_index]
                ) / len(dates)
            for region_index, region in enumerate(REGIONS):
                day_rows.append(
                    dict(
                        Day=day,
                        Region=region,
                        MeanSeparation=observed[region_index].mean(),
                        TrainingTrials=sum(map(len, a)),
                        EvaluationTrials=len(evaluation_ids),
                        NoiseTrials=len(c),
                    )
                )
            for role, ids in [
                ("A_reference", np.concatenate(a)),
                ("B_held_out", evaluation_ids),
                ("C_noise", c),
            ]:
                for index in ids:
                    row = metadata.iloc[index]
                    role_rows.append(
                        dict(
                            Trial=int(row.Trial),
                            Day=day,
                            Session=str(row.Session),
                            Action=int(row.Target),
                            Role=role,
                        )
                    )

    overall_rows, window_rows, pair_rows = [], [], []
    task, paradigm = output.parts[-3:-1]
    for region_index, region in enumerate(REGIONS):
        common = dict(
            Region=region,
            Days=len(dates),
            Permutations=permutations,
            Alternative="greater",
        )
        observed = region_observed[region_index].mean()
        overall_rows.append(
            dict(
                common,
                MeanSeparation=observed,
                P=(
                    1
                    + np.count_nonzero(
                        region_null[:, region_index].mean(axis=1) >= observed - 1e-12
                    )
                )
                / (permutations + 1),
                Family=f"{task}/{paradigm}/identity-all-regions-bands",
            )
        )
        for window_index, window in enumerate(windows):
            observed = region_observed[region_index, window_index]
            window_rows.append(
                dict(
                    common,
                    **window,
                    MeanSeparation=observed,
                    P=(
                        1
                        + np.count_nonzero(
                            region_null[:, region_index, window_index]
                            >= observed - 1e-12
                        )
                    )
                    / (permutations + 1),
                    Family=f"{task}/{paradigm}/identity-all-regions-bands-windows",
                )
            )
        for pair_index, (first, second) in enumerate(target_pairs):
            observed = pair_observed[region_index, pair_index]
            pair_rows.append(
                dict(
                    common,
                    Action1=int(targets[first]),
                    Action2=int(targets[second]),
                    MeanSeparation=observed,
                    P=(
                        1
                        + np.count_nonzero(
                            pair_null[:, region_index, pair_index] >= observed - 1e-12
                        )
                    )
                    / (permutations + 1),
                    Family=f"{task}/{paradigm}/identity-all-region-band-pairs",
                )
            )
    for name, rows in [
        ("grasp_identity_tests", overall_rows),
        ("grasp_identity_window_tests", window_rows),
        ("grasp_pair_identity_tests", pair_rows),
        ("grasp_identity_days", day_rows),
        ("grasp_trial_roles", role_rows),
    ]:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


# --- 3. Compare regional trajectories ---


def read_saved(name):
    tables = []
    for folder in ["object_grasp", "robot_state3"]:
        table = pd.read_csv(SOURCE / folder / f"{name}.csv", dtype={"Day": str})
        tables.append(table[table.Scope.eq("Day") & table.Metric.eq("FullCovariance")])
    return pd.concat(tables, ignore_index=True)


def trajectory_tests():
    """Use each recording day's complete trajectory as one observation."""
    time = read_saved("time")
    time = time[time.Seconds.ge(0)].copy()  # Actual robot endpoint has no fixed time.
    day_rows, window_rows = [], []
    keys = ["Task", "Paradigm", "Band", "Region"]
    for identity, frame in time.groupby(keys):
        common = dict(zip(keys, identity))
        task, paradigm = identity[:2]
        wide = frame.pivot(index="Day", columns="Window", values="Distance")
        seconds = frame.groupby("Window").Seconds.first().reindex(wide.columns)
        if wide.isna().any().any():
            raise ValueError("A day is missing a regional trajectory window.")
        centered_time = seconds.to_numpy() - seconds.mean()
        slopes = wide.to_numpy() @ centered_time / (centered_time @ centered_time)
        mean_changes = (wide.iloc[:, 1:].subtract(wide.iloc[:, 0], axis=0)).mean(axis=1)
        for day, slope, change in zip(wide.index, slopes, mean_changes):
            day_rows.append(
                dict(common, Day=day, LinearSlope=slope, MeanChangeFromStart=change)
            )
        for index, window in enumerate(wide.columns[1:], 1):
            for comparison, reference in [("FromStart", 0), ("Adjacent", index - 1)]:
                difference = wide.iloc[:, index] - wide.iloc[:, reference]
                window_rows.append(
                    dict(
                        common,
                        Window=int(window),
                        Seconds=float(seconds.iloc[index]),
                        ReferenceWindow=int(wide.columns[reference]),
                        Comparison=comparison,
                        Family=f"{task}/{paradigm}/all-region-band-window-changes",
                        **describe_change(difference.to_numpy()),
                    )
                )
    days = pd.DataFrame(day_rows)
    trend_rows, regional_rows = [], []
    for identity, frame in days.groupby(keys):
        common = dict(zip(keys, identity))
        for metric in ["LinearSlope", "MeanChangeFromStart"]:
            trend_rows.append(
                dict(
                    common,
                    Metric=metric,
                    Family=f"{identity[0]}/{identity[1]}/all-region-band-trajectory-summaries",
                    **describe_change(frame[metric].to_numpy()),
                )
            )
    for identity, frame in days.groupby(keys[:3]):
        for metric in ["LinearSlope", "MeanChangeFromStart"]:
            wide = frame.pivot(index="Day", columns="Region", values=metric)
            for first, second in combinations(REGIONS, 2):
                difference = wide[second] - wide[first]
                regional_rows.append(
                    dict(
                        zip(keys[:3], identity),
                        RegionA=first,
                        RegionB=second,
                        Metric=metric,
                        Days=len(wide),
                        MedianA=wide[first].median(),
                        MedianB=wide[second].median(),
                        MedianDifference=difference.median(),
                        P=signed_rank_test(difference.to_numpy()),
                        Family=f"{identity[0]}/{identity[1]}/all-region-pair-band-trajectory-summaries",
                    )
                )
    days.to_csv(OUTPUT / "trajectory_days.csv", index=False)
    adjust_families(pd.DataFrame(trend_rows), ["SignP", "SignedRankP"]).to_csv(
        OUTPUT / "trajectory_tests.csv", index=False
    )
    adjust_families(pd.DataFrame(window_rows), ["SignP", "SignedRankP"]).to_csv(
        OUTPUT / "window_change_tests.csv", index=False
    )
    adjust_families(pd.DataFrame(regional_rows)).to_csv(
        OUTPUT / "regional_trajectory_contrasts.csv", index=False
    )


def load_condition(config, band, electrodes):
    metadata, band_names = regional.read_trial_metadata(config)
    windows, views, noise_windows = regional.window_settings(config["task"])
    vectors = regional.average_electrode_windows(
        config,
        metadata,
        band_names.index(regional.BANDS[band]),
        electrodes.Channel.to_numpy(),
        windows,
    )
    return metadata, vectors, windows, noise_windows


def run_raw_extensions(repeats, permutations, task="all"):
    electrodes = regional.load_electrode_map()
    source_electrodes = pd.read_csv(SOURCE / "electrode_regions.csv")
    pd.testing.assert_frame_equal(electrodes, source_electrodes)
    groups = [
        item
        for item in regional.FILE_CONFIGS
        if task == "all" or item["task"].lower() == task
    ]
    provenance = []
    for config in groups:
        for band in BANDS:
            label = f"{config['task']}/{config['paradigm']}/{band}"
            print(f"{label}: load valid electrode windows", flush=True)
            metadata, vectors, windows, noise_windows = load_condition(
                config, band, electrodes
            )
            provenance.append(
                dict(
                    Condition=label,
                    Trials=len(metadata),
                    Days=metadata.Day.nunique(),
                    WindowVectorSHA256=hashlib.sha256(vectors.tobytes()).hexdigest(),
                )
            )
            folder = OUTPUT / "conditions" / config["task"] / config["paradigm"] / band
            folder.mkdir(parents=True, exist_ok=True)
            geometry_condition(
                vectors,
                metadata,
                electrodes,
                windows,
                noise_windows,
                folder,
                repeats,
                permutations,
                SEED,
            )
            if config["task"] == "Grasp":
                grasp_identity_condition(
                    vectors,
                    metadata,
                    electrodes,
                    windows,
                    noise_windows,
                    folder,
                    permutations,
                    SEED,
                )
            print(f"{label}: finished", flush=True)
    manifest = OUTPUT / "source_hashes.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else []
    updated_conditions = {row["Condition"] for row in provenance}
    provenance = [
        row for row in previous if row["Condition"] not in updated_conditions
    ] + provenance
    manifest.write_text(json.dumps(provenance, indent=2) + "\n")


def consolidate():
    names = [
        "geometry_days",
        "geometry_tests",
        "geometry_window_tests",
        "grasp_identity_tests",
        "grasp_identity_window_tests",
        "grasp_pair_identity_tests",
        "grasp_identity_days",
        "grasp_trial_roles",
    ]
    for name in names:
        chunks = []
        for path in sorted((OUTPUT / "conditions").glob(f"*/*/*/{name}.csv")):
            table = pd.read_csv(path, dtype={"Day": str})
            task, paradigm, band = path.parts[-4:-1]
            for column, value in [
                ("Task", task),
                ("Paradigm", paradigm),
                ("Band", band),
            ]:
                table[column] = value
            chunks.append(table)
        if not chunks:
            continue
        table = pd.concat(chunks, ignore_index=True)
        previous_path = OUTPUT / f"{name}.csv"
        if previous_path.exists():
            previous = pd.read_csv(previous_path, dtype={"Day": str})
            previous = previous[~previous.Task.isin(table.Task.unique())]
            table = pd.concat([previous, table], ignore_index=True)
        if "P" in table:
            table = adjust_families(table)
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    # Drop the temporary per-condition tables after combining them.
    cache = OUTPUT / "conditions"
    if cache.exists():
        shutil.rmtree(cache)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["all", "trajectories", "raw", "report"], default="all"
    )
    parser.add_argument("--task", choices=["all", "grasp", "robot"], default="all")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    args = parser.parse_args(argv)
    if args.repeats < 2 or args.permutations < 999:
        parser.error("Use at least two independent splits and 999 label permutations.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ["all", "trajectories"]:
        trajectory_tests()
    if args.stage in ["all", "raw"]:
        run_raw_extensions(args.repeats, args.permutations, args.task)
        consolidate()
    if args.stage in ["all", "report"]:
        from reporting.regional import build_followup_report

        build_followup_report(SOURCE, OUTPUT)
    methods = dict(
        seed=SEED,
        split_repeats=args.repeats,
        permutations=args.permutations,
        regions=REGIONS,
        bands=BANDS,
        excluded_zero_based_channels=[107, 112, 117],
        geometry="Symmetric independent-trial crossnobis-RDM Spearman correspondence; separate action relabeling per day",
        identity="Fixed independent A/B/C trial split; B labels permuted within day/session, with all windows together",
        identity_scope="Conditional action information in these recordings, not a population-level day or participant claim",
        alternatives="Geometry correspondence and action information: positive, one-sided; temporal changes: two-sided",
        families="All regions/pairs and bands within task/paradigm; overall and window-localization questions are separate families",
        robot_endpoint="Actual endpoint estimated separately; never placed at a fixed elapsed time",
    )
    if args.stage != "report":
        (OUTPUT / "methods.json").write_text(json.dumps(methods, indent=2) + "\n")

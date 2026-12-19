"""Check trial windows, PCA projections, and the saved results."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import pca
import robot_loop as loop
import shared
from shared import ROBOT_CACHE, holm


# --- 1. Global PCA and statistical estimates ---


def verify_methods(*, write_report=True):
    """Check crossnobis on a known outward shift and return to the starting pattern."""
    original = shared.LedoitWolf
    try:
        for features in [32, pca.COMPONENTS]:

            class IdentityNoise:
                def __init__(self, **kwargs):
                    self.precision_ = np.eye(features)

                def fit(self, values):
                    return self

            shared.LedoitWolf = IdentityNoise
            labels = np.repeat(np.arange(3), 12)
            days = np.repeat("Day", len(labels))
            x = np.zeros((len(labels), 3, features))
            x[:, 0, 0] = labels
            x[:, 1, 0] = 2 * labels
            x[:, 1, 1] = 3
            x[:, 2] = x[:, 0]
            windows = [dict(Window=i) for i in range(3)]
            views = [("Out", 0, 1), ("Return", 1, 2), ("Net", 0, 2)]
            result = shared.estimate_condition(
                x, labels, days, windows, views, [0, 2], repeats=2
            )
            endpoints = result["endpoints"].query("Scope == 'Pooled'").set_index("View")
            np.testing.assert_allclose(
                endpoints.loc["Out", ["Beginning", "Endpoint"]].to_numpy(float),
                np.array([2, 8]) / features,
            )
            assert endpoints.loc["Net", "SharedChange"] == 0
            assert endpoints.loc["Net", "SpecificChange"] == 0
            assert endpoints.loc["Out", "SharedChange"] > 0
            np.testing.assert_allclose(
                endpoints.loc["Out", "SharedChange"],
                endpoints.loc["Return", "SharedChange"],
            )
            for name, row in endpoints.iterrows():
                actions = result["actions"].query("Scope == 'Pooled' and View == @name")
                np.testing.assert_allclose(
                    actions.NetChange.mean(), row.SharedChange + row.SpecificChange
                )
    finally:
        shared.LedoitWolf = original
    assert (
        len(pca.CHANNELS) == 253 and not np.isin(pca.BAD_CHANNELS, pca.CHANNELS).any()
    )
    if write_report:
        pca.RESULTS.mkdir(parents=True, exist_ok=True)
        checks = dict(
            known_geometry_32_and_227=True,
            feature_dimension_normalization=True,
            shared_specific_additivity=True,
            endpoint_cancellation=True,
            mapped_253_electrodes_only=True,
        )
        (pca.RESULTS / "validation.json").write_text(
            json.dumps(checks, indent=2) + "\n"
        )
    print(
        "PASS: 32D/227D known geometry, channel exclusions and temporal cancellation.",
        flush=True,
    )
    return endpoints


def verify_results():
    variance = pd.read_csv(pca.RESULTS / "pca_retained_variance.csv")
    assert variance.RetainedVariance.ge(0.99).all()
    for task in pca.PARADIGMS:
        folder = pca.output_folder(task) / "crossnobis"
        endpoints = pd.read_csv(folder / "endpoints.csv", dtype={"Day": str})
        actions = pd.read_csv(folder / "actions.csv", dtype={"Day": str})
        pairs = pd.read_csv(folder / "pairs.csv", dtype={"Day": str})
        time = pd.read_csv(folder / "time.csv", dtype={"Day": str})
        keys = ["Paradigm", "Band", "Scope", "Day", "View"]
        means = actions.groupby(keys, dropna=False).NetChange.mean()
        total = endpoints.set_index(keys).eval("SharedChange + SpecificChange")
        np.testing.assert_allclose(
            means.sort_index(), total.sort_index(), rtol=1e-9, atol=1e-11
        )
        keys = ["Paradigm", "Band", "Scope", "Day", "Window"]
        counts = pairs.groupby(keys, dropna=False).Distance.agg(["size", "mean"])
        assert counts["size"].eq(15 if task == "Grasp" else 21).all()
        np.testing.assert_allclose(
            counts["mean"].sort_index(), time.set_index(keys).Distance.sort_index()
        )
        if task == "Robot":
            primary = endpoints[endpoints.View.eq("Primary35")].sort_values(
                ["Paradigm", "Band", "Scope", "Day"]
            )
            actual = endpoints[endpoints.View.eq("ActualEndpoint")].sort_values(
                ["Paradigm", "Band", "Scope", "Day"]
            )
            np.testing.assert_allclose(primary.Beginning, actual.Beginning)
    print(
        "PASS: retained variance, pair counts, time means, shared/specific totals and Robot beginnings.",
        flush=True,
    )


def verify_prefix_variance():
    rows = []
    for paradigm in pca.PARADIGMS["Robot"]:
        metadata = pca.cohort_metadata("Robot", paradigm, "original")
        for band in pca.BANDS:
            model = np.load(
                pca.RESULTS / "models/Robot" / f"original_{paradigm}_{band}.npz"
            )
            moment = pca.Moments(253)
            for _, block, _ in pca.feature_blocks("Robot", band, metadata):
                moment.update(block[:, :35].reshape(-1, 253))
            covariance = moment.covariance()
            components = model["components"]
            retained = np.trace(components @ covariance @ components.T) / np.trace(
                covariance
            )
            assert retained >= 0.99, (paradigm, band, retained)
            rows.append(
                dict(
                    Task="Robot",
                    Paradigm=paradigm,
                    Band=band,
                    View="First35",
                    RetainedVariance=retained,
                )
            )
    pd.DataFrame(rows).to_csv(pca.RESULTS / "pca_prefix_variance.csv", index=False)
    print(
        f"PASS: all first35 prefixes retain 99%; minimum {min(r['RetainedVariance'] for r in rows):.5%}.",
        flush=True,
    )


def verify_projected_vectors():
    """Check stored windows against the actual saved PCA models and raw inputs."""
    for task, cohort in [
        ("Grasp", "original"),
        ("Robot", "original"),
        ("Grasp", "excluded"),
        ("Grasp", "combined"),
    ]:
        paradigms = pca.PARADIGMS[task] if cohort == "original" else ["Imagined"]
        for paradigm in paradigms:
            folder = pca.output_folder(task, cohort) / "trial_windows" / paradigm
            metadata = pd.read_csv(
                folder / "trial_metadata.csv", dtype={"Day": str, "Session": str}
            )
            selected = np.unique([0, len(metadata) // 2, len(metadata) - 1])
            current = metadata.iloc[selected].reset_index(drop=True)
            for band in pca.BANDS:
                with np.load(
                    pca.RESULTS / "models" / task / f"{cohort}_{paradigm}_{band}.npz"
                ) as model:
                    np.testing.assert_array_equal(model["channels"], pca.CHANNELS)
                    assert model["components"].shape == (227, 253)
                    np.testing.assert_allclose(
                        model["components"] @ model["components"].T,
                        np.eye(227),
                        atol=1e-12,
                    )
                    expected, _ = pca.project_windows(task, band, current, model)
                with np.load(folder / f"{band}.npz") as saved:
                    np.testing.assert_allclose(
                        saved["vectors"][selected], expected, rtol=1e-12, atol=1e-12
                    )
    print(
        "PASS: original, excluded and combined trial windows match their 253-channel PCA models.",
        flush=True,
    )


def verify_pca():
    verify_methods()
    verify_results()
    verify_prefix_variance()
    verify_projected_vectors()
    checks = json.loads((pca.RESULTS / "validation.json").read_text())
    checks.update(
        retained_variance_all_conditions=True,
        first35_variance_at_least_99=True,
        complete_pair_counts_and_decomposition=True,
        projected_windows_match_saved_models=True,
    )
    (pca.RESULTS / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")


# --- 2. Feedback mode splits and comparisons ---


def verify_loop():
    audit = pd.read_csv(
        loop.RESULTS / "trial_audit.csv", dtype={"Day": str, "Session": str}
    )
    assert len(audit) == 6004 and not audit.Trial.duplicated().any()
    assert len(audit[~audit.AnalysisEligible]) == 82
    assert set(audit.loc[~audit.AnalysisEligible, "Day"]) == {
        "20250924",
        "20260709",
        "20260821",
    }
    electrodes = pd.read_csv(loop.RESULTS / "electrode_regions.csv")
    np.testing.assert_array_equal(electrodes.Channel, pca.CHANNELS)
    assert len(electrodes) == 253 and set(electrodes.Channel).isdisjoint(
        [107, 112, 117]
    )
    pairs = pd.read_csv(loop.RESULTS / "balanced_trial_pairs.csv", dtype={"Day": str})
    assert (
        pairs.Day.nunique() == 15
        and not pairs.OpenTrial.duplicated().any()
        and not pairs.ClosedTrial.duplicated().any()
    )
    assert set(pairs.OpenTrial).isdisjoint(pairs.ClosedTrial)
    indexed = audit.set_index("Trial")
    for column, condition in [
        ("OpenTrial", "Imagined_OpenLoop"),
        ("ClosedTrial", "Imagined_ClosedLoop"),
    ]:
        source = indexed.loc[pairs[column]]
        assert source.Condition.eq(condition).all()
        np.testing.assert_array_equal(source.Day, pairs.Day)
        np.testing.assert_array_equal(source.Target, pairs.Target)
    assert pairs.groupby(["Day", "Target"]).size().min() >= 6

    # Check each mode's PCA fit and sample windows against the raw trials.
    retained = pd.read_csv(loop.RESULTS / "pca_retained_variance.csv")
    assert len(retained) == 12 and retained.RetainedVariance.ge(0.99).all()
    for condition in loop.CONDITIONS:
        metadata = loop.condition_metadata(condition)
        counts = metadata.groupby(["Day", "Target"]).size()
        assert counts.min() >= 6
        for band in loop.BANDS:
            with np.load(
                loop.RESULTS / "models/Robot" / f"{condition}_{band}.npz"
            ) as model:
                np.testing.assert_array_equal(model["channels"], pca.CHANNELS)
                np.testing.assert_allclose(
                    model["components"] @ model["components"].T, np.eye(227), atol=1e-10
                )
                with np.load(
                    loop.RESULTS / "windows" / condition / f"{band}.npz"
                ) as saved:
                    raw, projected = saved["physical"], saved["projected"]
                    assert raw.shape == (
                        len(metadata),
                        15,
                        253,
                    ) and projected.shape == (len(metadata), 15, 227)
                    np.testing.assert_array_equal(saved["labels"], metadata.Target)
                    assert np.isfinite(raw).all() and np.isfinite(projected).all()
                    sample = np.array([0, len(metadata) // 2, len(metadata) - 1])
                    np.testing.assert_allclose(
                        projected[sample],
                        (raw[sample] - model["mean"]) @ model["components"].T,
                        atol=1e-11,
                    )
                    source = np.load(
                        ROBOT_CACHE / f"{band}_features.npy", mmap_mode="r"
                    )
                    for i in sample:
                        row = metadata.iloc[i]
                        n = int(row.State3Bins)
                        for window, start, stop in [
                            (0, 0, 10),
                            (5, 25, 35),
                            (6, n - 10, n),
                            (7, 0, n // 8),
                            (14, int(7 * n / 8), n),
                        ]:
                            values = np.asarray(source[int(row.Trial), start:stop])[
                                :, pca.CHANNELS
                            ]
                            np.testing.assert_allclose(
                                raw[i, window],
                                values.mean(axis=0, dtype=float),
                                atol=1e-11,
                            )
            folder = loop.RESULTS / "regional_extensions/Robot" / condition / band
            roles = pd.read_csv(folder / "movement_trial_roles.csv", dtype={"Day": str})
            assert len(roles) == len(metadata) and not roles.Trial.duplicated().any()
            assert roles.groupby(["Day", "Action", "Role"]).size().min() >= 2
            np.testing.assert_array_equal(np.sort(roles.Trial), np.sort(metadata.Trial))
            identity = pd.read_csv(folder / "movement_identity_tests.csv").set_index(
                "Region"
            )
            pair_info = (
                pd.read_csv(folder / "movement_pair_identity_tests.csv")
                .groupby("Region")
                .MeanSeparation.mean()
            )
            np.testing.assert_allclose(
                identity.MeanSeparation.sort_index(), pair_info.sort_index(), atol=1e-10
            )
            windows = pd.read_csv(folder / "movement_identity_window_tests.csv")
            assert set(windows.Window) == set(range(6))

    # Check the common noise control and the families used for Holm correction.
    for band in loop.BANDS:
        folder = loop.RESULTS / "common_noise_regional" / band
        endpoints = pd.read_csv(folder / "endpoints.csv", dtype={"Day": str}).fillna(
            {"Day": ""}
        )
        actions = pd.read_csv(folder / "actions.csv", dtype={"Day": str}).fillna(
            {"Day": ""}
        )
        keys = ["Metric", "Region", "Scope", "Day", "View"]
        net = actions.groupby(keys).NetChange.mean()
        observed = endpoints.set_index(keys)
        np.testing.assert_allclose(
            net.sort_index(),
            (observed.SharedChange + observed.SpecificChange).sort_index(),
            atol=1e-9,
        )
        times = pd.read_csv(folder / "time.csv", dtype={"Day": str}).fillna({"Day": ""})
        for i in range(6):
            view = endpoints[endpoints.View.eq(f"ModeWindow_{i}")].set_index(keys[:-1])
            first = times[times.Window.eq(i)].set_index(keys[:-1]).Distance
            second = times[times.Window.eq(i + 7)].set_index(keys[:-1]).Distance
            np.testing.assert_allclose(
                view.Change.sort_index(), (second - first).sort_index(), atol=1e-10
            )
    for path in (loop.RESULTS / "statistics").glob("*.csv"):
        table = pd.read_csv(path)
        if "Family" not in table:
            continue
        for _, group in table.groupby("Family"):
            assert group.FamilyTests.eq(len(group)).all(), path.name
            for column in ["P", "SignP", "SignedRankP"]:
                if column + "Holm" in group:
                    np.testing.assert_allclose(
                        group[column + "Holm"],
                        holm(group[column]),
                        atol=1e-12,
                        err_msg=path.name,
                    )
    for stage in ["global", "regional"]:
        mode = pd.read_csv(
            loop.RESULTS / "statistics" / f"{stage}_mode_comparisons.csv"
        )
        assert (
            mode.MatchedDays.le(15).all() and mode.GroupA.eq("Imagined_OpenLoop").all()
        )
        within = pd.read_csv(loop.RESULTS / "statistics" / f"{stage}_within.csv")
        one_day = within[within.Condition.eq("Real_ClosedLoop")]
        assert one_day.Days.eq(1).all() and one_day.SignPHolm.eq(1).all()
    methods = json.loads((loop.RESULTS / "methods.json").read_text())
    for path, digest in methods["source_hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    result = dict(
        all_6004_trials_audited=True,
        excluded_only_82_sparse_condition_day_trials=True,
        fifteen_matched_dates_and_equal_action_counts=True,
        separate_227D_models_retain_99_percent=True,
        physical_windows_match_original_raw_features=True,
        PCA_projections_match_saved_models=True,
        no_state4_or_padding=True,
        identity_trials_disjoint_and_all_six_windows_present=True,
        mean_pair_information_equals_overall_information=True,
        shared_plus_specific_equals_net_mode_change=True,
        same_time_mode_separation_matches_common_covariance_estimates=True,
        all_correction_families_recomputed=True,
        real_closed_one_day_never_promoted_to_day_significance=True,
        source_hashes_match=True,
    )
    (loop.RESULTS / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

"""Load precomputed SmoothedNeuralFeatures from MATLAB v7.3 trial files."""

import glob
from pathlib import Path
from warnings import warn

import h5py
import numpy as np


def read_trial(path, *, include_source=False):
    """Read one trial and return features and original bin positions by state."""
    with h5py.File(path, "r") as recording:
        trial = recording["TrialData"]
        feature_data = trial["SmoothedNeuralFeatures"]
        if h5py.check_dtype(ref=feature_data.dtype):
            chunks = [recording[ref][()] for ref in feature_data[()].flat if ref]
        else:
            chunks = [feature_data[()]]
        chunks = [chunk for chunk in chunks if chunk.size]
        if not chunks:
            raise ValueError("No smoothed feature chunks")
        if any(chunk.ndim != 2 for chunk in chunks):
            raise ValueError("Expected two-dimensional feature chunks")

        if chunks[0].shape[0] == 1 and chunks[0].shape[1] > 1:
            samples = np.concatenate(chunks, axis=0).T
        else:
            samples = np.concatenate(chunks, axis=1)

        task_states = trial["TaskState"][()].reshape(-1)
        target_id = int(trial["TargetID"][()].reshape(-1)[0])
        trial_number = None
        if include_source:
            for key in ("TrialNumber", "TrialNum", "TrialIndex"):
                if key in trial:
                    values = trial[key][()].reshape(-1)
                    if (
                        values.size == 1
                        and np.issubdtype(values.dtype, np.number)
                        and np.isfinite(values[0])
                    ):
                        trial_number = int(values[0])
                        break

    if len(task_states) != samples.shape[1]:
        raise ValueError("Expected one TaskState label per feature bin")

    features = {}
    indices = {}
    for state in (1, 2, 3):
        bins = np.flatnonzero(task_states == state)
        if bins.size:
            features[state] = samples[:, bins]
            indices[state] = bins.tolist()
    return features, target_id, indices, trial_number


def load_neural_features(base_dir, day_dirs, *, include_sources=False):
    """Return trial features, target IDs, and original bin indices for each trial.

    Each day directory is searched recursively for ObjectGraspImagined trial
    files. Feature matrices are returned as features by time within each state.
    Heatmaps also request source files and recorded trial numbers.
    """
    all_features = []
    all_targets = []
    all_indices = []
    sources = []

    for day in day_dirs:
        directory = Path(base_dir) / day
        if not directory.is_dir():
            warn(f"Recording directory not found: {directory}", stacklevel=2)
            continue

        for filename in glob.iglob(str(directory / "**" / "*.mat"), recursive=True):
            path = Path(filename)
            if "ObjectGraspImagined" not in str(path.parent):
                continue
            try:
                features, target, indices, trial_number = read_trial(
                    path, include_source=include_sources
                )
            except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
                warn(f"Skipping {path.name}: {error}", stacklevel=2)
                continue
            if features:
                all_features.append(features)
                all_targets.append(target)
                all_indices.append(indices)
                if include_sources:
                    sources.append(dict(source=str(path), native_position=trial_number))

    if include_sources:
        return all_features, all_targets, all_indices, sources
    return all_features, all_targets, all_indices

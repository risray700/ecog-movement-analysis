# Human ECoG analysis showcase

These scripts train movement decoders, plot regional trial responses, and measure how gesture patterns change during a trial.

| Script | What it does |
|---|---|
| [mlp_band_decoding.py](mlp_band_decoding.py) | Trains and compares MLP decoders across frequency bands and paradigms. |
| [mlp_gesture_trajectories.py](mlp_gesture_trajectories.py) | Plots how MLP predictions evolve over a trial. |
| [mahalanobis_heatmaps.py](mahalanobis_heatmaps.py) | Maps gesture distances and tests changes in crossnobis across State 3. |
| [erp_cross_task.py](erp_cross_task.py) | Compares regional ERP responses across paradigms. |
| [erp_region_analysis.py](erp_region_analysis.py) | Plots regional ERP responses for real movements. |

## Run with prepared data

Run these commands from `analyses/showcase/`. Edit the local config to point to your data and maps, then enter your day or session selections. Relative paths are resolved from the working directory. Git ignores the local config.

```bash
python -m pip install h5py numpy scipy pandas matplotlib scikit-learn torch
cp showcase.example.json showcase.local.json
python mlp_band_decoding.py
```

Each script accepts `--config` if you keep your settings elsewhere. The two MLP scripts have separate task sections so they can use different cohorts. In the heatmap settings, put any additional excluded recording days in the task's `excluded_days` list.

## What the input files contain

- **MLP and heatmaps.** [The loader](LoadSmoothNeuralFeatures.py) reads `SmoothedNeuralFeatures`, `TaskState`, and `TargetID` from MATLAB v7.3 trial files under an `ObjectGraspImagined` folder. It returns feature matrices and original bin indices for States 1–3. The decoder and heatmap analyses use the movement period in State 3.
- **Sampling and normalization.** For the 5 Hz feature exports, a bin is 0.2 seconds. The band decoder uses 10-bin windows and the trajectory decoder uses 5-bin windows. Smoothing and any recording baseline normalization are applied upstream. The loader preserves those values. The MLP also fits a feature scaler on the training split.
- **ERP.** The cross-paradigm script reads prepared 25 Hz NPZ files with `X_state1`, `X_state2`, `X_state3`, and `y`. The regional script reads a prepared 5 Hz archive with `all_features` and `all_targets`. Include the session labels in the archives to apply the configured cohort filters. Both ERP scripts use the local electrode maps.

The config shows the expected file layout with placeholder paths. Recordings, maps, and trained models are kept separately.

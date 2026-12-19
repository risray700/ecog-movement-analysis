# Human ECoG analysis showcase

This folder contains the finalized Python versions of the main Object Grasp analyses.

- `mlp_band_decoding.py` — trains and compares MLP models across frequency bands and movement paradigms.
- `mlp_gesture_trajectories.py` — visualizes MLP gesture trajectories and decoder behavior over time.
- `mahalanobis_heatmaps.py` — computes Mahalanobis distance matrices and crossnobis statistics across gestures and states.
- `erp_cross_task.py` — compares ERP activity across regions, tasks, and paradigms.
- `erp_region_analysis.py` — analyzes regional ERP responses for the Real Movement paradigm.

These scripts use local recording paths and prepared `.npz`/`.npy` files. Update the path and file-map settings near the top of each script before running it. The data and trained model outputs are intentionally not included in this repository.

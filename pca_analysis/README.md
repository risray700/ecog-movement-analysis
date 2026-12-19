# ECoG analysis for Object Grasp and Robot 3D Arrow

These are the scripts I used to track how movement patterns change over a trial. The Grasp task has real, imagined, and observed movements. Robot 3D Arrow adds a comparison between open-loop imagery and closed-loop BCI control.

## Try it without recordings

Use Python 3.13. From this folder, run the synthetic demo.

```bash
python -m pip install -r requirements.txt
python run.py demo
```

Three synthetic actions move farther apart while shifting together along a second axis, then return to their starting patterns. The demo feeds those vectors into the crossnobis calculation and checks that the net drift is zero even though the patterns moved in between. It prints the results in the terminal. GitHub Actions runs the same check.

## Run the full analysis

Both tasks start from 25 Hz features for State 3. I exclude three bad electrodes, then fit a separate 227-component PCA for each task, paradigm, and frequency band. The regional analysis uses the electrodes assigned to each region. For Robot, I look at the first 35 bins (1.4 s) and the actual trial ending separately because State 3 can end early.

After installing the dependencies, point the scripts at the prepared data.

```bash
export ECOG_DATA_ROOT=/path/to/local/project
python run.py
```

Point `ECOG_DATA_ROOT` at the project folder with the prepared trial features, Robot metadata, and electrode maps. The paths are listed in [shared.py](shared.py), with Grasp filenames in [pca.py](pca.py) and Robot exports in [regional.py](regional.py). The default input folder is `data/`. Results go to `results/` unless you set `ECOG_RESULTS_ROOT`.

## Where each result comes from

| To find | Start here | CSVs under `results/` |
|---|---|---|
| PCA, gesture separation, and shared change across tasks and bands | [pca.py](pca.py) · `estimate_all` and `run_statistics` | `pca227/statistics/` |
| Separation and shared change within each brain region | [regional.py](regional.py) · `estimate_regions` and `run_statistics` | `pca227/regional/statistics/` |
| Which grasps a region distinguishes, how separation changes across windows, and where regions agree | [regional_followups.py](regional_followups.py) · `grasp_identity_condition`, `geometry_condition`, and `consolidate` | `pca227/regional/extensions/` |
| Open-loop imagery versus closed-loop BCI Fixed | [robot_loop.py](robot_loop.py) · `audit_cohorts`, `estimate_controls`, and `run_statistics` | `robot_loop/statistics/` |

For part of the analysis, run `python run.py pca`, `python run.py regions`, or `python run.py loop`. Run `pca` first since it also makes the core regional tables used by the later steps. Add `--help` after a workflow name to see its stages.

If you want to trace a figure, look in [reporting/](reporting/) for the script with the matching workflow name. It reads the saved tables. For the distance calculation and day-level tests, start in [shared.py](shared.py).

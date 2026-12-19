# ECoG movement analysis

Analysis code for human ECoG recordings from Object Grasp and Robot 3D Arrow. The project looks at how neural activity distinguishes movements and how those patterns change during a trial.

## PCA and movement drift

The [PCA analysis](pca_analysis/README.md) includes movement separation across frequency bands, electrode-region comparisons, and the Robot open-loop versus closed-loop comparison.

## Neural decoding and state analysis

The [showcase analysis scripts](analyses/showcase/README.md) cover MLP gesture decoding, ERP comparisons, Mahalanobis heatmaps, and MLP gesture trajectories.

## Try the PCA demo

Use Python 3.13 from the repository root to see how gesture patterns can move apart mid-trial and then return to their starting positions.

```bash
cd pca_analysis
python -m pip install -r requirements.txt
python run.py demo
```

The full analysis uses prepared recordings and electrode maps stored separately.

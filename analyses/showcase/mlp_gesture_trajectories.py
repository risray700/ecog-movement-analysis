#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# =============================================================================
# Band-Loop Pipeline (Multi-Task, Memory Optimized, Global Weight Scaling)
# =============================================================================

import os
import csv
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')  # saves figures without a display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from torch.utils.data import TensorDataset, DataLoader
import warnings

# Import your custom data loading pipeline directly
from LoadSmoothNeuralFeatures import load_neural_features

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG 
# =============================================================================
BANDS_TO_RUN = [
    'HG', 'Beta', 'Delta',
]

BAND_SLICES = {
    'HG':    slice(1536, None),
    'Delta': slice(256,  512),
    'Theta': slice(512,  768),
    'Mu':    slice(768,  1024),
    'Beta':  slice(1024, 1280),
    'LG':    slice(1280, 1536),
    'All':   slice(None),
}

WINDOW_SIZE   = 5
STRIDE        = 1
HOLDOUT_SIZE  = 0.1
N_FOLDS       = 20
EPOCHS        = 50
BATCH_SIZE    = 32
LEARNING_RATE = 0.0005
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output Parent Directory
OUTPUT_BASE_DIR = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/mlppergesturetrajectories'

# Mapping File Configuration
INDEX_MAP_PATH = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/finalchannel_index_map_11x23.npy'

# Master Task Configuration with explicit paths
TASK_CONFIG = {
    "Real_Movement": {
        "base_dir": "/home/glabubuntu1/Downloads/Rishab Datafebruary20/RealMovementData/ObjectGraspImagined", 
        "day_dirs": [
            "094849", "095517", "100014", "100432", "101019", "101502", 
            "101937", "102420", "102835", "103306", "132908", "133519", 
            "133547", "133911", "134100", "134136", "134224", "134539", 
            "134746", "134938", "135336", "135343", "135704", "135917", 
            "140236", "140740", "140844", "141054", "141724", "141821", 
            "141913", "142537", "142620", "142723", "143343", "143755", 
            "144148", "144620", "144659", "145229", "145635"
        ],
        "save_dir": os.path.join(OUTPUT_BASE_DIR, "MLP_Outputs_RealMovement")
    },
    "Observed": {
        "base_dir": "/home/glabubuntu1/Downloads/Rishab Datafebruary20/Visuallyreacteddata/ObjGrasp_obs/ObjectGraspImagined",
        "day_dirs": ['20251117', '20251217', '20260123'],
        "save_dir": os.path.join(OUTPUT_BASE_DIR, "MLP_Outputs_Observed")
    },
    "Imagined": {
        "base_dir": "/home/glabubuntu1/Downloads/Rishab Datafebruary20/PURELYIMAGINEDgraspdata/ObjectGraspImagined",
        "day_dirs": ['20251112', '20260130', '20260224'],
        "save_dir": os.path.join(OUTPUT_BASE_DIR, "MLP_Outputs_Imagined")
    }
}

# =============================================================================
# Load Channel Map
# =============================================================================
if os.path.exists(INDEX_MAP_PATH):
    channel_index_matrix = np.load(INDEX_MAP_PATH, allow_pickle=True).astype(float)
    if channel_index_matrix.shape == (11, 23):
        channel_index_matrix = channel_index_matrix.T
    if np.nanmin(channel_index_matrix) == 1:
        channel_index_matrix = channel_index_matrix - 1
else:
    raise FileNotFoundError(f"Missing index map file at {INDEX_MAP_PATH}")

# =============================================================================
# CSV helpers
# =============================================================================
def _csv_header(n_folds):
    return (['band']
            + [f'fold_{i+1}_acc' for i in range(n_folds)]
            + ['cv_mean', 'cv_std', 'holdout_acc',
               'classification_report_holdout'])

def init_csv(path, n_folds):
    if not os.path.exists(path):
        with open(path, 'w', newline='') as f:
            csv.writer(f).writerow(_csv_header(n_folds))

def append_csv(path, row_dict, n_folds):
    header = _csv_header(n_folds)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        writer.writerow(row_dict)

# =============================================================================
# Model
# =============================================================================
class MLPClassifierTorch(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128),        nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.layers(x)

# =============================================================================
# Pipeline helpers
# =============================================================================
def create_sliding_window(X, y, window_size, stride=1):
    X_windows, y_windows = [], []
    for i in range(len(X)):
        td = X[i]
        nt = td.shape[0]
        if nt < window_size:
            td = np.pad(td, ((0, window_size - nt), (0, 0)))
            nt = window_size
        for t in range(0, nt - window_size + 1, stride):
            X_windows.append(td[t:t + window_size])
            y_windows.append(y[i])
    if not X_windows:
        return (np.empty((0, window_size, X[0].shape[1]), np.float32),
                np.empty((0,), np.int64))
    return np.asarray(X_windows, np.float32), np.asarray(y_windows, np.int64)

def train_model(X_train, y_train, X_val, y_val, input_size, num_classes):
    model     = MLPClassifierTorch(input_size, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)

    def to_loader(X, y, shuffle):
        ds = TensorDataset(torch.from_numpy(X.astype(np.float32)),
                           torch.from_numpy(y.astype(np.int64)))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=True)
    val_loader   = to_loader(X_val,   y_val,   shuffle=False)

    best_loss, best_state, patience_counter = float('inf'), None, 0

    for _ in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += criterion(model(xb.to(DEVICE)), yb.to(DEVICE)).item()
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss, best_state, patience_counter = val_loss, model.state_dict(), 0
        else:
            patience_counter += 1
            if patience_counter >= 12:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model

def evaluate_trial_level(model, X_trials, y_trials, scaler, stride=1):
    model.eval()
    softmax = nn.Softmax(dim=1)
    y_true, y_pred = [], []
    with torch.no_grad():
        for i in range(len(X_trials)):
            X_win, _ = create_sliding_window(
                X_trials[i:i+1], np.array([y_trials[i]]), WINDOW_SIZE, stride)
            if len(X_win) == 0:
                continue
            X_s = scaler.transform(X_win.reshape(len(X_win), -1)).astype(np.float32)
            probs = softmax(model(torch.from_numpy(X_s).to(DEVICE)))
            y_true.append(y_trials[i])
            y_pred.append(torch.argmax(probs.mean(0)).item())
    return accuracy_score(y_true, y_pred), y_true, y_pred

def collect_positions(model, X_trials, y_trials, scaler, stride=1):
    model.eval()
    pos_results = {}
    with torch.no_grad():
        for i in range(len(X_trials)):
            X_win, _ = create_sliding_window(
                X_trials[i:i+1], np.array([y_trials[i]]), WINDOW_SIZE, stride)
            if len(X_win) == 0:
                continue
            X_s = scaler.transform(X_win.reshape(len(X_win), -1)).astype(np.float32)
            preds = torch.argmax(
                nn.Softmax(dim=1)(model(torch.from_numpy(X_s).to(DEVICE))),
                dim=1).cpu().numpy()
            for pos, pred in enumerate(preds):
                pos_results.setdefault(pos, {'true': [], 'pred': []})
                pos_results[pos]['true'].append(y_trials[i])
                pos_results[pos]['pred'].append(int(pred))
    return pos_results

def summarize_positions_per_class(pos_results, num_classes):
    positions = sorted(pos_results.keys())
    class_accs = {c: [] for c in range(num_classes)}
    
    for p in positions:
        y_true = np.array(pos_results[p]['true'])
        y_pred = np.array(pos_results[p]['pred'])
        
        for c in range(num_classes):
            idx = (y_true == c)
            if np.sum(idx) > 0:
                class_accs[c].append(accuracy_score(y_true[idx], y_pred[idx]))
            else:
                class_accs[c].append(np.nan) 
                
    return positions, class_accs

# =============================================================================
# Heatmap Grid Extraction Helpers
# =============================================================================
def _grid_from_importance(importance_1d, index_map):
    H, W = index_map.shape
    grid = np.full((H, W), np.nan)
    for r in range(H):
        for c in range(W):
            ch_idx = index_map[r, c]
            if not np.isnan(ch_idx) and ch_idx >= 0 and int(ch_idx) < len(importance_1d):
                grid[r, c] = importance_1d[int(ch_idx)]
    return grid

def get_weight_grid(model, index_map, window_size):
    W0    = np.abs(model.layers[0].weight.data.cpu().numpy()) 
    W_abs = W0.reshape(256, window_size, -1).mean(axis=(0, 1))
    return _grid_from_importance(W_abs, index_map)

def get_propagated_grid(model, index_map, window_size):
    W2  = np.abs(model.layers[-1].weight.data.cpu().numpy())   
    h2  = W2.mean(axis=0)                                      
    W1  = np.abs(model.layers[3].weight.data.cpu().numpy())    
    h1  = W1.T @ h2                                            
    W0  = np.abs(model.layers[0].weight.data.cpu().numpy())    
    inp = ((W0.T * h1).T).mean(axis=0)
    ch_imp = inp.reshape(window_size, -1).mean(axis=0)
    return _grid_from_importance(ch_imp, index_map)

# =============================================================================
# Image-saving helpers (Non-heatmaps)
# =============================================================================
def save_window_accuracy(pos_results_cv, pos_results_ho, band, num_classes, out_dir):
    pos_cv, class_accs_cv = summarize_positions_per_class(pos_results_cv, num_classes)
    pos_ho, class_accs_ho = summarize_positions_per_class(pos_results_ho, num_classes)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    cmap = plt.get_cmap('tab10') 

    for c in range(num_classes):
        axes[0].plot(pos_cv, class_accs_cv[c], marker='o', markersize=4, 
                     color=cmap(c), label=f'Gesture {c}')
    axes[0].axhline(y=1 / num_classes, color='gray', linestyle='--', label='Chance')
    axes[0].set(xlabel='Window Position Within Trial', ylabel='Accuracy',
                title=f'[{band}] CV Accuracy per Gesture at Each Window Position')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for c in range(num_classes):
        axes[1].plot(pos_ho, class_accs_ho[c], marker='o', markersize=4, 
                     color=cmap(c), label=f'Gesture {c}')
    axes[1].axhline(y=1 / num_classes, color='gray', linestyle='--', label='Chance')
    axes[1].set(xlabel='Window Position Within Trial', ylabel='Accuracy',
                title=f'[{band}] Holdout Accuracy per Gesture at Each Window Position')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f'{band}_window_accuracy_per_class.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)

def save_confusion(y_true, y_pred, band, split_tag, out_dir):
    cm   = confusion_matrix(y_true, y_pred, normalize='true')
    disp = ConfusionMatrixDisplay(cm, display_labels=np.unique(y_true))
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)
    title_map = {'cv': f'{N_FOLDS}-Fold CV (Aggregated)', 'holdout': 'Holdout Test Set'}
    ax.set_title(f'[{band}] Confusion Matrix — {title_map.get(split_tag, split_tag)}')
    plt.tight_layout()
    path = os.path.join(out_dir, f'{band}_confusion_{split_tag}.png')
    fig.savefig(path, dpi=150); plt.close(fig)

# =============================================================================
# PHASE 1: DATA CRUNCHING, TRAINING & LOCAL PLOTTING
# =============================================================================
heatmaps_store = {} # Dictionary to store all extracted grids for Phase 2

for task_name, config in TASK_CONFIG.items():
    print(f"\n{'='*75}")
    print(f"► PHASE 1: TRAINING MODEL FOR {task_name.upper()}")
    print(f"{'='*75}")
    
    BASE_DIR = config["base_dir"]
    DAY_DIRS = config["day_dirs"]
    SAVE_DIR = config["save_dir"]
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    CSV_PATH = os.path.join(SAVE_DIR, 'band_results.csv')
    init_csv(CSV_PATH, N_FOLDS)
    
    heatmaps_store[task_name] = {}

    print("Loading neural features...")
    try:
        all_features, all_targets, _ = load_neural_features(
            base_dir=BASE_DIR, day_dirs=DAY_DIRS
        )
    except Exception as e:
        print(f"Failed to load data for {task_name}. Skipping. Error: {e}")
        continue
        
    if not all_features:
        print(f"No valid trials found for {task_name}. Skipping.")
        continue

    # =========================================================================
    # BAND LOOP
    # =========================================================================
    for BAND in BANDS_TO_RUN:
        bands_in_run = BAND if isinstance(BAND, list) else [BAND]
        BAND_NAME    = '+'.join(bands_in_run)

        print(f"\n  -> Analysing Band: {BAND_NAME} ...")

        band_trials, y_raw_list = [], []

        for i, trial_feats in enumerate(all_features):
            parts = [trial_feats[s] for s in [3] if s in trial_feats]
            if not parts:
                continue
            trial_concat = np.concatenate(parts, axis=1) 
            band_segments = [trial_concat[BAND_SLICES[b], :] for b in bands_in_run]
            band_data     = np.concatenate(band_segments, axis=0)
            band_trials.append(band_data)
            y_raw_list.append(all_targets[i])

        X_raw        = np.stack(band_trials, axis=2)
        X_transposed = np.transpose(X_raw, (2, 1, 0)).astype(np.float32)

        # Clear raw band arrays
        del band_trials, X_raw
        gc.collect()

        y_raw = np.array(y_raw_list, dtype=np.int64)
        if len(y_raw) > 0 and y_raw.min() == 1:
            y_raw -= 1

        n_trials = X_transposed.shape[0]
        X_flat   = X_transposed.reshape(n_trials, X_transposed.shape[1], -1)
        num_classes = len(np.unique(y_raw))
        
        # Clear transposed matrix
        del X_transposed
        gc.collect()

        # ── Dev / Holdout split ──
        dev_idx, holdout_idx, y_dev, y_holdout = train_test_split(
            np.arange(n_trials), y_raw,
            test_size=HOLDOUT_SIZE, random_state=99, stratify=y_raw
        )
        X_dev, X_holdout = X_flat[dev_idx], X_flat[holdout_idx]
        
        # Clear the flattened matrix
        del X_flat, y_raw
        gc.collect()

        # ── k-Fold Cross-Validation ──
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        fold_accs, y_true_cv, y_pred_cv = [], [], []
        pos_results_cv = {}

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_dev, y_dev)):
            X_fold_tr_all, y_fold_tr_all = X_dev[train_idx], y_dev[train_idx]
            X_fold_test,   y_fold_test   = X_dev[val_idx],   y_dev[val_idx]

            sub_tr, sub_val = train_test_split(
                np.arange(len(X_fold_tr_all)), test_size=0.15,
                stratify=y_fold_tr_all, random_state=42
            )

            X_tw, y_tw = create_sliding_window(X_fold_tr_all[sub_tr], y_fold_tr_all[sub_tr], WINDOW_SIZE, STRIDE)
            X_vw, y_vw = create_sliding_window(X_fold_tr_all[sub_val], y_fold_tr_all[sub_val], WINDOW_SIZE, STRIDE)

            scaler  = StandardScaler()
            X_tw_s  = scaler.fit_transform(X_tw.reshape(len(X_tw), -1))
            X_vw_s  = scaler.transform(X_vw.reshape(len(X_vw), -1))

            model   = train_model(X_tw_s, y_tw, X_vw_s, y_vw, X_tw_s.shape[1], num_classes)
            acc, ytf, ypf = evaluate_trial_level(model, X_fold_test, y_fold_test, scaler, STRIDE)

            fold_pos = collect_positions(model, X_fold_test, y_fold_test, scaler, STRIDE)
            for pos, data in fold_pos.items():
                pos_results_cv.setdefault(pos, {'true': [], 'pred': []})
                pos_results_cv[pos]['true'].extend(data['true'])
                pos_results_cv[pos]['pred'].extend(data['pred'])

            fold_accs.append(acc)
            y_true_cv.extend(ytf)
            y_pred_cv.extend(ypf)
            print(f"     Fold {fold+1} Acc: {acc:.4f}")

            # RAM Clearing per fold
            del X_fold_tr_all, y_fold_tr_all, X_fold_test, y_fold_test
            del X_tw, y_tw, X_vw, y_vw, X_tw_s, X_vw_s, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cv_mean, cv_std = np.mean(fold_accs), np.std(fold_accs)
        print(f"\n     CV Mean: {cv_mean:.4f}  Std: {cv_std:.4f}")

        # ── Final model — full dev set ──
        X_ftw, y_ftw = create_sliding_window(X_dev, y_dev, WINDOW_SIZE, STRIDE)
        final_scaler  = StandardScaler()
        X_ftw_s       = final_scaler.fit_transform(X_ftw.reshape(len(X_ftw), -1))
        final_model   = train_model(X_ftw_s, y_ftw, X_ftw_s, y_ftw, X_ftw_s.shape[1], num_classes)

        holdout_acc, y_true_ho, y_pred_ho = evaluate_trial_level(
            final_model, X_holdout, y_holdout, final_scaler, STRIDE
        )
        report_str = classification_report(y_true_ho, y_pred_ho, digits=3, zero_division=0)
        
        pos_results_ho = collect_positions(final_model, X_holdout, y_holdout, final_scaler, STRIDE)

        # ── EXTRACT HEATMAP GRIDS TO RAM (DO NOT PLOT YET) ──
        w1_grid = get_weight_grid(final_model, channel_index_matrix, WINDOW_SIZE)
        prop_grid = get_propagated_grid(final_model, channel_index_matrix, WINDOW_SIZE)
        
        heatmaps_store[task_name][BAND_NAME] = {
            'w1_grid': w1_grid,
            'prop_grid': prop_grid,
            'save_dir': SAVE_DIR
        }

        # ── Save all local, non-heatmap images ──
        save_window_accuracy(pos_results_cv, pos_results_ho, BAND_NAME, num_classes, SAVE_DIR)
        save_confusion(y_true_cv,  y_pred_cv,  BAND_NAME, 'cv', SAVE_DIR)
        save_confusion(y_true_ho,  y_pred_ho,  BAND_NAME, 'holdout', SAVE_DIR)

        # ── Append row to task-specific CSV ──
        row = {
            'band':        BAND_NAME,
            'cv_mean':     round(cv_mean, 4),
            'cv_std':      round(cv_std, 4),
            'holdout_acc': round(holdout_acc, 4),
            'classification_report_holdout': report_str.replace('\n', ' | '),
        }
        for i, fa in enumerate(fold_accs):
            row[f'fold_{i+1}_acc'] = round(fa, 4)

        append_csv(CSV_PATH, row, N_FOLDS)
        
        # RAM Clearing per band
        del X_dev, X_holdout, y_dev, y_holdout
        del X_ftw, y_ftw, X_ftw_s, final_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Clear task-level loaded features
    del all_features, all_targets
    gc.collect()

# =============================================================================
# PHASE 2: CALCULATING GLOBAL MIN/MAX FOR NORMALIZATION
# =============================================================================
print("\n" + "="*75)
print("► PHASE 2: CALCULATING GLOBAL MIN/MAX FOR NORMALIZATION")
print("="*75)

all_w1_values = []
all_prop_values = []

for task in heatmaps_store:
    for band in heatmaps_store[task]:
        w1_grid = heatmaps_store[task][band]['w1_grid']
        prop_grid = heatmaps_store[task][band]['prop_grid']
        
        # Filter out NaN elements from the padding spaces
        all_w1_values.append(w1_grid[~np.isnan(w1_grid)])
        all_prop_values.append(prop_grid[~np.isnan(prop_grid)])

if all_w1_values and all_prop_values:
    concat_w1 = np.concatenate(all_w1_values)
    global_w1_min = np.min(concat_w1)
    # 99th percentile prevents outlier electrode spikes from washing out the heatmap
    global_w1_max = np.percentile(concat_w1, 99)
    
    concat_prop = np.concatenate(all_prop_values)
    global_prop_min = np.min(concat_prop)
    global_prop_max = np.percentile(concat_prop, 99)
else:
    global_w1_min, global_w1_max = 0.0, 1.0
    global_prop_min, global_prop_max = 0.0, 1.0

print(f"Layer 1 Global Normalization Parameters Found: Min = {global_w1_min:.4f}, Max = {global_w1_max:.4f}")
print(f"Propagated Global Normalization Parameters Found: Min = {global_prop_min:.4f}, Max = {global_prop_max:.4f}")

# =============================================================================
# PHASE 3: GENERATING NORMALIZED HEATMAPS
# =============================================================================
print("\n" + "="*75)
print("► PHASE 3: GENERATING NORMALIZED HEATMAPS")
print("="*75)

# Matplotlib Colormap Configuration
hot_cmap = plt.get_cmap('hot').copy()
hot_cmap.set_bad(color='white')  # Grid padding spaces will be rendered white

for task in heatmaps_store:
    for band in heatmaps_store[task]:
        print(f"  -> Plotting Heatmaps for {task} | {band}")
        data = heatmaps_store[task][band]
        w1_grid_raw = data['w1_grid']
        prop_grid_raw = data['prop_grid']
        save_dir = data['save_dir']
        
        # -----------------------------------------------------------------
        # APPLY MIN-MAX NORMALIZATION
        # -----------------------------------------------------------------
        w1_grid_norm = (w1_grid_raw - global_w1_min) / (global_w1_max - global_w1_min + 1e-8)
        w1_grid = np.clip(w1_grid_norm, 0.0, 1.0)
        
        prop_grid_norm = (prop_grid_raw - global_prop_min) / (global_prop_max - global_prop_min + 1e-8)
        prop_grid = np.clip(prop_grid_norm, 0.0, 1.0)
        
        # --- Plot Layer 1 ---
        fig_w1, ax_w1 = plt.subplots(figsize=(8, 6), facecolor='w')
        im_w1 = ax_w1.imshow(w1_grid, cmap=hot_cmap, interpolation='nearest', vmin=0.0, vmax=1.0)
        cb_w1 = fig_w1.colorbar(im_w1, ax=ax_w1)
        cb_w1.set_label('Normalized Absolute Weight (0-1)', fontsize=10)
        ax_w1.set_title(f'[{band}] Electrode Importance — First Layer Weights\n{task.upper()}')
        ax_w1.set_xlabel('Column'); ax_w1.set_ylabel('Row')
        plt.tight_layout()
        fig_w1.savefig(os.path.join(save_dir, f'{band}_weight_heatmap.png'), dpi=150)
        plt.close(fig_w1)
        
        # --- Plot Propagated ---
        fig_prop, ax_prop = plt.subplots(figsize=(8, 6), facecolor='w')
        im_prop = ax_prop.imshow(prop_grid, cmap=hot_cmap, interpolation='nearest', vmin=0.0, vmax=1.0)
        cb_prop = fig_prop.colorbar(im_prop, ax=ax_prop)
        cb_prop.set_label('Normalized Propagated Importance (0-1)', fontsize=10)
        ax_prop.set_title(f'[{band}] Electrode Importance — Propagated\n{task.upper()}')
        ax_prop.set_xlabel('Column'); ax_prop.set_ylabel('Row')
        plt.tight_layout()
        fig_prop.savefig(os.path.join(save_dir, f'{band}_propagated_heatmap.png'), dpi=150)
        plt.close(fig_prop)
        
        gc.collect()

print("\n✔ Full Execution Complete. Heatmaps are globally min-max scaled to [0, 1].")


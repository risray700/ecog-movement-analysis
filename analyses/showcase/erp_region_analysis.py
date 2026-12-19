# %%
# %%
import os
import gc
import numpy as np
import matplotlib.pyplot as plt

# =========================================================================
# 1. CONFIGURATION & EXACT WORKSPACE PATHS
# =========================================================================
# Path pointing directly to where the cache archive file lives
BASE_DIR = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/RealMovementData/ObjectGraspImagined'
SAVE_DIR = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/RealMovementERPresults'
NPY_PATH = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/structural_map_wide_11x23.npy'
INDEX_MAP_PATH = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/finalchannel_index_map_11x23.npy'

os.makedirs(SAVE_DIR, exist_ok=True)

# Select only these specific sessions out of the consolidated .npz matrix
DAY_DIRS = [
    "094849", "095517", "100014", "100432", "101019", 
    "101502", "101937", "102420", "102835", "103306", 
    "132908", "133519", "133547", "133911", "134100", 
    "134136", "134224", "134539", "134746", "134938", 
    "135336", "135343", "135704", "135917", "140236", 
    "140740", "140844", "141054", "141724", "141821", 
    "141913", "142537", "142620", "142723", "143343", 
    "143755", "144148", "144620", "144659", "145229", 
    "145635"
]

SELECTED_BAND = 'HG'  
STATE_TO_ANALYZE = 3
TARGET_HZ = 5  
CACHE_FILENAME = f"ecog_cache_hz{TARGET_HZ}_state{STATE_TO_ANALYZE}.npz"

BAND_SLICES = {
    'HG':    slice(1536, None),
    'Delta': slice(256, 512),
    'Theta': slice(512, 768),
    'Beta':  slice(1024, 1280),
    'LG':    slice(1280, 1536),
    'All':   slice(None) 
}

# =========================================================================
# 2. DYNAMIC REGION MAP SPECIFICATION
# =========================================================================
structural_matrix = np.load(NPY_PATH, allow_pickle=True)
channel_index_matrix = np.load(INDEX_MAP_PATH, allow_pickle=True)

REGIONS = {}
for r in range(structural_matrix.shape[0]):
    for c in range(structural_matrix.shape[1]):
        region_name = str(structural_matrix[r, c]).strip()
        if region_name in ['', 'None', 'nan', 'Unknown']:
            continue
            
        true_data_ch = int(channel_index_matrix[r, c])
        if region_name not in REGIONS:
            REGIONS[region_name] = []
        REGIONS[region_name].append(true_data_ch)

print("=========================================")
print("  DYNAMICALLY PARSED REGION DICTIONARY   ")
print("=========================================")
for region, chans in REGIONS.items():
    REGIONS[region] = sorted(chans)
    print(f"Region: {region:<10} | Registered Channels: {len(chans)}")
print("=========================================\n")

# =========================================================================
# 3. DIRECTLY LOAD AND FILTER ARCHIVE BY SELECTED DAY_DIRS
# =========================================================================
npz_path = os.path.join(BASE_DIR, CACHE_FILENAME)
print(f"Opening consolidated archive: {npz_path}")

if not os.path.exists(npz_path):
    raise FileNotFoundError(f"Missing expected archive: {npz_path}")

allowed_sessions = set(DAY_DIRS)

with np.load(npz_path, allow_pickle=True) as cached_data:
    all_features = list(cached_data['all_features'])
    loaded_targets = cached_data['all_targets']
    
    # Locate tracking metadata key
    day_key = next((k for k in ['all_days', 'all_sessions', 'all_indices', 'day_labels'] if k in cached_data), None)
    day_tracking = cached_data[day_key] if day_key is not None else None

valid_trials = []
valid_targets = []
band_slice = BAND_SLICES.get(SELECTED_BAND, slice(None))

for i, trial_matrix in enumerate(all_features):
    # Filter by specific sessions
    if day_tracking is not None:
        trial_day = str(day_tracking[i]).strip()
        if trial_day not in allowed_sessions:
            continue
            
    # Slices are performed across frequency axis directly on cached trial matrix
    band_data = trial_matrix[band_slice, :]
    target_id = int(loaded_targets[i])
    if target_id >= 1: 
        valid_trials.append(band_data)
        valid_targets.append(target_id)

del all_features, loaded_targets
gc.collect()

if not valid_trials:
    raise ValueError("No trials matched your selected session lists or targets.")

print(f"Extracted {len(valid_trials)} valid trials matching configuration filters.")

# Determine synchronized axis layout limits
n_times_fixed = min([arr.shape[1] for arr in valid_trials])
num_channels = valid_trials[0].shape[0]

data_3d = np.stack([arr[:, :n_times_fixed] for arr in valid_trials], axis=0)
all_targets = np.array(valid_targets)
unique_targets = np.unique(all_targets)
time_axis = np.arange(n_times_fixed)

print(f"Final 3D Matrix Shape: {data_3d.shape} (Trials, Channels, Time Bins)")

# =========================================================================
# 4. FAST BOOTSTRAP HELPER FUNCTION
# =========================================================================
def run_sound_bootstrap(target_data, channel_indices, n_bootstraps=1000):
    valid_indices = [c for c in channel_indices if c < target_data.shape[1]]
    if not valid_indices:
        return np.zeros(target_data.shape[2]), (np.zeros(target_data.shape[2]), np.zeros(target_data.shape[2]))
        
    regional_features = target_data[:, valid_indices, :]
    trial_by_time = np.mean(regional_features, axis=1) 
    mean_erp = np.mean(trial_by_time, axis=0)
    
    n_epochs = trial_by_time.shape[0]
    if n_epochs < 3: 
        return mean_erp, (mean_erp, mean_erp)
        
    idx = np.random.randint(0, n_epochs, size=(n_bootstraps, n_epochs))
    boot_means = np.mean(trial_by_time[idx, :], axis=1) 
    
    ci_lower = np.percentile(boot_means, 2.5, axis=0)
    ci_upper = np.percentile(boot_means, 97.5, axis=0)
    
    return mean_erp, (ci_lower, ci_upper)



# %%
# %%
# =========================================================================
# SCRIPT 1: 1 SEPARATE FIGURE PER REGION (All Targets Overlaid)
# =========================================================================
colormap = plt.cm.get_cmap('tab10', len(unique_targets))

for r, (region_name, chan_idx) in enumerate(REGIONS.items()):
    valid_chans = [c for c in chan_idx if c < num_channels]
    if not valid_chans:
        continue
        
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='w')
    
    for t_idx, target_val in enumerate(unique_targets):
        trial_mask = (all_targets == target_val)
        if np.sum(trial_mask) < 3:
            continue
            
        target_data = data_3d[trial_mask, :, :]
        mean_erp, ci = run_sound_bootstrap(target_data, valid_chans)
        
        color = colormap(t_idx)
        ax.fill_between(time_axis, ci[0], ci[1], color=color, alpha=0.15, edgecolor='none')
        ax.plot(time_axis, mean_erp, color=color, linewidth=2.5, label=f'Target {target_val}')
        
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_title(f'{region_name} ERP Trajectory Target Comparison | Band: {SELECTED_BAND}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Amplitude', fontsize=12)
    ax.set_xlabel('State 3 Time (Bins)', fontsize=12)
    ax.legend(loc='best')
    
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, f"RegionPlot_{region_name}_{SELECTED_BAND}.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()



# %%
# %%
# =========================================================================
# SCRIPT 2: 1 MASTER WINDOW (6 Region Subplots, Targets Overlaid)
# =========================================================================
fig, axes = plt.subplots(3, 2, figsize=(16, 12), facecolor='w')
fig.suptitle(f'Multi-Region Target Comparison [{SELECTED_BAND} Band]', fontsize=18, fontweight='bold')

colormap = plt.cm.get_cmap('tab10', len(unique_targets))
axes = axes.flatten()

for r, (region_name, chan_idx) in enumerate(REGIONS.items()):
    ax = axes[r]
    valid_chans = [c for c in chan_idx if c < num_channels]
    
    if not valid_chans:
        ax.set_visible(False)
        continue
        
    for t_idx, target_val in enumerate(unique_targets):
        trial_mask = (all_targets == target_val)
        if np.sum(trial_mask) < 3:
            continue
            
        target_data = data_3d[trial_mask, :, :]
        mean_erp, ci = run_sound_bootstrap(target_data, valid_chans)
        
        color = colormap(t_idx)
        ax.fill_between(time_axis, ci[0], ci[1], color=color, alpha=0.15, edgecolor='none')
        ax.plot(time_axis, mean_erp, color=color, linewidth=2, label=f'Target {target_val}')
        
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_title(f'{region_name} ({len(valid_chans)} Channels)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Amplitude')
    
    if r >= 4:
        ax.set_xlabel('State 3 Time (Bins)')
    if r == 0:
        ax.legend(loc='best', fontsize=9)

for extra_idx in range(r + 1, len(axes)):
    axes[extra_idx].set_visible(False)

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
save_path = os.path.join(SAVE_DIR, f"MasterGrid_AllRegions_{SELECTED_BAND}.png")
plt.savefig(save_path, dpi=300)
print(f"Saved: {save_path}")
plt.close()



# %%
# %%
# =========================================================================
# SCRIPT 3: 1 WINDOW PER TARGET (6 Region Subplots)
# =========================================================================
for t_idx, target_val in enumerate(unique_targets):
    trial_mask = (all_targets == target_val)
    if np.sum(trial_mask) < 3:
        continue
        
    target_data = data_3d[trial_mask, :, :]
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), facecolor='w')
    fig.suptitle(f'Target ID {target_val} Analysis [{SELECTED_BAND} Band]', fontsize=18, fontweight='bold')
    axes = axes.flatten()
    
    color = '#1f77b4' 
    
    for r, (region_name, chan_idx) in enumerate(REGIONS.items()):
        ax = axes[r]
        valid_chans = [c for c in chan_idx if c < num_channels]
        
        if not valid_chans:
            ax.set_visible(False)
            continue
            
        mean_erp, ci = run_sound_bootstrap(target_data, valid_chans)
        
        ax.fill_between(time_axis, ci[0], ci[1], color=color, alpha=0.20, edgecolor='none')
        ax.plot(time_axis, mean_erp, color=color, linewidth=2.5, label=f'Target {target_val}')
        
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_title(f'ROI: {region_name} ({len(valid_chans)} Channels)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Amplitude')
        
        if r >= 4:
            ax.set_xlabel('State 3 Time (Bins)')
        ax.legend(loc='best')
        
    for extra_idx in range(r + 1, len(axes)):
        axes[extra_idx].set_visible(False)
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    save_path = os.path.join(SAVE_DIR, f"Target_{target_val}_AllRegions_{SELECTED_BAND}.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()



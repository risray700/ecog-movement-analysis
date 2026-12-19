# /home/glabubuntu1/Downloads/Rishab Datafebruary20/ALLtaskcomparisonERP25rawnonorm # %%
import os
import gc
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# =========================================================================
# 1. CONFIGURATION, MAPPINGS & STATE SELECTOR
# =========================================================================
TASK_CONFIG = {
    "Real_Movement": {
        "npz_path": "/home/glabubuntu1/Downloads/Rishab Datafebruary20/all_bands_25hzRealmovement.npz",
        "day_dirs": ["094849", "095517", "100014", "100432", "101019", "101502", "101937", "102420", "102835", "103306", "132908", "133519", "133547", "133911", "134100", "134136", "134224", "134539", "134746", "134938", "135336", "135343", "135704", "135917", "140236", "140740", "140844", "141054", "141724", "141821", "141913", "142537", "142620", "142723", "143343", "143755", "144148", "144620", "144659", "145229", "145635"]
    },
    "Observed": {
        "npz_path": "/home/glabubuntu1/Downloads/Rishab Datafebruary20/all_bands_25hzObserved.npz",
        "day_dirs": ['133207', '134345', '134905', '135157', '135822', '140316', '140422', '140654', '141149', '141254', '141501', '142133', '142216', '142313', '142940', '143021', '143128', '144213', '145228']
    },
    "Imagined": {
        "npz_path": "/home/glabubuntu1/Downloads/Rishab Datafebruary20/all_bands_25hzImagined.npz",
        "day_dirs": [
        '131841', '132456', '132828', '132857', '133258', '133657',
        '134040', '135012', '135253',
        '140003', '140057', '143511', '144030',
        '144550', '145341', '150104',
        ]
    }
}

BASE_SAVE_DIR = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/ALLtaskcomparisonERP25rawnonorm'
STRUCTURAL_PATH = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/structural_map_wide_11x23.npy'
INDEX_MAP_PATH = '/home/glabubuntu1/Downloads/Rishab Datafebruary20/finalchannel_index_map_11x23.npy'

BANDS_TO_PROCESS = ['HG', "Beta", "Delta"]
GROUP_MAP = {'Delta': 0, 'Theta': 1, 'Mu': 2, 'Beta': 3, 'LG': 4, 'Gamma1': 4, 'HG': 5, 'Gamma2': 5}
task_colors = {'Real_Movement': '#1f77b4', 'Observed': '#ff770f', 'Imagined': '#2ca02c'}

STATES_TO_PLOT = [1, 2, 3] 

# =========================================================================
# 2. DYNAMIC REGION MAP & METADATA SYNC
# =========================================================================
structural_matrix = np.load(STRUCTURAL_PATH, allow_pickle=True)
channel_index_matrix = np.load(INDEX_MAP_PATH, allow_pickle=True)

REGIONS = {}
for r in range(structural_matrix.shape[0]):
    for c in range(structural_matrix.shape[1]):
        region_name = str(structural_matrix[r, c]).strip()
        if region_name in ['', 'None', 'nan', 'Unknown']: continue
        true_data_ch = int(channel_index_matrix[r, c])
        if region_name not in REGIONS: REGIONS[region_name] = []
        REGIONS[region_name].append(true_data_ch)
for region in REGIONS: REGIONS[region] = sorted(REGIONS[region])

state_lengths = {}
for s in STATES_TO_PLOT:
    lengths = []
    state_key = f"X_state{s}"
    for cfg in TASK_CONFIG.values():
        if os.path.exists(cfg['npz_path']):
            with np.load(cfg['npz_path']) as d:
                if state_key in d:
                    lengths.append(d[state_key].shape[3])
    if lengths:
        state_lengths[s] = min(lengths)
    else:
        raise KeyError(f"State key {state_key} not found in target files. Check STATES_TO_PLOT.")

state_transitions = [0]
for s in STATES_TO_PLOT:
    state_transitions.append(state_transitions[-1] + state_lengths[s])

total_times_fixed = state_transitions[-1]
time_axis = np.arange(total_times_fixed)

# =========================================================================
# 3. FAST BOOTSTRAP HELPER
# =========================================================================
def run_sound_bootstrap(target_data, channel_indices, n_bootstraps=1000):
    valid_indices = [c for c in channel_indices if c < target_data.shape[1]]
    n_time_points = target_data.shape[2]  
    if not valid_indices: 
        return np.zeros(n_time_points), (np.zeros(n_time_points), np.zeros(n_time_points))
    
    regional_features = target_data[:, valid_indices, :]
    trial_by_time = np.mean(regional_features, axis=1) 
    mean_erp = np.mean(trial_by_time, axis=0)
    
    n_epochs = trial_by_time.shape[0]
    if n_epochs < 3: 
        return mean_erp, (mean_erp, mean_erp)
    idx = np.random.randint(0, n_epochs, size=(n_bootstraps, n_epochs))
    boot_means = np.mean(trial_by_time[idx, :], axis=1) 
    return mean_erp, (np.percentile(boot_means, 2.5, axis=0), np.percentile(boot_means, 97.5, axis=0))

# =========================================================================
# 4. PLOTTING VISUAL AUXILIARY (STATE INDICATORS & TRANSITIONS)
# =========================================================================
def draw_state_boundaries(ax, transitions, states_list):
    """
    Draws vertical dashed lines indicating transitions between states and 
    places clean labels centered ABOVE each state's signal duration window.
    """
    for i in range(len(states_list)):
        start = transitions[i]
        end = transitions[i+1]
        
        # Adjust positioning specifically for State 3
        if states_list[i] == 3:
            x_pos = start + (end - start) * 0.75 
        else:
            x_pos = start + (end - start) * 0.50
        
        if i > 0:
            ax.axvline(x=start, color='#7f8c8d', linestyle='--', alpha=0.8, linewidth=1.5)
        
        ax.text(x_pos, 1.02, f"State {states_list[i]}", 
                transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=9, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='#bdc3c7', boxstyle='round,pad=0.2'))

# =========================================================================
# 5. MASTER LOOP
# =========================================================================
NORM_MODE = 'none'  

for SELECTED_BAND in BANDS_TO_PROCESS:
    print(f"\n=======================================================")
    print(f"  --- STARTING FULL PIPELINE FOR BAND: [{SELECTED_BAND}] ---")
    print(f"=======================================================")
    
    ERP_SAVE_DIR = os.path.join(BASE_SAVE_DIR, SELECTED_BAND, "ERP_Waveforms")
    GLOBAL_CORR_DIR = os.path.join(BASE_SAVE_DIR, SELECTED_BAND, "Correlation_Analysis_Global")
    TARGET_CORR_DIR = os.path.join(BASE_SAVE_DIR, SELECTED_BAND, "Correlation_Analysis_Per_Target")
    
    os.makedirs(ERP_SAVE_DIR, exist_ok=True)
    os.makedirs(GLOBAL_CORR_DIR, exist_ok=True)
    os.makedirs(TARGET_CORR_DIR, exist_ok=True)
    
    processed_results = {} 
    unique_targets_global = set()
    band_idx = GROUP_MAP.get(SELECTED_BAND)
    
    # --- STREAM PROCESSING ---
    for task_name, task_info in TASK_CONFIG.items():
        print(f"  -> Loading {task_name}...")
        data = np.load(task_info["npz_path"], allow_pickle=True)
        
        day_key = next((k for k in ['all_days', 'all_sessions', 'day_labels', 'sessions'] if k in data), None)
        idx_mask = np.isin([str(d).strip() for d in data[day_key]], task_info["day_dirs"]) if day_key else np.ones(len(data['y']), dtype=bool)
        
        state_arrays = []
        for s in STATES_TO_PLOT:
            s_len = state_lengths[s]
            state_key = f"X_state{s}"
            state_data = data[state_key][idx_mask, band_idx, :, :s_len].astype(np.float32)
            
            if NORM_MODE == 'pre_saved':
                fm_band = data['feat_means'].reshape(-1, 7, 256)[idx_mask, band_idx, :]
                fs_band = data['feat_stds'].reshape(-1, 7, 256)[idx_mask, band_idx, :]
                fs_band[fs_band == 0] = 1.0
                state_data -= fm_band[:, :, None]
                state_data /= fs_band[:, :, None]
            state_arrays.append(state_data)
        
        data_3d_task = np.concatenate(state_arrays, axis=2)
        targets_task = data['y'][idx_mask]
        
        if NORM_MODE == 'state1':
            state1_task = data['X_state1'][idx_mask, band_idx, :, :].astype(np.float32)
            s1_mean = state1_task.mean(axis=2)
            s1_std  = state1_task.std(axis=2)
            s1_std[s1_std == 0] = 1.0
            data_3d_task = (data_3d_task - s1_mean[:, :, None]) / s1_std[:, :, None]
            del state1_task
            
        elif NORM_MODE == 'global_all':
            g_mean = data_3d_task.mean(axis=(0, 2))
            g_std  = data_3d_task.std(axis=(0, 2))
            g_std[g_std == 0] = 1.0
            data_3d_task = (data_3d_task - g_mean[None, :, None]) / g_std[None, :, None]
            
        elif NORM_MODE == 'within_trial_all_states':
            combined_data = np.concatenate([
                data['X_state1'][idx_mask, band_idx, :, :], 
                data['X_state2'][idx_mask, band_idx, :, :], 
                data['X_state3'][idx_mask, band_idx, :, :]
            ], axis=2)
            t_mean = combined_data.mean(axis=2)
            t_std = combined_data.std(axis=2)
            t_std[t_std == 0] = 1.0
            data_3d_task = (data_3d_task - t_mean[:, :, None]) / t_std[:, :, None]
            del combined_data
            
        del data
        gc.collect()
        
        # --- Process ERPs ---
        processed_results[task_name] = {'Grand_Average': {}}
        for target_val in np.unique(targets_task):
            unique_targets_global.add(target_val)
            processed_results[task_name][target_val] = {}
            target_data = data_3d_task[targets_task == target_val]
            
            for reg, chans in REGIONS.items():
                m, ci = run_sound_bootstrap(target_data, chans)
                processed_results[task_name][target_val][reg] = {'mean': m, 'ci_lower': ci[0], 'ci_upper': ci[1]}
        
        # Grand Average Calculations
        for reg, chans in REGIONS.items():
            m, ci = run_sound_bootstrap(data_3d_task, chans)
            processed_results[task_name]['Grand_Average'][reg] = {'mean': m, 'ci_lower': ci[0], 'ci_upper': ci[1]}
            
        del data_3d_task, targets_task
        gc.collect()

    unique_targets_global = sorted(list(unique_targets_global))
    print(f"  -> Signal calculation complete for {SELECTED_BAND}.")

    # =========================================================================
    # 6. GENERATE STANDARDIZED ERP GRID WAVEFORMS (4x2 GRID FOR 7 REGIONS)
    # =========================================================================
    print(f"  -> Processing ERP waveform graphics for {SELECTED_BAND}...")

    for target_val in unique_targets_global:
        display_target = int(target_val) + 1 
        
        fig, axes = plt.subplots(4, 2, figsize=(16, 16), facecolor='w')
        fig.suptitle(f'Target {display_target} Analysis [{SELECTED_BAND} Band]', fontsize=18, fontweight='bold', y=0.98)
        axes = axes.flatten()
        
        for r_idx, (region_name, ch_list) in enumerate(REGIONS.items()):
            ax = axes[r_idx]
            y_min, y_max = np.inf, -np.inf
            has_data = False
            
            for task_name in TASK_CONFIG:
                if task_name not in processed_results or target_val not in processed_results[task_name]:
                    continue
                if region_name not in processed_results[task_name][target_val]:
                    continue
                    
                metrics = processed_results[task_name][target_val][region_name]
                color = task_colors.get(task_name, 'black')
                
                ax.fill_between(time_axis, metrics['ci_lower'], metrics['ci_upper'], color=color, alpha=0.15, edgecolor='none')
                ax.plot(time_axis, metrics['mean'], color=color, linewidth=2, label=task_name)
                
                y_min = min(y_min, np.nanmin(metrics['ci_lower']))
                y_max = max(y_max, np.nanmax(metrics['ci_upper']))
                has_data = True
                
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_title(f'ROI: {region_name} ({len(ch_list)} Channels)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Amplitude')
            
            if has_data and np.isfinite(y_min) and np.isfinite(y_max):
                y_range = y_max - y_min
                if y_range == 0: y_range = 1.0
                padding = y_range * 0.15
                ylim_low, ylim_high = y_min - padding, y_max + padding
                ax.set_ylim([ylim_low, ylim_high])
                draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
            else:
                ax.set_ylim([-2, 2])
                draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
            
            if r_idx >= 5:
                ax.set_xlabel('Concatenated Time (Bins)')
                
        for extra_idx in range(r_idx + 1, len(axes)):
            axes[extra_idx].set_visible(False)
            
        handles, labels = None, None
        for ax in axes:
            h, l = ax.get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break
        if handles:
            fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=len(labels), fontsize=11, frameon=True)
            
        plt.tight_layout(rect=[0, 0.03, 1, 0.93]) 
        plt.savefig(os.path.join(ERP_SAVE_DIR, f"Target_{display_target}_CrossTask_AnatomicalAnalysis_{SELECTED_BAND}.png"), dpi=300)
        plt.close()

    # Grand Average Plots (4x2 Grid)
    fig, axes = plt.subplots(4, 2, figsize=(16, 16), facecolor='w')
    fig.suptitle(f'Cross-Paradigm ERP (All Targets Unionized) [{SELECTED_BAND} Band]', fontsize=18, fontweight='bold', y=0.98)
    axes = axes.flatten()

    for r_idx, (region_name, ch_list) in enumerate(REGIONS.items()):
        ax = axes[r_idx]
        y_min, y_max = np.inf, -np.inf
        has_grand_data = False
        
        for task_name in TASK_CONFIG:
            if task_name not in processed_results or 'Grand_Average' not in processed_results[task_name]:
                continue
            if region_name not in processed_results[task_name]['Grand_Average']:
                continue
                
            metrics = processed_results[task_name]['Grand_Average'][region_name]
            color = task_colors.get(task_name, 'black')
            
            ax.fill_between(time_axis, metrics['ci_lower'], metrics['ci_upper'], color=color, alpha=0.15, edgecolor='none')
            ax.plot(time_axis, metrics['mean'], color=color, linewidth=2, label=task_name)
            
            y_min = min(y_min, np.nanmin(metrics['ci_lower']))
            y_max = max(y_max, np.nanmax(metrics['ci_upper']))
            has_grand_data = True
            
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_title(f'{region_name} ({len(ch_list)} Channels)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Amplitude')
        
        if has_grand_data and np.isfinite(y_min) and np.isfinite(y_max):
            y_range = y_max - y_min
            if y_range == 0: y_range = 1.0
            padding = y_range * 0.15
            ylim_low, ylim_high = y_min - padding, y_max + padding
            ax.set_ylim([ylim_low, ylim_high])
            draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
        else:
            ax.set_ylim([-2, 2])
            draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
        
        if r_idx >= 5:
            ax.set_xlabel('Concatenated Time (Bins)')

    for extra_idx in range(r_idx + 1, len(axes)):
        axes[extra_idx].set_visible(False)

    handles, labels = None, None
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=len(labels), fontsize=11, frameon=True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.savefig(os.path.join(ERP_SAVE_DIR, f"MasterGrid_CrossTask_AnatomicalAnalysis_{SELECTED_BAND}.png"), dpi=300)
    plt.close()

    # =========================================================================
    # 7. HIGH-PRECISION TIME-RESOLVED CORRELATION
    # =========================================================================
    window_size = 7 
    step_size = 7   
    half_win = window_size // 2
    window_centers = np.arange(half_win, len(time_axis) - half_win, step_size)

    print(f"  -> Processing sliding window correlation matrices for {SELECTED_BAND}...")
    task_pairs = [("Real_Movement", "Imagined"), 
                  ("Real_Movement", "Observed"), 
                  ("Observed", "Imagined")]

    for target_val in unique_targets_global:
        display_target = int(target_val) + 1 
        
        fig, axes = plt.subplots(4, 2, figsize=(16, 16), facecolor='w')
        fig.suptitle(f'Target {display_target}: Cross-Paradigm Regional Correlation [{SELECTED_BAND} Band]', fontsize=18, fontweight='bold', y=0.98)
        axes = axes.flatten()
        
        valid_plot = False
        for r_idx, (region_name, ch_list) in enumerate(REGIONS.items()):
            ax = axes[r_idx]
            for (t1, t2) in task_pairs:
                if (t1 not in processed_results) or (t2 not in processed_results): continue
                if (target_val not in processed_results[t1]) or (target_val not in processed_results[t2]): continue
                if (region_name not in processed_results[t1][target_val]) or (region_name not in processed_results[t2][target_val]): continue
                    
                erp_t1 = processed_results[t1][target_val][region_name]['mean']
                erp_t2 = processed_results[t2][target_val][region_name]['mean']
                
                sliding_rho = []
                for center in window_centers:
                    start, end = center - half_win, center + half_win
                    seg1 = erp_t1[start:end]
                    seg2 = erp_t2[start:end]
                    
                    if np.std(seg1) == 0 or np.std(seg2) == 0:
                        rho = 0.0
                    else:
                        rho, _ = stats.pearsonr(seg1, seg2)
                    sliding_rho.append(rho)
                    
                ax.plot(window_centers, sliding_rho, linewidth=2, label=f"{t1} vs {t2}")
                valid_plot = True
                
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.axhline(0, color='black', linestyle='-', alpha=0.8)
            ax.set_title(f'ROI: {region_name}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Pearson Correlation (r)')
            ax.set_ylim([-1.05, 1.05])
            
            draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
            
            if r_idx >= 5:
                ax.set_xlabel('Concatenated Time (Bins)')

        for extra_idx in range(r_idx + 1, len(axes)):
            axes[extra_idx].set_visible(False)

        handles, labels = None, None
        for ax in axes:
            h, l = ax.get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break
        if handles:
            fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=len(labels), fontsize=11, frameon=True)

        plt.tight_layout(rect=[0, 0.03, 1, 0.93])
        if valid_plot:
            plt.savefig(os.path.join(TARGET_CORR_DIR, f"Target_{display_target}_CrossParadigm_Regional_Correlation_{SELECTED_BAND}.png"), dpi=300)
        plt.close()

    # Global Correlation
    fig, ax = plt.subplots(figsize=(12, 7), facecolor='w')
    ax.set_title(f'Global Across-Region Average Cross-Paradigm Correlation [{SELECTED_BAND} Band]', fontsize=14, fontweight='bold')

    for (t1, t2) in task_pairs:
        if (t1 not in processed_results) or (t2 not in processed_results):
            continue
            
        all_regions_t1 = [processed_results[t1]['Grand_Average'][r]['mean'] for r in REGIONS if r in processed_results[t1]['Grand_Average']]
        all_regions_t2 = [processed_results[t2]['Grand_Average'][r]['mean'] for r in REGIONS if r in processed_results[t2]['Grand_Average']]
        
        if not all_regions_t1 or not all_regions_t2: continue
            
        global_erp_t1 = np.mean(all_regions_t1, axis=0)
        global_erp_t2 = np.mean(all_regions_t2, axis=0)
        
        global_sliding_rho = []
        for center in window_centers:
            start, end = center - half_win, center + half_win
            seg1 = global_erp_t1[start:end]
            seg2 = global_erp_t2[start:end]
            
            if np.std(seg1) == 0 or np.std(seg2) == 0:
                rho = 0.0
            else:
                rho, _ = stats.pearsonr(seg1, seg2)
            global_sliding_rho.append(rho)
            
        ax.plot(window_centers, global_sliding_rho, linewidth=2.5, label=f"Global {t1} vs {t2}")

    ax.grid(True, linestyle='--', alpha=0.6)
    ax.axhline(0, color='black', linestyle='-', alpha=0.8)
    ax.set_ylabel('Pearson Correlation (r)')
    ax.set_xlabel('Concatenated Time (Bins)')
    ax.set_ylim([-1.05, 1.05])
    draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)

    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10)
    plt.tight_layout(rect=[0, 0, 0.85, 1]) 
    plt.savefig(os.path.join(GLOBAL_CORR_DIR, f"Global_Averaged_Region_Correlation_Time_{SELECTED_BAND}.png"), dpi=300)
    plt.close()

    # Inter-Regional Covariance
    region_names = list(REGIONS.keys())
    for task_name in TASK_CONFIG:
        if task_name not in processed_results: continue
            
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='w')
        ax.set_title(f'{task_name}: Inter-Regional Covariance Over Time', fontsize=14, fontweight='bold')
        
        for i in range(len(region_names)):
            for j in range(i + 1, len(region_names)):
                r1, r2 = region_names[i], region_names[j]
                if r1 not in processed_results[task_name]['Grand_Average'] or r2 not in processed_results[task_name]['Grand_Average']:
                    continue
                    
                erp_r1 = processed_results[task_name]['Grand_Average'][r1]['mean']
                erp_r2 = processed_results[task_name]['Grand_Average'][r2]['mean']
                
                sliding_rho = []
                for center in window_centers:
                    start, end = center - half_win, center + half_win
                    seg1 = erp_r1[start:end]
                    seg2 = erp_r2[start:end]
                    
                    if np.std(seg1) == 0 or np.std(seg2) == 0:
                        rho = 0.0
                    else:
                        rho, _ = stats.pearsonr(seg1, seg2)
                    sliding_rho.append(rho)
                    
                ax.plot(window_centers, sliding_rho, linewidth=1.8, label=f"{r1} to {r2}")
                
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.axhline(0, color='black', linestyle='-', alpha=0.8)
        ax.set_ylabel('Pearson Correlation (r)')
        ax.set_xlabel('Time (Bins)')
        ax.set_ylim([-1.05, 1.05])
        draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
        
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, ncol=1)
        plt.tight_layout(rect=[0, 0, 0.85, 1]) 
        plt.savefig(os.path.join(GLOBAL_CORR_DIR, f"{task_name}_InterRegional_Covariance_Time_{SELECTED_BAND}.png"), dpi=300)
        plt.close()

    # =========================================================================
    # 8. CROSS-PARADIGM REGIONAL CORRELATION (4x2 GRID)
    # =========================================================================
    print(f"  -> Processing cross-paradigm regional correlation (unionized) for {SELECTED_BAND}...")

    fig, axes = plt.subplots(4, 2, figsize=(16, 16), facecolor='w')
    fig.suptitle(f'Cross-Paradigm Regional Correlation (All Targets Unionized) [{SELECTED_BAND} Band]', fontsize=18, fontweight='bold', y=0.98)
    axes = axes.flatten()

    valid_plot = False

    for r_idx, (region_name, ch_list) in enumerate(REGIONS.items()):
        if r_idx >= len(axes): break  
        ax = axes[r_idx]
        
        for (t1, t2) in task_pairs:
            if (t1 not in processed_results) or (t2 not in processed_results): continue
            if ('Grand_Average' not in processed_results[t1]) or ('Grand_Average' not in processed_results[t2]): continue
            if (region_name not in processed_results[t1]['Grand_Average']) or (region_name not in processed_results[t2]['Grand_Average']): continue
                
            erp_t1 = processed_results[t1]['Grand_Average'][region_name]['mean']
            erp_t2 = processed_results[t2]['Grand_Average'][region_name]['mean']
            
            sliding_rho = []
            for center in window_centers:
                start, end = center - half_win, center + half_win
                seg1 = erp_t1[start:end]
                seg2 = erp_t2[start:end]
                
                if np.std(seg1) == 0 or np.std(seg2) == 0:
                    rho = 0.0
                else:
                    rho, _ = stats.pearsonr(seg1, seg2)
                sliding_rho.append(rho)
                
            ax.plot(window_centers, sliding_rho, linewidth=2, label=f"{t1} vs {t2}")
            valid_plot = True
            
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.axhline(0, color='black', linestyle='-', alpha=0.8)
        ax.set_title(f'ROI: {region_name}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Pearson Correlation (r)')
        ax.set_ylim([-1.05, 1.05])
        draw_state_boundaries(ax, state_transitions, STATES_TO_PLOT)
        
        if r_idx >= 5:
            ax.set_xlabel('Concatenated Time (Bins)')

    for extra_idx in range(len(REGIONS), len(axes)):
        axes[extra_idx].set_visible(False)

    handles, labels = None, None
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=len(labels), fontsize=11, frameon=True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])

    if valid_plot:
        plt.savefig(os.path.join(GLOBAL_CORR_DIR, f"AllRegions_CrossParadigm_Unionized_Correlation_{SELECTED_BAND}.png"), dpi=300)
    plt.close()

    # =========================================================================
    # 9. EXPLICIT MEMORY PURGE
    # =========================================================================
    print(f"  -> Finished processing [{SELECTED_BAND}]. Purging RAM... \n")
    plt.close('all')
    del processed_results
    gc.collect()

print("Execution Complete. All band loops evaluated and plotted successfully.")

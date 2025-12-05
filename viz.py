import torch
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
import textwrap #for patient list handling
from sklearn.metrics import roc_curve, auc # For efficient ROC calculation
from datetime import datetime

def plot_simdist(dl, model, plot_title, plot_config, png_path, device, train_loss_history: list, val_loss_history: list, current_epoch: int):
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    both_not_soz_sims_all = []
    both_soz_sims_all = []
    one_in_one_out_sims_all = []

    for (patient_id,padded_wpt,padded_ch,padded_soz, key_padding_mask) in dl:
        padded_wpt = padded_wpt.to(device, non_blocking=True)
        padded_soz = padded_soz.to(device, non_blocking=True)
        key_padding_mask = key_padding_mask.to(device, non_blocking=True)
        h = model(padded_wpt, mask=None, src_key_padding_mask=key_padding_mask)
        valid_lengths = (~key_padding_mask).sum(dim=1)
        for i, valid_length in enumerate(valid_lengths):
            h_norm = torch.nn.functional.normalize(h[:valid_length, i, :], p=2, dim=1)
            S = h_norm @ h_norm.T
            soz = padded_soz[i, :valid_length]
            both_not_soz = ~soz.unsqueeze(0) & ~soz.unsqueeze(1)
            both_soz = soz.unsqueeze(0) & soz.unsqueeze(1)
            one_in_one_out = (soz.unsqueeze(0) & ~soz.unsqueeze(1)) | (~soz.unsqueeze(0) & soz.unsqueeze(1))
            remove_diag = ~torch.eye(len(soz), dtype=torch.bool, device=both_not_soz.device)
            both_not_soz_sims_all.append(S[both_not_soz & remove_diag].flatten().detach().cpu())
            both_soz_sims_all.append(S[both_soz & remove_diag].flatten().detach().cpu())
            one_in_one_out_sims_all.append(S[one_in_one_out].flatten().detach().cpu())
        del padded_wpt, padded_soz, key_padding_mask, h
        #torch.cuda.empty_cache()

    both_not_soz_sims_all = torch.cat(both_not_soz_sims_all)
    both_soz_sims_all = torch.cat(both_soz_sims_all)
    one_in_one_out_sims_all = torch.cat(one_in_one_out_sims_all)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.histplot(both_not_soz_sims_all, stat="density", label="Both not SOZ", alpha=1, color="k", ax=ax, element="step", fill=True)
    sns.histplot(both_soz_sims_all, stat="density", label="Both SOZ", alpha=0.5, color="tab:blue", ax=ax, element="step", fill=True)
    sns.histplot(one_in_one_out_sims_all, stat="density", label="One in One out", alpha=0.5, color="tab:orange", ax=ax, element="step", fill=True)
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Density")
    ax.legend(title="Pair groups")
    ax.set_title(plot_title)
    ax.set_xlim(0.6, 1.0)

    info_box = fig.text(
        0.02, 0.98, plot_config,
        transform=fig.transFigure, fontsize=9,
        verticalalignment='top', horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=0.4', fc='wheat', alpha=0.4)
    )

    # --- Add Inset Axes for Loss History ---
    # Define position: [left, bottom, width, height] in figure coordinates (0-1)
    # Adjust these values to place it correctly, avoiding overlap
    inset_left = 0.55
    inset_bottom = 0.8
    inset_width = 0.35
    inset_height = 0.18
    ax_inset = fig.add_axes([inset_left, inset_bottom, inset_width, inset_height])

    # Prepare data for inset plot
    epochs_plotted = np.arange(current_epoch + 1)
    train_losses_plotted = train_loss_history[:current_epoch+1]
    val_losses_plotted = val_loss_history[:current_epoch+1]

    # Plot on inset axes
    ax_inset.plot(epochs_plotted, train_losses_plotted, label='Train Loss', color='tab:orange', marker='.', linestyle='-')
    ax_inset.plot(epochs_plotted, val_losses_plotted, label='Val Loss', color='tab:blue', marker='.', linestyle='-')

    # Customize inset axes
    ax_inset.set_title('Loss History', fontsize=9)
    ax_inset.set_xlabel('Epoch', fontsize=8)
    ax_inset.set_ylabel('Avg Loss', fontsize=8)
    ax_inset.tick_params(axis='both', which='major', labelsize=7)
    ax_inset.grid(True, linestyle='--', alpha=0.6)
    # Optionally set y-limits if loss varies a lot, e.g., ax_inset.set_ylim(bottom=0)
    # Add a legend to the inset if space allows
    ax_inset.set_ylim(0.07, 0.09)
    ax_inset.legend(fontsize=7, loc='best') # Might be cluttered

    # Adjust main plot layout to prevent title overlap etc.
    # Increase top margin if needed
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.95, top=0.7) # Increased top margin
    plt.savefig(png_path, bbox_inches='tight') # Use bbox_inches='tight'
    plt.close(fig)


def get_all_scores_and_labels(dl, model, device):
    """
    Iterates over a DataLoader, runs the model, and collects all
    *unpadded* logits and labels.
    """
    model.eval()  # Set model to evaluation mode
    all_scores = []
    all_true_labels = []

    with torch.no_grad():
        for (batch_patient_ids, batch_clips, batch_channel_names, batch_labels, batch_masks) in dl:
            
            # Move data to the correct device
            batch_clips = batch_clips.to(device)
            batch_masks = batch_masks.to(device)
            batch_labels = batch_labels.to(device)

            # Forward pass
            logits = model(batch_clips, batch_masks) # Shape (B, C_max, 1)

            # --- This is the crucial part ---
            # We filter out the padded channels, just like in the loss function
            real_masks = ~batch_masks # Shape (B, C_max)

            # Select only the logits/labels from real channels
            real_logits = logits[real_masks] # Shape (N_real_channels_in_batch, 1)
            real_labels = batch_labels[real_masks] # Shape (N_real_channels_in_batch)
            
            all_scores.append(real_logits)
            all_true_labels.append(real_labels)

    # Concatenate results from all batches and move to CPU
    # .squeeze(-1) converts (N, 1) scores to (N,)
    final_scores = torch.cat(all_scores).squeeze(-1).cpu()
    final_labels = torch.cat(all_true_labels).cpu()
    
    return final_scores, final_labels


def plot_roc(dl, model, plot_title, plot_config, png_path, device, train_loss_history: list, val_loss_history: list, current_epoch: int):
    os.makedirs(os.path.dirname(png_path), exist_ok=True)

    # 1. Get all scores and true labels
    all_scores, all_true_labels = get_all_scores_and_labels(dl, model, device)

    # Ensure we have data to plot
    if all_scores.numel() == 0 or all_true_labels.numel() == 0:
        print(f"Warning: No data to plot ROC for '{plot_title}'. Skipping.")
        return

    # Convert to NumPy for scikit-learn
    y_true_np = all_true_labels.numpy().astype(int)
    y_scores_np = torch.sigmoid(all_scores).numpy()

    # 2. Calculate ROC curve points and AUC using scikit-learn
    # (handles multiple thresholds automatically and efficiently)
    fpr, tpr, thresholds = roc_curve(y_true_np, y_scores_np)
    roc_auc = auc(fpr, tpr)

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(10, 7)) # Main plot axes

    # Plot ROC curve
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Chance (AUC = 0.500)') # Diagonal line
    ax.plot(0, 0, marker='o', markersize=15, color='red', label='Always Predict No SOZ')
    ax.plot(1, 1, marker='o', markersize=15, color='purple', label='Always Predict SOZ')
    
    # Customize main ROC plot
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05]) # Slightly more than 1.0 for better visibility of top curve
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(plot_title)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle='--', alpha=0.7)

    # Configuration Info Box (same as plot_simdist)
    info_box = fig.text(
        0.02, 0.98, plot_config,
        transform=fig.transFigure, fontsize=9,
        verticalalignment='top', horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=0.4', fc='wheat', alpha=0.4)
    )

    # --- Add Inset Axes for Loss History (same as plot_simdist) ---
    inset_left = 0.55 #0.55  # Adjusted for potentially wider ROC plot
    inset_bottom = 0.78 #0.78 # Adjusted to be lower, ROC curve is main focus
    inset_width = 0.35
    inset_height = 0.18 #0.18
    ax_inset = fig.add_axes([inset_left, inset_bottom, inset_width, inset_height])

    epochs_plotted = np.arange(current_epoch + 1)
    train_losses_plotted = train_loss_history[:current_epoch+1]
    val_losses_plotted = val_loss_history[:current_epoch+1]

    ax_inset.plot(epochs_plotted, train_losses_plotted, label='Train Loss', color='tab:orange', marker='.', linestyle='-')
    ax_inset.plot(epochs_plotted, val_losses_plotted, label='Val Loss', color='tab:blue', marker='.', linestyle='-')

    ax_inset.set_title('Loss History', fontsize=9)
    ax_inset.set_xlabel('Epoch', fontsize=8)
    ax_inset.set_ylabel('Avg Loss', fontsize=8)
    ax_inset.tick_params(axis='both', which='major', labelsize=7)
    ax_inset.grid(True, linestyle='--', alpha=0.6)
    # ax_inset.set_ylim(0.07, 0.09) # Adjust based on your typical loss range
    ax_inset.legend(fontsize=7, loc='best')

    # Adjust main plot layout
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.95, top=0.7)

    plt.savefig(png_path, bbox_inches='tight')
    plt.close(fig)

def plot_roc_no_loss(dl, model, plot_title, plot_config, split_set, png_path, device):
    """
    Plots ROC curve with an info box for config and a separate box for the patient split list.
    
    Args:
        split_set (list or set): A collection of patient IDs/Names included in this specific split.
    """
    os.makedirs(os.path.dirname(png_path), exist_ok=True)

    # 1. Get all scores and true labels
    all_scores, all_true_labels = get_all_scores_and_labels(dl, model, device)

    # Ensure we have data to plot
    if all_scores.numel() == 0 or all_true_labels.numel() == 0:
        print(f"Warning: No data to plot ROC for '{plot_title}'. Skipping.")
        return

    # Convert to NumPy for scikit-learn
    y_true_np = all_true_labels.numpy().astype(int)
    y_scores_np = torch.sigmoid(all_scores).numpy()

    # 2. Calculate ROC curve points and AUC
    fpr, tpr, thresholds = roc_curve(y_true_np, y_scores_np)
    roc_auc = auc(fpr, tpr)

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot ROC curve
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Chance (AUC = 0.500)') 
    ax.plot(0, 0, marker='o', markersize=15, color='red', label='Always Predict No SOZ')
    ax.plot(1, 1, marker='o', markersize=15, color='purple', label='Always Predict SOZ')
    
    # Customize main ROC plot
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(plot_title)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle='--', alpha=0.7)

    # --- 1. Configuration Info Box (Top Left) ---
    fig.text(
        0.02, 0.98, plot_config,
        transform=fig.transFigure, fontsize=9,
        verticalalignment='top', horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=0.4', fc='wheat', alpha=0.4)
    )

    # --- 2. Patient Split Info Box (Top Right) ---
    # Format the list of patients into a string
    if isinstance(split_set, (list, set, tuple)):
        sorted_pats = sorted(list(split_set))
        pat_str = ", ".join(str(p) for p in sorted_pats)
    else:
        pat_str = str(split_set)

    # Prepare text with a header
    full_pat_text = f"Patients in Split ({len(split_set)}):\n{pat_str}"
    
    # Wrap text so it doesn't run off the screen (width=50 chars approx)
    wrapped_pat_text = textwrap.fill(full_pat_text, width=50)

    fig.text(
        0.98, 0.98,  # Coordinates (Right, Top)
        wrapped_pat_text,
        transform=fig.transFigure, 
        fontsize=6,  # Small font size as requested
        verticalalignment='top', 
        horizontalalignment='right', # Anchored to the right edge
        bbox=dict(boxstyle='round,pad=0.4', fc='lavender', alpha=0.4) # Lavender color to distinguish from config
    )

    # Save
    plt.savefig(png_path, bbox_inches='tight')
    plt.close(fig)

def plot_per_center_roc(all_probs, all_labels, all_pids, all_channels, title, config, png_path):
    """
    Plots ROC curves using strict MACRO-AVERAGE (Mean ROC) for ALL lines.
    
    Logic:
    1. For every group (Global, CHUL, etc.), identify the list of patients.
    2. Compute an ROC curve for EVERY patient individually.
    3. Vertical Average: Interpolate patient curves to a common grid and average the TPRs.
    """
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    
    centers_list = np.array([pid.split('_')[0] for pid in all_pids])
    unique_centers = np.unique(centers_list)
    colors = {'Global': 'black', 'CHUL': 'blue', 'HUP': 'green', 'EIIMD': 'red', 'FMCRS': 'purple'}
    
    plt.figure(figsize=(10, 8))
    
    # Common X-axis for averaging (Vertical Averaging)
    mean_fpr = np.linspace(0, 1, 100)
    
    # Define groups: Global is just the union of all others
    groups = ['Global'] + sorted(list(unique_centers))
    
    for group in groups:
        # 1. Identify Patients in this Group
        if group == 'Global':
            # Use all patients
            relevant_pids = np.unique(all_pids)
            lw = 3
            ls = '-'
        else:
            # Use patients matching this center
            relevant_pids = np.unique(all_pids[centers_list == group])
            lw = 2
            ls = '--'
        
        if len(relevant_pids) == 0:
            continue
            
        group_tprs = []
        group_aucs = []
        
        # 2. Iterate through EVERY patient in this group
        for pid in relevant_pids:
            # Mask data for this patient
            p_mask = (all_pids == pid)
            sub_probs = all_probs[p_mask]
            sub_labels = all_labels[p_mask]
            sub_chs = all_channels[p_mask]
            
            # Aggregate Clips -> Channels (Mean Aggregation)
            # We must condense time-windows into 1 score per channel
            unique_chs = np.unique(sub_chs)
            ch_scores = []
            ch_truth = []
            
            for ch in unique_chs:
                ch_mask = (sub_chs == ch)
                # Mean probability across time windows
                score = np.mean(sub_probs[ch_mask])
                # Label is constant
                label = sub_labels[ch_mask][0]
                
                ch_scores.append(score)
                ch_truth.append(label)
            
            y_true = np.array(ch_truth).astype(int)
            y_score = np.array(ch_scores)
            
            # Skip if patient has only 1 class (cannot calc ROC)
            if len(np.unique(y_true)) < 2:
                continue
                
            # 3. Calculate Patient ROC
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            
            # 4. Interpolate to common grid
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            
            group_tprs.append(interp_tpr)
            group_aucs.append(roc_auc)

        # 5. Average and Plot
        if len(group_tprs) > 0:
            mean_tpr = np.mean(group_tprs, axis=0)
            mean_tpr[-1] = 1.0
            
            # We calculate the AUC of the Averaged Curve
            mean_auc = auc(mean_fpr, mean_tpr)
            
            c = colors.get(group, 'gray')
            plt.plot(mean_fpr, mean_tpr, color=c, linestyle=ls, linewidth=lw, 
                     label=f'{group} (Mean AUC = {mean_auc:.3f})')
        else:
            print(f"Skipping plot for {group}: No valid patients found (needs both classes per patient).")

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Config Box
    plt.gcf().text(0.02, 0.98, config, fontsize=8, verticalalignment='top', 
                   bbox=dict(boxstyle='round', fc='wheat', alpha=0.3))
    
    plt.savefig(png_path, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {png_path}")

def create_training_card(data_config, model_config, fold_splits=None, save_path="training_card.pdf"):
    """
    Generates a PDF summary card of the training hyperparameters AND patient splits.
    
    Args:
        data_config (dict): Dictionary of data/training params.
        model_config (dict): Dictionary of model architecture params.
        fold_splits (dict): Dictionary with structure:
            {
                0: {'train': [id, ...], 'val': [id, ...], 'test': [id, ...]},
                1: ...
            }
        save_path (str): Path to save the PDF.
    """
    # Robustness: Handle if user passes string as 3rd arg (old signature)
    if isinstance(fold_splits, str):
        save_path = fold_splits
        fold_splits = {}
    if fold_splits is None: fold_splits = {}

    # --- 1. Prepare Left Column (Config) ---
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    config_str = "SOZFORMER TRAINING CARD\n"
    config_str += "=" * 35 + "\n"
    config_str += f"Date: {timestamp}\n"
    config_str += "=" * 35 + "\n\n"
    
    config_str += "--- DATA & OPTIMIZATION ---\n"
    for k, v in data_config.items():
        config_str += f"{k:<20}: {v}\n"
    
    config_str += "\n" + "=" * 35 + "\n\n"
    
    config_str += "--- MODEL ARCHITECTURE ---\n"
    for k, v in model_config.items():
        val_str = str(v)
        if len(val_str) > 30:
            config_str += f"{k}:\n  {val_str}\n"
        else:
            config_str += f"{k:<20}: {val_str}\n"

    # --- 2. Prepare Right Column (Splits) ---
    splits_str = "--- CROSS-VALIDATION SPLITS ---\n"
    
    if not fold_splits:
        splits_str += "\n(No split info provided)"
    else:
        for fold_k, datasets in fold_splits.items():
            splits_str += f"\n{'-'*15} FOLD {fold_k + 1} {'-'*15}\n"
            
            for set_name in ['test', 'val', 'train']:
                pats = datasets.get(set_name, [])
                count = len(pats)
                pats = sorted(pats)
                
                # Header
                splits_str += f"\n> {set_name} Set ({count}):\n"
                
                # Convert list to string
                pat_list_str = ", ".join(pats)
                
                # Wrap text to fit column
                wrapped_pats = textwrap.fill(pat_list_str, width=65)
                splits_str += wrapped_pats + "\n"

    # --- 3. Plotting ---
    # Tall figure layout
    fig = plt.figure(figsize=(16, 24)) 
    
    # Left Box
    fig.text(
        0.05, 0.95, 
        config_str,
        fontsize=12,
        fontfamily='monospace',
        verticalalignment='top',
        horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=1', facecolor='#f0f0f0', edgecolor='black', alpha=1.0)
    )
    
    # Right Box
    fig.text(
        0.52, 0.95, 
        splits_str,
        fontsize=9,
        fontfamily='monospace',
        verticalalignment='top',
        horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=1', facecolor='#fdfdfd', edgecolor='black', alpha=1.0)
    )
    
    plt.axis('off')
    
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Training card generated: {save_path}")

def plot_scoredist(dl, model, plot_title, plot_config, png_path, device, train_loss_history: list, val_loss_history: list, current_epoch: int):
    os.makedirs(os.path.dirname(png_path), exist_ok=True)

    # 1. Get all scores and true labels
    all_scores, all_true_labels = get_all_scores_and_labels(dl, model, device)

    # Ensure we have data to plot
    if all_scores.numel() == 0 or all_true_labels.numel() == 0:
        print(f"Warning: No data to plot score distribution for '{plot_title}'. Skipping.")
        return

    # Convert to NumPy for scikit-learn
    y_true_np = all_true_labels.numpy().astype(int)
    y_scores_np = torch.sigmoid(all_scores).numpy()

    scores_from_soz = np.array([score for score,label in zip(y_scores_np, y_true_np) if label==1])
    scores_from_non_soz = np.array([score for score,label in zip(y_scores_np, y_true_np) if label==0])

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(10, 7))
    if scores_from_soz.size > 0:
        sns.histplot(scores_from_soz, stat="density", label="Ground tr. SOZ", alpha=1, color="tab:blue", ax=ax, element="step", fill=True)
    else:
        print(f"Warning: No SOZ samples to plot scores for in '{plot_title}'.")

    if scores_from_non_soz.size > 0:
        sns.histplot(scores_from_non_soz, stat="density", label="Ground tr. not SOZ", alpha=0.5, color="tab:orange", ax=ax, element="step", fill=True)
    else:
        print(f"Warning: No non-SOZ samples to plot scores for in '{plot_title}'.")
    ax.set_xlabel("Score")
    ax.set_ylabel("Density")
    ax.legend(title="Ground truth labels")
    ax.set_title(plot_title)
    ax.set_xlim(0.0, 1.0)

    info_box = fig.text(
        0.02, 0.98, plot_config,
        transform=fig.transFigure, fontsize=9,
        verticalalignment='top', horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=0.4', fc='wheat', alpha=0.4)
    )

    inset_left = 0.55
    inset_bottom = 0.80
    inset_width = 0.35
    inset_height = 0.15
    ax_inset = fig.add_axes([inset_left, inset_bottom, inset_width, inset_height])

    epochs_plotted = np.arange(current_epoch + 1)
    train_losses_plotted = train_loss_history[:current_epoch+1]
    val_losses_plotted = val_loss_history[:current_epoch+1]

    ax_inset.plot(epochs_plotted, train_losses_plotted, label='Train Loss', color='tab:orange', marker='.', linestyle='-')
    ax_inset.plot(epochs_plotted, val_losses_plotted, label='Val Loss', color='tab:blue', marker='.', linestyle='-')

    ax_inset.set_title('Loss History', fontsize=9)
    ax_inset.set_xlabel('Epoch', fontsize=8)
    ax_inset.set_ylabel('Avg Loss', fontsize=8)
    ax_inset.tick_params(axis='both', which='major', labelsize=7)
    ax_inset.grid(True, linestyle='--', alpha=0.6)
    ax_inset.legend(fontsize=7, loc='best')

    # Adjust main plot layout
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.95, top=0.7) # Ensure top is adjusted for info box
    plt.savefig(png_path, bbox_inches='tight')
    plt.close(fig)

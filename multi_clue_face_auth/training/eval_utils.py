"""
Evaluation helpers: evaluate_full_metrics, eval_branch_from_multi_loader.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from multi_clue_face_auth.utils.metrics import (
    accuracy_from_logits,
    binary_auc_from_logits,
    precision_recall_f1_from_logits,
)


@torch.no_grad()
def evaluate_full_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    is_multi_input: bool = False,
    fusion_freq_from_spatial: bool = False,
) -> Tuple[float, float, float, float, float, float]:
    """Full metrics: acc, precision, recall, f1, loss, auc."""
    model.eval()
    all_logits, all_labels = [], []
    loss_sum, n_samples = 0.0, 0
    for batch in loader:
        if is_multi_input:
            x_s, x_f, y = batch
            x_s = x_s.to(device, non_blocking=True)
            if fusion_freq_from_spatial:
                x_f = x_s
            else:
                x_f = x_f.to(device, non_blocking=True)
            logits = model(x_s, x_f)
        else:
            x, y = batch[0], batch[1]
            x = x.to(device, non_blocking=True)
            logits = model(x)
        y = y.to(device, non_blocking=True)
        loss = criterion(logits, y)
        n = batch[0].size(0)
        loss_sum += loss.item() * n
        n_samples += n
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    acc = accuracy_from_logits(logits_np, labels_np)
    prec, rec, f1 = precision_recall_f1_from_logits(logits_np, labels_np)
    avg_loss = loss_sum / max(1, n_samples)
    auc = binary_auc_from_logits(logits_np, labels_np) or 0.0
    return acc, prec, rec, f1, avg_loss, auc


@torch.no_grad()
def eval_branch_from_multi_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    use_spatial: bool,
    freq_from_spatial: bool = False,
) -> Tuple[float, float, float, float, float, float]:
    """Evaluate one branch using tensors from the multi-branch loader."""
    model.eval()
    all_logits, all_labels = [], []
    loss_sum, n_samples = 0.0, 0
    for batch in loader:
        x_s, x_f, y = batch
        if use_spatial:
            x = x_s.to(device, non_blocking=True)
        elif freq_from_spatial:
            x = x_s.to(device, non_blocking=True)
        else:
            x = x_f.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        n = x.size(0)
        loss_sum += loss.item() * n
        n_samples += n
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    acc = accuracy_from_logits(logits_np, labels_np)
    prec, rec, f1 = precision_recall_f1_from_logits(logits_np, labels_np)
    avg_loss = loss_sum / max(1, n_samples)
    auc = binary_auc_from_logits(logits_np, labels_np) or 0.0
    return acc, prec, rec, f1, avg_loss, auc

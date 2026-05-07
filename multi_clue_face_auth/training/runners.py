"""
Training loops: run_spatial_only, run_freq_only, run_multi_three_branches.
"""
from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from multi_clue_face_auth.data.dataloaders import (
    build_dataloaders_freq_only,
    build_dataloaders_image,
    build_dataloaders_multi,
    class_weights_1to1,
    class_weights_from_dataset,
    get_frames_root,
    get_freq_backbone,
    get_fad_xception_pretrained_path,
    get_freq_in_channels,
    get_freq_mode,
    get_freq_pretrained,
    get_lfs_params,
    uses_f3_fad,
    get_effective_fad_grid_size,
)
from multi_clue_face_auth.models.classifiers import FreqClassifier, SpatialClassifier, create_spatial_model
from multi_clue_face_auth.models.fusion_net import AttentionFusionHead, FusionBridge
from multi_clue_face_auth.training.eval_utils import evaluate_full_metrics, eval_branch_from_multi_loader
from multi_clue_face_auth.utils.config import ensure_dir, resolve_train_ckpt_dir
from multi_clue_face_auth.utils.metrics import Meter, print_metrics_table


def _make_grad_scaler(enabled: bool):
    """
    Support multiple PyTorch versions:
    - New: torch.amp.GradScaler("cuda", ...)
    - Old: torch.cuda.amp.GradScaler(...)
    """
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_cuda(enabled: bool):
    """Autocast compatible across versions; returns nullcontext when disabled."""
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda")
    return torch.cuda.amp.autocast()


def _resolve_init_ckpt_path(cfg: Dict[str, Any], key: str) -> str | None:
    """
    Resolve train.<key>. If the path contains literal {fake_technique}, substitute current data.fake_technique
    (including CLI --fake-technique) so weights can stay aligned per manipulation.
    """
    train = cfg.get("train") or {}
    raw = train.get(key)
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if "{fake_technique}" in s:
        ft = (cfg.get("data") or {}).get("fake_technique")
        if not ft or not str(ft).strip():
            raise ValueError(
                f"{key} contains {{fake_technique}} but data.fake_technique is unset "
                "(set it in YAML or via --fake-technique)"
            )
        s = s.format(fake_technique=str(ft).strip())
    return s


def _resolve_freq_init_ckpt_path(cfg: Dict[str, Any]) -> str | None:
    return _resolve_init_ckpt_path(cfg, "freq_init_ckpt")


def _resolve_spatial_init_ckpt_path(cfg: Dict[str, Any]) -> str | None:
    return _resolve_init_ckpt_path(cfg, "spatial_init_ckpt")


def _load_freq_ckpt_into_model(freq_model: nn.Module, ckpt_path: str | Path, device: torch.device) -> None:
    """Load frequency-only checkpoint (freq_best.pt) into the frequency branch. Supports keys model / freq.
    Skips shape-mismatched tensors (e.g. FAD buffers tied to image size); loads compatible layers only.
    """
    path = Path(ckpt_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        raise FileNotFoundError(f"train.freq_init_ckpt not found: {path.resolve()}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model") or ckpt.get("freq")
    if state is None:
        raise ValueError(f"checkpoint has no 'model' or 'freq' key: {path.resolve()}")
    # Drop tensors whose shapes differ (FAD _D/_DT/filters depend on spatial size)
    model_state = freq_model.state_dict()
    filtered, skipped_shape = {}, []
    for k, v in state.items():
        if k in model_state and model_state[k].shape != v.shape:
            skipped_shape.append(k)
        else:
            filtered[k] = v
    if skipped_shape:
        print(f"  [freq_init] skipped {len(skipped_shape)} shape-mismatch keys (e.g. FAD buffers), re-init those")
    missing, unexpected = freq_model.load_state_dict(filtered, strict=False)
    print(f"[multi] frequency branch initialized from single-branch checkpoint: {path.resolve()}")
    if missing:
        print(f"  [freq_init] missing keys not loaded: {len(missing)} — sample: {list(missing)[:5]}")
    if unexpected:
        print(f"  [freq_init] unused keys in ckpt: {len(unexpected)} — sample: {list(unexpected)[:5]}")


def _remap_spatial_keys(state: dict, model: nn.Module) -> dict:
    """
    Single-branch create_spatial_model() saves keys 'features.*' / 'classifier.*';
    SpatialClassifier expects 'feat.backbone.features.*' / 'head.1.*'.
    Remap automatically when names differ.
    """
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    if model_keys & ckpt_keys:
        return state  # already aligned
    remapped: dict = {}
    for k, v in state.items():
        if k.startswith("classifier.1."):
            remapped[k.replace("classifier.1.", "head.1.")] = v
        elif k.startswith("classifier."):
            pass  # e.g. classifier.0 Dropout
        else:
            remapped[f"feat.backbone.{k}"] = v
    if model_keys & set(remapped.keys()):
        return remapped
    remapped2: dict = {}
    for k, v in state.items():
        if k.startswith("classifier.1."):
            remapped2[k.replace("classifier.1.", "head.1.")] = v
        elif not k.startswith("classifier."):
            remapped2[f"feat.{k}"] = v
    if model_keys & set(remapped2.keys()):
        return remapped2
    return state


def _load_spatial_ckpt_into_model(spatial_model: nn.Module, ckpt_path: str | Path, device: torch.device) -> None:
    """
    Load spatial checkpoint (spatial_*_best.pt or multi_three_branches_best.pt) into the spatial branch.
    Supports keys model_state / model / spatial; remaps single- vs multi-branch naming.
    """
    path = Path(ckpt_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        raise FileNotFoundError(f"train.spatial_init_ckpt not found: {path.resolve()}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model_state") or ckpt.get("model") or ckpt.get("spatial")
    if state is None:
        raise ValueError(f"checkpoint has no 'model_state'/'model'/'spatial' key: {path.resolve()}")
    state = _remap_spatial_keys(state, spatial_model)
    missing, unexpected = spatial_model.load_state_dict(state, strict=False)
    print(f"[multi] spatial branch initialized from checkpoint: {path.resolve()}")
    if missing:
        print(f"  [spatial_init] missing keys not loaded: {len(missing)} — sample: {list(missing)[:5]}")
    if unexpected:
        print(f"  [spatial_init] unused keys in ckpt: {len(unexpected)} — sample: {list(unexpected)[:5]}")


def run_spatial_only(cfg: Dict) -> None:
    train_loader, val_loader = build_dataloaders_image(cfg)
    train_ds = train_loader.dataset
    n_real = sum(1 for _, l in train_ds.samples if l == 0)
    n_fake = sum(1 for _, l in train_ds.samples if l == 1)
    print(f"[data] real={n_real}, fake={n_fake}")
    ft = cfg["data"].get("fake_technique")
    # fake_technique="all" merges four manipulations; real:fake ~ 1:4 — weight by empirical counts
    use_1to1 = bool(ft) and str(ft).lower() != "all"
    class_weights = class_weights_1to1() if use_1to1 else class_weights_from_dataset(train_ds.samples)
    device = torch.device(cfg["train"].get("device", "cuda") if torch.cuda.is_available() else torch.device("cpu"))
    ls = float(cfg["train"].get("label_smoothing", 0.0))
    ce_kw: Dict[str, Any] = {"weight": class_weights.to(device)}
    if ls > 0:
        ce_kw["label_smoothing"] = ls
    criterion = nn.CrossEntropyLoss(**ce_kw)
    backbone = cfg["model"].get("backbone", "efficientnet_b0")
    xcep_pretrained = (cfg.get("model") or {}).get("xception_pretrained") or None
    if xcep_pretrained:
        from pathlib import Path as _Path
        p = _Path(xcep_pretrained)
        if not p.is_absolute():
            p = _Path.cwd() / p
        xcep_pretrained = str(p)
    if backbone == "xception":
        model = SpatialClassifier(
            backbone="xception", num_classes=2, dropout=0.3,
            xception_pretrained_path=xcep_pretrained,
        ).to(device)
    else:
        variant = backbone.replace("efficientnet_", "") if "efficientnet" in backbone else "b0"
        variant = variant if variant in ("b0", "b4") else "b0"
        model = create_spatial_model(num_classes=2, dropout=0.3, variant=variant).to(device)
    lr = float(cfg["train"].get("lr", 3e-4))
    wd = float(cfg["train"].get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    use_amp = device.type == "cuda"
    scaler = _make_grad_scaler(enabled=use_amp)
    num_epochs = int(cfg["train"].get("epochs", 30))
    patience = int(cfg["train"].get("patience", 5))

    # Scheduler: train.scheduler = plateau (default) | cosine | none
    sched_name = str(cfg["train"].get("scheduler", "plateau")).lower().strip()
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=float(cfg["train"].get("min_lr", 1e-6))
        )
    elif sched_name == "none":
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5,
            patience=int(cfg["train"].get("lr_plateau_patience", 3)),
            min_lr=float(cfg["train"].get("min_lr", 1e-6)),
        )
    print(f"[spatial] backbone={backbone} | scheduler={sched_name} | lr={lr} | epochs={num_epochs} | patience={patience}")

    ckpt_dir = resolve_train_ckpt_dir(cfg, "spatial")
    print(f"[checkpoint] save directory: {ckpt_dir.resolve()}")
    bb = str((cfg.get("model") or {}).get("backbone", "efficientnet_b0")).strip().replace(".", "_")
    best_path = ckpt_dir / f"spatial_{bb}_best.pt"
    best_auc, epochs_no_improve = 0.0, 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        loss_meter, acc_meter = Meter(), Meter()
        start = time.time()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with _autocast_cuda(enabled=True):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            loss_meter.update(loss.item(), x.size(0))
            acc_meter.update((logits.argmax(1) == y).float().mean().item(), x.size(0))
        acc, prec, rec, f1, val_loss, auc = evaluate_full_metrics(model, val_loader, device, criterion, is_multi_input=False)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if sched_name == "plateau":
                scheduler.step(auc)
            else:
                scheduler.step()
        elapsed = time.time() - start
        print(f"Epoch {epoch}/{num_epochs} | Train loss: {loss_meter.avg:.4f}, acc: {acc_meter.avg:.4f} | Val loss: {val_loss:.4f}, acc: {acc:.4f}, AUC: {auc:.4f} | lr: {lr_now:.2e} | {elapsed:.1f}s")
        print_metrics_table([("image_only", acc, prec, rec, f1, val_loss, auc)])
        if auc > best_auc:
            best_auc = auc
            epochs_no_improve = 0
            torch.save({"model_state": model.state_dict(), "cfg": cfg, "val_auc": auc, "epoch": epoch}, best_path)
            print("  >> New best saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("\nEarly stopping.")
                break
    print("\nTraining finished. Best val_auc={:.4f}".format(best_auc))


def run_freq_only(cfg: Dict) -> None:
    # LR schedule, label_smoothing, grad_clip: see frequency-branch YAML presets
    if uses_f3_fad(cfg):
        train_loader, val_loader = build_dataloaders_image(cfg)
    else:
        train_loader, val_loader = build_dataloaders_freq_only(cfg)
    train_ds = train_loader.dataset
    val_ds = val_loader.dataset

    def _rf_counts(ds: Any) -> tuple[int, int]:
        samples = getattr(ds, "samples", None)
        if not samples:
            return 0, 0
        nr = sum(1 for _, lab in samples if lab == 0)
        return nr, len(samples) - nr

    tr_r, tr_f = _rf_counts(train_ds)
    va_r, va_f = _rf_counts(val_ds)
    print(
        f"[freq_only] data: train={len(train_ds)} (real={tr_r}, fake={tr_f}) | "
        f"val={len(val_ds)} (real={va_r}, fake={va_f})"
    )
    if tr_r == 0 or tr_f == 0 or va_r == 0 or va_f == 0:
        print("[freq_only] warning: one class count is 0 — AUC is meaningless; check fake_technique and data paths.")

    # Match spatial/multi: balanced 1:1 for single manipulation; weight by counts when fake_technique == all (~1:4)
    ft = cfg.get("data", {}).get("fake_technique")
    use_1to1 = bool(ft) and str(ft).lower() != "all"
    class_weights = class_weights_1to1() if use_1to1 else class_weights_from_dataset(train_ds.samples)
    device = torch.device(cfg["train"].get("device", "cuda") if torch.cuda.is_available() else torch.device("cpu"))
    ls = float(cfg["train"].get("label_smoothing", 0.0))
    ce_kw: Dict[str, Any] = {"weight": class_weights.to(device)}
    if ls > 0.0:
        ce_kw["label_smoothing"] = ls
    criterion = nn.CrossEntropyLoss(**ce_kw)
    print(
        f"[freq_only] class_weights={class_weights.tolist()} | "
        f"mode={'1:1 balanced' if use_1to1 else 'empirical frequency weights'}"
    )
    backbone = get_freq_backbone(cfg)
    freq_pretrained = get_freq_pretrained(cfg)
    freq_in_ch = get_freq_in_channels(cfg)
    img_sz = int(cfg["train"].get("image_size", 224))
    fad_g = get_effective_fad_grid_size(cfg)
    fad_xcep = get_fad_xception_pretrained_path(cfg) if uses_f3_fad(cfg) else None
    lfs_w, lfs_m = get_lfs_params(cfg)
    dropout = float(cfg["model"].get("dropout", 0.3))
    model = FreqClassifier(
        backbone=backbone,
        num_classes=2,
        in_channels=freq_in_ch,
        dropout=dropout,
        pretrained=freq_pretrained,
        use_f3_fad=False,
        freq_mode=get_freq_mode(cfg),
        image_size=img_sz,
        fad_grid_size=fad_g,
        fad_xception_pretrained=fad_xcep,
        lfs_window_size=lfs_w,
        lfs_m=lfs_m,
    ).to(device)
    lr = float(cfg["train"].get("lr", 3e-4))
    wd = float(cfg["train"].get("weight_decay", 1e-4))
    freq_lr_mult = float(cfg["train"].get("freq_lr_multiplier", 1.0))
    opt_name = str(cfg["train"].get("optimizer", "adamw")).lower().strip()
    eff_lr = lr * freq_lr_mult
    if opt_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=eff_lr,
            momentum=float(cfg["train"].get("momentum", 0.9)),
            weight_decay=float(cfg["train"].get("weight_decay", 0.0)),
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=wd)
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    scaler = _make_grad_scaler(enabled=use_amp)
    num_epochs = int(cfg["train"].get("epochs", 25))
    patience = int(cfg["train"].get("patience", 5))
    grad_clip = float(cfg["train"].get("grad_clip_norm", 0.0))

    sched_name = str(cfg["train"].get("scheduler", "none")).lower().strip()
    scheduler = None
    if sched_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(cfg["train"].get("lr_plateau_factor", 0.5)),
            patience=int(cfg["train"].get("lr_plateau_patience", 3)),
            min_lr=float(cfg["train"].get("min_lr", 1e-6)),
        )
    elif sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=float(cfg["train"].get("min_lr", 1e-6)),
        )

    ckpt_dir = resolve_train_ckpt_dir(cfg, "freq")
    print(f"[checkpoint] save directory: {ckpt_dir.resolve()}")
    best_auc, epochs_no_improve = 0.0, 0
    mode_tag = get_freq_mode(cfg) if uses_f3_fad(cfg) else "dct"
    fad_xcep_note = ""
    if uses_f3_fad(cfg):
        ok = getattr(model.feat, "_loaded_xception_pretrained", False)
        fad_xcep_note = f" | fad_xception_pretrained={'OK ' + str(fad_xcep) if ok and fad_xcep else 'off'}"
    sch_note = f" | scheduler={sched_name}" if sched_name != "none" else ""
    ls_note = f" | label_smoothing={ls}" if ls > 0 else ""
    align_f3 = bool((cfg.get("freq") or {}).get("align_f3net_fad", False))
    align_note = " | align_f3net_fad=True (full-res DCT like f3net FAD)" if align_f3 else ""
    log_every_batches = int(cfg["train"].get("log_every_batches", 0))
    print(
        f"[freq_only] mode={mode_tag} | optimizer={opt_name} | amp={use_amp} | "
        f"lr={lr}*{freq_lr_mult}={eff_lr:.6g} | "
        f"freq_pretrained={freq_pretrained} | fad_grid_size={fad_g if uses_f3_fad(cfg) else 'N/A'}{fad_xcep_note}{sch_note}{ls_note}{align_note}"
    )
    for epoch in range(1, num_epochs + 1):
        model.train()
        loss_meter = Meter()
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with _autocast_cuda(enabled=True):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            if log_every_batches > 0 and (batch_idx % log_every_batches == 0 or batch_idx == 0):
                print(f"  [freq_only] epoch {epoch} batch {batch_idx} loss={loss.item():.4f}", flush=True)
            loss_meter.update(loss.item(), x.size(0))
        acc, prec, rec, f1, val_loss, auc = evaluate_full_metrics(model, val_loader, device, criterion, is_multi_input=False)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if sched_name == "plateau":
                scheduler.step(auc)
            else:
                scheduler.step()
        print(
            f"Epoch {epoch}/{num_epochs} | train_loss: {loss_meter.avg:.4f} | val acc: {acc:.4f}, AUC: {auc:.4f} | lr: {lr_now:.2e}"
        )
        print_metrics_table([("frequency_only", acc, prec, rec, f1, val_loss, auc)])
        if auc > best_auc:
            best_auc = auc
            epochs_no_improve = 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "val_auc": auc}, ckpt_dir / "freq_best.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    print("\nTraining finished. Best val_auc={:.4f}".format(best_auc))


def run_multi_three_branches(cfg: Dict) -> None:
    train_loader, val_loader = build_dataloaders_multi(cfg)
    train_ds = train_loader.dataset
    n_real = sum(1 for _, l in train_ds.samples if l == 0)
    n_fake = sum(1 for _, l in train_ds.samples if l == 1)
    frames_root = get_frames_root(cfg)
    fake_technique = cfg["data"].get("fake_technique") or "(unset)"
    fad_note = f" | FAD_grid={get_effective_fad_grid_size(cfg)}" if uses_f3_fad(cfg) else ""
    print(f"[data] frames_root={frames_root} | fake_technique={fake_technique} | real={n_real}, fake={n_fake} (equal under 1:1 sampling){fad_note}")
    _ft_multi = cfg["data"].get("fake_technique")
    use_1to1 = bool(_ft_multi) and str(_ft_multi).lower() != "all"
    class_weights = class_weights_1to1() if use_1to1 else class_weights_from_dataset(train_ds.samples)
    device = torch.device(cfg["train"].get("device", "cuda") if torch.cuda.is_available() else torch.device("cpu"))
    ls_multi = float(cfg["train"].get("label_smoothing", 0.0))
    ce_kw_multi: Dict[str, Any] = {"weight": class_weights.to(device)}
    if ls_multi > 0:
        ce_kw_multi["label_smoothing"] = ls_multi
    criterion = nn.CrossEntropyLoss(**ce_kw_multi)
    backbone = cfg["model"].get("backbone", "efficientnet_b0")
    freq_backbone = get_freq_backbone(cfg)
    freq_pretrained = get_freq_pretrained(cfg)
    num_classes = int(cfg["model"].get("num_classes", 2))
    dropout = float(cfg["model"].get("dropout", 0.3))

    freq_in_ch = get_freq_in_channels(cfg)
    img_sz = int(cfg["train"].get("image_size", 224))
    fad_g = get_effective_fad_grid_size(cfg)
    use_f3 = uses_f3_fad(cfg)
    fad_xcep = get_fad_xception_pretrained_path(cfg) if use_f3 else None
    lfs_w, lfs_m = get_lfs_params(cfg)
    spatial_model = SpatialClassifier(backbone=backbone, num_classes=num_classes, dropout=dropout).to(device)
    freq_model = FreqClassifier(
        backbone=freq_backbone,
        num_classes=num_classes,
        in_channels=freq_in_ch,
        dropout=dropout,
        pretrained=freq_pretrained,
        use_f3_fad=False,
        freq_mode=get_freq_mode(cfg),
        image_size=img_sz,
        fad_grid_size=fad_g,
        fad_xception_pretrained=fad_xcep,
        lfs_window_size=lfs_w,
        lfs_m=lfs_m,
    ).to(device)
    if use_f3:
        xcep_ok = getattr(freq_model.feat, "_loaded_xception_pretrained", False)
        print(
            f"[model] frequency Xception pretrained ({get_freq_mode(cfg)}): "
            f"{'loaded ' + str(fad_xcep) if xcep_ok and fad_xcep else 'not loaded (random init)'}"
        )
    init_sp = _resolve_spatial_init_ckpt_path(cfg)
    if init_sp:
        _load_spatial_ckpt_into_model(spatial_model, init_sp, device)
    init_fp = _resolve_freq_init_ckpt_path(cfg)
    if init_fp:
        _load_freq_ckpt_into_model(freq_model, init_fp, device)
    # Fusion head only: share spatial/freq encoders to avoid 2× spatial + 2× frequency forwards per batch
    fusion_head = AttentionFusionHead(
        spatial_dim=spatial_model.feat.out_dim,
        freq_dim=freq_model.feat.out_dim,
        embed_dim=256,
        num_heads=4,
        num_classes=num_classes,
    ).to(device)

    lr = float(cfg["train"].get("lr", 3e-4))
    wd = float(cfg["train"].get("weight_decay", 1e-4))
    freq_lr_mult = float(cfg["train"].get("freq_lr_multiplier", 1.0))
    optimizer = torch.optim.AdamW(
        [
            {"params": spatial_model.parameters(), "lr": lr, "weight_decay": wd},
            {"params": freq_model.parameters(), "lr": lr * freq_lr_mult, "weight_decay": wd},
            {"params": fusion_head.parameters(), "lr": lr, "weight_decay": wd},
        ]
    )
    use_amp = device.type == "cuda"
    scaler = _make_grad_scaler(enabled=use_amp)
    num_epochs = int(cfg["train"].get("epochs", 30))
    patience = int(cfg["train"].get("patience", 5))
    sched_name_m = str(cfg["train"].get("scheduler", "none")).lower().strip()
    if sched_name_m == "cosine":
        multi_scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=float(cfg["train"].get("min_lr", 1e-6))
        )
    else:
        multi_scheduler = None
    ckpt_dir = resolve_train_ckpt_dir(cfg, "multi")
    print(f"[checkpoint] save directory: {ckpt_dir.resolve()}")
    best_auc, epochs_no_improve = 0.0, 0
    w = cfg["train"].get("loss_weights", [1.0, 1.0, 1.0])
    w_s, w_f, w_m = float(w[0]) if len(w) > 0 else 1.0, float(w[1]) if len(w) > 1 else 1.0, float(w[2]) if len(w) > 2 else 1.0

    for epoch in range(1, num_epochs + 1):
        spatial_model.train()
        freq_model.train()
        fusion_head.train()
        loss_meter = Meter()
        start = time.time()
        for batch in train_loader:
            x_s, x_f, y = batch
            x_s = x_s.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_f3:
                x_freq = x_s
            else:
                x_f = x_f.to(device, non_blocking=True)
                x_freq = x_f
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with _autocast_cuda(enabled=True):
                    feat_s = spatial_model.feat(x_s)
                    feat_f = freq_model.feat(x_freq)
                    loss = (
                        w_s * criterion(spatial_model.head(feat_s), y)
                        + w_f * criterion(freq_model.head(feat_f), y)
                        + w_m * criterion(fusion_head(feat_s, feat_f), y)
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                feat_s = spatial_model.feat(x_s)
                feat_f = freq_model.feat(x_freq)
                loss = (
                    w_s * criterion(spatial_model.head(feat_s), y)
                    + w_f * criterion(freq_model.head(feat_f), y)
                    + w_m * criterion(fusion_head(feat_s, feat_f), y)
                )
                loss.backward()
                optimizer.step()
            loss_meter.update(loss.item(), x_s.size(0))

        acc_s, prec_s, rec_s, f1_s, loss_s, auc_s = eval_branch_from_multi_loader(
            spatial_model, val_loader, device, criterion, use_spatial=True,
        )
        acc_f, prec_f, rec_f, f1_f, loss_f, auc_f = eval_branch_from_multi_loader(
            freq_model, val_loader, device, criterion, use_spatial=False, freq_from_spatial=use_f3,
        )
        fusion_eval = FusionBridge(spatial_model, freq_model, fusion_head).to(device)
        acc_m, prec_m, rec_m, f1_m, loss_m, auc_m = evaluate_full_metrics(
            fusion_eval, val_loader, device, criterion, is_multi_input=True, fusion_freq_from_spatial=use_f3,
        )
        rows = [
            ("image_only", acc_s, prec_s, rec_s, f1_s, loss_s, auc_s),
            ("frequency_only", acc_f, prec_f, rec_f, f1_f, loss_f, auc_f),
            ("multi_clue", acc_m, prec_m, rec_m, f1_m, loss_m, auc_m),
        ]
        elapsed = time.time() - start
        avg_loss = loss_meter.avg / 3.0
        print(f"\nEpoch {epoch}/{num_epochs} | train_loss_avg: {avg_loss:.4f} (sum of 3 branches={loss_meter.avg:.4f}) | {elapsed:.1f}s")
        print_metrics_table(rows)
        if multi_scheduler is not None:
            multi_scheduler.step()
        if auc_m > best_auc:
            best_auc = auc_m
            epochs_no_improve = 0
            torch.save(
                {
                    "spatial": spatial_model.state_dict(),
                    "freq": freq_model.state_dict(),
                    "fusion": fusion_head.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch,
                    "val_auc_multi": auc_m,
                },
                ckpt_dir / "multi_three_branches_best.pt",
            )
            print("  >> New best (multi_clue AUC={:.4f}), saved.".format(auc_m))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("\nEarly stopping: multi_clue AUC did not improve for {} epochs".format(patience))
                break
    print("\nTraining finished. Best multi_clue AUC={:.4f}".format(best_auc))

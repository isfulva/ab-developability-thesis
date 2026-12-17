"""Training and Teacher-Forcing evaluation loops for Phase 1 FiLM-MPNN v2."""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from abdev.models.film_mpnn import FiLMProteinMPNN

CDR_ID_TO_NAME = {
    1: "H1",
    2: "H2",
    3: "H3",
    4: "L1",
    5: "L2",
    6: "L3",
}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_provenance(repo_dir: Path | str) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_dir), "status", "--short", "--", ".", ":(exclude)results"],
                text=True,
            ).strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", True


def compute_per_complex_cdr_nll(
    log_probs: torch.Tensor,
    seq_labels: torch.Tensor,
    design_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute equal-weight per-complex mean NLL over design_mask > 0.5 positions."""
    m = (design_mask > 0.5).float()
    tok_nll = -torch.gather(log_probs, -1, seq_labels.unsqueeze(-1)).squeeze(-1)
    if label_smoothing > 0.0:
        smooth_loss = -log_probs.mean(dim=-1)
        tok_nll = (1.0 - float(label_smoothing)) * tok_nll + float(label_smoothing) * smooth_loss

    denom = m.sum(dim=-1)
    valid = denom > 0.5
    if not valid.any():
        return (log_probs * 0.0).sum()
    per_sample = (tok_nll * m).sum(dim=-1)[valid] / denom[valid]
    return per_sample.mean()


def _forward_model(
    model: torch.nn.Module,
    batch: dict,
    randn: torch.Tensor,
    decoding_mode: str = "random",
    antiberty_encoder=None,
) -> torch.Tensor:
    bert_features = batch["bert_features"]
    if bert_features is None and isinstance(model, FiLMProteinMPNN) and len(model.film_generators) > 0:
        if antiberty_encoder is None:
            raise RuntimeError("bert_features missing in batch and no antiberty_encoder provided")
        bert_features = antiberty_encoder.encode_complex_batch(
            batch["h_masked_seq"],
            batch["l_masked_seq"],
            batch["has_light_chain"],
            batch["lengths"],
            device=batch["coords"].device,
        )

    if isinstance(model, FiLMProteinMPNN):
        return model(
            X=batch["coords"],
            S=batch["seq_labels"],
            mask=batch["mask"],
            chain_M=batch["design_mask"],
            residue_idx=batch["residue_idx"],
            chain_encoding_all=batch["chain_encoding"],
            bert_features=bert_features,
            ab_mask=batch["ab_mask"],
            randn=randn,
            decoding_mode=decoding_mode,
        )
    return model(
        X=batch["coords"],
        S=batch["seq_labels"],
        mask=batch["mask"],
        chain_M=batch["design_mask"],
        residue_idx=batch["residue_idx"],
        chain_encoding_all=batch["chain_encoding"],
        randn=randn,
        decoding_mode=decoding_mode,
    )


def _move_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


@torch.no_grad()
def evaluate_teacher_forcing(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_seeds: int = 3,
    base_seed: int = 42,
    decoding_mode: str = "random",
    antiberty_encoder=None,
) -> dict:
    """Deterministic multi-seed Teacher-Forcing evaluation over CDRs and subsets."""
    was_training = model.training
    model.eval()

    macro_nll_sum = 0.0
    macro_aar_sum = 0.0
    macro_count = 0

    tok_nll_sum = 0.0
    tok_corr_sum = 0
    tok_tot_sum = 0

    region_stats = {name: {"corr": 0, "tot": 0, "nll": 0.0} for name in CDR_ID_TO_NAME.values()}
    iface_stats = {"corr": 0, "tot": 0, "nll": 0.0}
    non_iface_stats = {"corr": 0, "tot": 0, "nll": 0.0}
    unseen_stats = {"corr": 0, "tot": 0}
    seen_stats = {"corr": 0, "tot": 0}
    scfv_stats = {"corr": 0, "tot": 0}
    vhh_stats = {"corr": 0, "tot": 0}
    paired_stats = {"corr": 0, "tot": 0}

    for batch_idx, raw_batch in enumerate(dataloader):
        batch = _move_batch_to_device(raw_batch, device)
        design_mask = batch["design_mask"] > 0.5
        iface_mask = (batch["interface_cdr_mask"] > 0.5) & design_mask
        non_iface_mask = (batch["interface_cdr_mask"] < 0.5) & design_mask
        seq_labels = batch["seq_labels"]
        cdr_rid = batch["cdr_region_id"]
        bsz = seq_labels.shape[0]

        sample_nll_acc = torch.zeros((bsz,), device=device, dtype=torch.float64)
        sample_aar_acc = torch.zeros((bsz,), device=device, dtype=torch.float64)
        denom_b = design_mask.sum(dim=-1).clamp(min=1).to(torch.float64)

        for s_idx in range(num_seeds):
            gen = torch.Generator(device=device)
            gen.manual_seed(int(base_seed + s_idx * 1009 + batch_idx * 37))
            randn = torch.randn(batch["mask"].shape, generator=gen, device=device, dtype=torch.float32)

            log_probs = _forward_model(
                model, batch, randn=randn, decoding_mode=decoding_mode, antiberty_encoder=antiberty_encoder
            )
            preds = log_probs.argmax(dim=-1)
            tok_nll = -torch.gather(log_probs, -1, seq_labels.unsqueeze(-1)).squeeze(-1)
            corr_tok = (preds == seq_labels) & design_mask

            sample_nll_acc += (tok_nll * design_mask.float()).sum(dim=-1).to(torch.float64) / denom_b
            sample_aar_acc += corr_tok.sum(dim=-1).to(torch.float64) / denom_b

            tok_nll_sum += float((tok_nll[design_mask]).sum().item())
            tok_corr_sum += int(corr_tok.sum().item())
            tok_tot_sum += int(design_mask.sum().item())

            for rid, rname in CDR_ID_TO_NAME.items():
                rm = (cdr_rid == rid) & design_mask
                if rm.any():
                    region_stats[rname]["corr"] += int(((preds == seq_labels) & rm).sum().item())
                    region_stats[rname]["tot"] += int(rm.sum().item())
                    region_stats[rname]["nll"] += float(tok_nll[rm].sum().item())

            if iface_mask.any():
                iface_stats["corr"] += int(((preds == seq_labels) & iface_mask).sum().item())
                iface_stats["tot"] += int(iface_mask.sum().item())
                iface_stats["nll"] += float(tok_nll[iface_mask].sum().item())
            if non_iface_mask.any():
                non_iface_stats["corr"] += int(((preds == seq_labels) & non_iface_mask).sum().item())
                non_iface_stats["tot"] += int(non_iface_mask.sum().item())
                non_iface_stats["nll"] += float(tok_nll[non_iface_mask].sum().item())

            for b in range(bsz):
                b_tot = int(design_mask[b].sum().item())
                if b_tot == 0:
                    continue
                b_corr = int(corr_tok[b].sum().item())
                if batch["is_unseen_antigen"][b]:
                    unseen_stats["corr"] += b_corr
                    unseen_stats["tot"] += b_tot
                else:
                    seen_stats["corr"] += b_corr
                    seen_stats["tot"] += b_tot
                if batch["is_scfv"][b]:
                    scfv_stats["corr"] += b_corr
                    scfv_stats["tot"] += b_tot
                if batch["has_light_chain"][b]:
                    paired_stats["corr"] += b_corr
                    paired_stats["tot"] += b_tot
                else:
                    vhh_stats["corr"] += b_corr
                    vhh_stats["tot"] += b_tot

        valid_b = design_mask.sum(dim=-1) > 0
        if valid_b.any():
            macro_nll_sum += float((sample_nll_acc[valid_b] / num_seeds).sum().item())
            macro_aar_sum += float((sample_aar_acc[valid_b] / num_seeds).sum().item())
            macro_count += int(valid_b.sum().item())

    if was_training:
        model.train()

    macro_nll = macro_nll_sum / max(1, macro_count)
    macro_aar = macro_aar_sum / max(1, macro_count)
    tok_nll_mean = tok_nll_sum / max(1, tok_tot_sum)
    tok_aar = tok_corr_sum / max(1, tok_tot_sum)

    def _safe_rate(st: dict) -> float | None:
        return round(st["corr"] / st["tot"], 6) if st["tot"] > 0 else None

    per_cdr_aar = {k: _safe_rate(v) for k, v in region_stats.items() if v["tot"] > 0}
    per_cdr_ppl = {
        k: round(math.exp(v["nll"] / v["tot"]), 4)
        for k, v in region_stats.items()
        if v["tot"] > 0
    }

    return {
        "num_complexes": macro_count,
        "num_seeds": num_seeds,
        "macro_cdr_nll": round(macro_nll, 6),
        "macro_cdr_ppl": round(math.exp(macro_nll), 4),
        "macro_cdr_aar": round(macro_aar, 6),
        "token_cdr_nll": round(tok_nll_mean, 6),
        "token_cdr_ppl": round(math.exp(tok_nll_mean), 4),
        "token_cdr_aar": round(tok_aar, 6),
        "total_cdr_tokens_per_seed": tok_tot_sum // max(1, num_seeds),
        "per_cdr_aar": per_cdr_aar,
        "per_cdr_ppl": per_cdr_ppl,
        "interface_cdr_aar": _safe_rate(iface_stats),
        "interface_cdr_ppl": round(math.exp(iface_stats["nll"] / iface_stats["tot"]), 4) if iface_stats["tot"] > 0 else None,
        "interface_tokens_per_seed": iface_stats["tot"] // max(1, num_seeds),
        "non_interface_cdr_aar": _safe_rate(non_iface_stats),
        "non_interface_tokens_per_seed": non_iface_stats["tot"] // max(1, num_seeds),
        "unseen_ag_cdr_aar": _safe_rate(unseen_stats),
        "seen_ag_cdr_aar": _safe_rate(seen_stats),
        "scfv_cdr_aar": _safe_rate(scfv_stats),
        "paired_cdr_aar": _safe_rate(paired_stats),
        "vhh_cdr_aar": _safe_rate(vhh_stats),
    }


def _build_warmup_cosine_scheduler(
    optimizer: AdamW,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return LambdaLR(optimizer, lr_lambda)


def _build_schedulers(
    optimizer: AdamW,
    cfg: dict,
    optim_steps_per_epoch: int,
) -> tuple[str, LambdaLR, ReduceLROnPlateau | None]:
    epochs = int(cfg.get("epochs", 60))
    warmup_epochs = int(cfg.get("warmup_epochs", 3))
    warmup_steps = warmup_epochs * optim_steps_per_epoch
    mode = str(cfg.get("lr_scheduler", "cosine")).lower()
    if mode == "cosine":
        sched = _build_warmup_cosine_scheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=epochs * optim_steps_per_epoch,
        )
        return "cosine", sched, None
    if mode == "plateau":
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        min_lr_ratio = float(cfg.get("min_lr_ratio", 0.01))
        min_lrs = [max(1e-7, lr * min_lr_ratio) for lr in base_lrs]

        def warmup_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return max(0.05, float(step + 1) / float(warmup_steps))
            return 1.0

        warmup_sched = LambdaLR(optimizer, warmup_lambda)
        plateau_sched = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(cfg.get("plateau_factor", 0.2)),
            patience=int(cfg.get("plateau_patience", 3)),
            threshold=1e-4,
            threshold_mode="abs",
            min_lr=min_lrs,
        )
        return "plateau", warmup_sched, plateau_sched
    raise ValueError(f"Unsupported lr_scheduler={mode!r}; expected cosine or plateau")


def train_phase1(
    model: FiLMProteinMPNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir: Path,
    cfg: dict,
    device: torch.device,
    repo_dir: Path | str,
    run_command: str = "",
) -> dict:
    """Train a Phase 1 FiLM-MPNN / ProteinMPNN configuration with full provenance & TensorBoard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    epochs = int(cfg.get("epochs", 60))
    warmup_epochs = int(cfg.get("warmup_epochs", 3))
    patience = int(cfg.get("early_stopping_patience", 12))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    decoding_mode = str(cfg.get("decoding_mode", "random"))
    film_lr = float(cfg.get("film_lr", 1e-3))
    mpnn_lr = float(cfg.get("mpnn_lr", 1e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-2))
    val_seeds = int(cfg.get("val_seeds", 3))

    param_groups = model.get_param_groups(film_lr=film_lr, mpnn_lr=mpnn_lr, weight_decay=weight_decay)
    if not param_groups:
        raise RuntimeError("No trainable parameters selected in FiLMProteinMPNN")

    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))
    num_train_batches = max(1, len(train_loader))
    optim_steps_per_epoch = max(1, math.ceil(num_train_batches / grad_accum_steps))

    optimizer = AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)
    warmup_steps = warmup_epochs * optim_steps_per_epoch
    sched_mode, step_scheduler, plateau_scheduler = _build_schedulers(
        optimizer, cfg, optim_steps_per_epoch
    )
    global_step = 0

    git_sha, git_dirty = get_git_provenance(repo_dir)
    run_meta = {
        "exp_name": cfg.get("exp_name", output_dir.name),
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "run_command": run_command,
        "output_dir": str(output_dir),
        "trainable_params": model.count_trainable_parameters(),
        "total_params": model.count_total_parameters(),
        "config": cfg,
    }
    with open(output_dir / "run_meta.json", "w", encoding="utf-8") as fh:
        json.dump(run_meta, fh, indent=2)

    # Epoch 0 baseline validation (at exact zero-init / pretrained state)
    val0 = evaluate_teacher_forcing(
        model, val_loader, device=device, num_seeds=val_seeds, base_seed=int(cfg.get("seed", 42)),
        decoding_mode=decoding_mode,
    )
    print(
        f"[Epoch 00/{epochs}] Val macro NLL={val0['macro_cdr_nll']:.4f} "
        f"PPL={val0['token_cdr_ppl']:.3f} CDR_AAR={val0['token_cdr_aar']:.4f} "
        f"H3={val0['per_cdr_aar'].get('H3', 0.0):.4f}",
        flush=True,
    )

    best_val_nll = float("inf")
    best_epoch = 0
    best_metrics = val0
    no_improve = 0
    log_rows: list[dict] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_corr_sum = 0
        train_tok_sum = 0
        num_batches = 0

        optimizer.zero_grad(set_to_none=True)
        for b_idx, raw_batch in enumerate(train_loader):
            batch = _move_batch_to_device(raw_batch, device)
            window_start = (b_idx // grad_accum_steps) * grad_accum_steps
            window_size = min(grad_accum_steps, num_train_batches - window_start)

            randn = torch.randn(batch["mask"].shape, device=device, dtype=torch.float32)
            log_probs = _forward_model(model, batch, randn=randn, decoding_mode=decoding_mode)
            loss = compute_per_complex_cdr_nll(
                log_probs, batch["seq_labels"], batch["design_mask"], label_smoothing=label_smoothing
            )
            (loss / float(window_size)).backward()

            if (b_idx + 1) % grad_accum_steps == 0 or (b_idx + 1) == num_train_batches:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in param_groups for p in g["params"]], grad_clip
                )
                optimizer.step()
                if sched_mode == "cosine" or global_step < warmup_steps:
                    step_scheduler.step()
                global_step += 1
                optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                dm = batch["design_mask"] > 0.5
                corr = int(((log_probs.argmax(dim=-1) == batch["seq_labels"]) & dm).sum().item())
                tot = int(dm.sum().item())
                train_corr_sum += corr
                train_tok_sum += tot
                train_loss_sum += float(loss.item())
                num_batches += 1

        train_nll = train_loss_sum / max(1, num_batches)
        train_aar = train_corr_sum / max(1, train_tok_sum)

        val_m = evaluate_teacher_forcing(
            model,
            val_loader,
            device=device,
            num_seeds=val_seeds,
            base_seed=int(cfg.get("seed", 42)),
            decoding_mode=decoding_mode,
        )
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        if plateau_scheduler is not None and epoch > warmup_epochs:
            plateau_scheduler.step(val_m["macro_cdr_nll"])

        writer.add_scalar("train/cdr_nll", train_nll, epoch)
        writer.add_scalar("train/cdr_aar", train_aar, epoch)
        writer.add_scalar("val/macro_cdr_nll", val_m["macro_cdr_nll"], epoch)
        writer.add_scalar("val/token_cdr_aar", val_m["token_cdr_aar"], epoch)
        writer.add_scalar("val/h3_aar", val_m["per_cdr_aar"].get("H3") or 0.0, epoch)
        writer.add_scalar("lr/group0", cur_lr, epoch)

        log_rows.append({
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_nll": round(train_nll, 6),
            "train_aar": round(train_aar, 6),
            "val_macro_nll": val_m["macro_cdr_nll"],
            "val_token_ppl": val_m["token_cdr_ppl"],
            "val_token_aar": val_m["token_cdr_aar"],
            "val_macro_aar": val_m["macro_cdr_aar"],
            "val_h3_aar": val_m["per_cdr_aar"].get("H3"),
            "val_iface_aar": val_m["interface_cdr_aar"],
            "epoch_sec": round(elapsed, 2),
        })

        improved = val_m["macro_cdr_nll"] < best_val_nll - 1e-5
        if improved:
            best_val_nll = val_m["macro_cdr_nll"]
            best_epoch = epoch
            best_metrics = val_m
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "val_metrics": val_m,
                },
                output_dir / "best.pt",
            )
        else:
            no_improve += 1

        print(
            f"[Epoch {epoch:02d}/{epochs}] lr={cur_lr:.2e} train_nll={train_nll:.4f} train_aar={train_aar:.4f} | "
            f"val_nll={val_m['macro_cdr_nll']:.4f} val_aar={val_m['token_cdr_aar']:.4f} "
            f"H3={val_m['per_cdr_aar'].get('H3', 0.0):.4f} iface={val_m['interface_cdr_aar'] or 0.0:.4f} "
            f"{'*BEST*' if improved else ''} ({elapsed:.1f}s)",
            flush=True,
        )

        if patience > 0 and no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, val_nll={best_val_nll:.4f})", flush=True)
            break

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": cfg,
        },
        output_dir / "last.pt",
    )

    if log_rows:
        with open(output_dir / "train_log.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log_rows[0].keys()))
            w.writeheader()
            w.writerows(log_rows)

    writer.close()
    summary = {
        "exp_name": run_meta["exp_name"],
        "best_epoch": best_epoch,
        "best_val_macro_nll": best_val_nll,
        "epoch0_val": val0,
        "best_val_metrics": best_metrics,
        "epochs_completed": len(log_rows),
        "trainable_params": run_meta["trainable_params"],
    }
    with open(output_dir / "train_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary

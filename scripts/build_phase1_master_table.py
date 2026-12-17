#!/usr/bin/env python3
"""Build a unified Phase 1 master comparison CSV removing Batch A/B/C labels."""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_DIR / "results/phase1_mpnn"
ABL_DIR = RESULTS_DIR / "ablations"
OUT_CSV = RESULTS_DIR / "phase1_master_table.csv"

GROUP_ORDER = {
    "baseline": 0,
    "layer_position": 1,
    "backbone_noise": 2,
    "cross_modal_joint": 3,
    "champion_refinement": 4,
    "appendix_plug_and_play": 5,
}

CANONICAL_META = {
    "ablation_no_film": ("mpnn_nofilm_hl_eps01", "MPNN-FT (No-FiLM, eps=0.1)", "baseline", 10),
    "ablation_film_enc012_frozen_mpnn": ("mpnn_E012_hl_eps01_frozen", "FiLM [E012] (Frozen, eps=0.1)", "layer_position", 20),
    "ablation_film_enc0": ("mpnn_E0_hl_eps01", "FiLM [E0] (eps=0.1)", "layer_position", 21),
    "ablation_film_enc1": ("mpnn_E1_hl_eps01", "FiLM [E1] (eps=0.1)", "layer_position", 22),
    "ablation_film_enc2": ("mpnn_E2_hl_eps01", "FiLM [E2] (eps=0.1)", "layer_position", 23),
    "ablation_film_enc012": ("mpnn_E012_hl_eps01", "FiLM [E012] (eps=0.1)", "layer_position", 24),
    "batch_c_film_dec0": ("mpnn_D0_hl_eps01", "FiLM [D0] (eps=0.1)", "layer_position", 25),
    "batch_c_film_dec1": ("mpnn_D1_hl_eps01", "FiLM [D1] (eps=0.1)", "layer_position", 26),
    "batch_c_film_dec2": ("mpnn_D2_hl_eps01", "FiLM [D2] (eps=0.1)", "layer_position", 27),
    "batch_c_film_dec012": ("mpnn_D012_hl_eps01", "FiLM [D012] (eps=0.1)", "layer_position", 28),
    "batch_b_film_enc2_dec0": ("mpnn_E2D0_hl_eps01", "FiLM [E2+D0] (eps=0.1)", "layer_position", 29),
    "ablation_film_enc012_dec0": ("mpnn_E012D0_hl_eps01", "FiLM [E012+D0] (eps=0.1)", "layer_position", 30),
    "batch_c_film_enc2_dec012": ("mpnn_E2D012_hl_eps01", "FiLM [E2+D012] (eps=0.1)", "layer_position", 31),
    "batch_c_film_enc012_dec012": ("mpnn_E012D012_hl_eps01", "FiLM [E012+D012] (eps=0.1)", "layer_position", 32),
    "batch_b_film_enc2_eps0": ("mpnn_E2_hl_eps00", "FiLM [E2] (eps=0.0)", "backbone_noise", 40),
    "batch_b_film_enc2_eps02": ("mpnn_E2_hl_eps02", "FiLM [E2] (eps=0.2)", "backbone_noise", 41),
    "batch_b_paired_plus_vhh_enc2": ("mpnn_E2_joint_eps01", "FiLM [E2] (Paired+VHH, eps=0.1)", "cross_modal_joint", 50),
    "batch_b_abmpnn_film_enc2": ("abmpnn_E2_hl_eps01", "AbMPNN + FiLM [E2] (eps=0.1)", "appendix_plug_and_play", 90),
    "batch_b_abmpnn_film_enc2_dec0_joint": ("abmpnn_E2D0_joint_eps01", "AbMPNN + FiLM [E2+D0] (Joint, eps=0.1)", "appendix_plug_and_play", 91),
}


def _pct(val: float | None) -> float | None:
    return round(val * 100.0, 4) if val is not None else None


def _sweep_entry(tsw: list[dict], temp: float) -> dict:
    for item in tsw:
        if abs(float(item.get("temperature", -1.0)) - temp) < 1e-6:
            return item
    return {}


def _infer_canonical(raw_name: str, cfg: dict) -> tuple[str, str, str, int]:
    if raw_name in CANONICAL_META:
        return CANONICAL_META[raw_name]
    layers = cfg.get("film_layers", [])
    layer_tag = "".join(
        s.replace("enc", "E").replace("dec", "D") for s in layers
    ) or "None"
    eps = cfg.get("augment_eps", 0.1)
    sched = str(cfg.get("lr_scheduler", "cosine"))
    ls = float(cfg.get("label_smoothing", 0.0))
    joint = "Paired+VHH, " if len(cfg.get("data_dirs", [])) > 1 else ""
    extra = []
    if sched == "plateau":
        extra.append("Plateau")
    if ls > 0:
        extra.append(f"ls={ls:g}")
    extra_str = (", " + ", ".join(extra)) if extra else ""
    display = f"FiLM [{layer_tag}] ({joint}eps={eps:g}{extra_str})"
    return raw_name, display, "champion_refinement", 60


def _extract_row(
    canonical_id: str,
    display_name: str,
    ablation_group: str,
    is_mainline: bool,
    backbone_init: str,
    film_layers: str,
    freeze_mpnn: bool,
    train_data: str,
    augment_eps: float | None,
    lr_scheduler: str,
    label_smoothing: float | None,
    seed: int | None,
    trainable_params: int,
    best_epoch: int | str,
    stop_epoch: int | str,
    best_val_nll: float | None,
    ev: dict,
    raw_exp_name: str,
    run_dir: str,
) -> dict:
    ph = ev.get("paired_hl_6cdr", {})
    ptf = ph.get("teacher_forcing_plus_ag", {})
    pdag = ph.get("delta_ag", {})
    p_per = ptf.get("per_cdr_aar", {})
    tsw = ph.get("temperature_sweep", [])
    t01 = _sweep_entry(tsw, 0.1)
    t05 = _sweep_entry(tsw, 0.5)

    vh = ev.get("vhh_3cdr", {})
    vtf = vh.get("teacher_forcing_plus_ag", {})
    vdag = vh.get("delta_ag", {})
    v_per = vtf.get("per_cdr_aar", {})

    return {
        "canonical_id": canonical_id,
        "display_name": display_name,
        "ablation_group": ablation_group,
        "is_mainline": is_mainline,
        "backbone_init": backbone_init,
        "film_layers": film_layers,
        "freeze_mpnn": freeze_mpnn,
        "train_data": train_data,
        "augment_eps": augment_eps,
        "lr_scheduler": lr_scheduler,
        "label_smoothing": label_smoothing,
        "seed": seed,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "stop_epoch": stop_epoch,
        "best_val_nll": round(best_val_nll, 6) if best_val_nll is not None else None,
        "paired_ppl": ptf.get("token_cdr_ppl"),
        "paired_6cdr_aar": _pct(ptf.get("token_cdr_aar")),
        "paired_h1_aar": _pct(p_per.get("H1")),
        "paired_h2_aar": _pct(p_per.get("H2")),
        "paired_h3_aar": _pct(p_per.get("H3")),
        "paired_l1_aar": _pct(p_per.get("L1")),
        "paired_l2_aar": _pct(p_per.get("L2")),
        "paired_l3_aar": _pct(p_per.get("L3")),
        "paired_iface_aar": _pct(ptf.get("interface_cdr_aar")),
        "paired_unseen_aar": _pct(ptf.get("unseen_ag_cdr_aar")),
        "paired_delta_ag_iface": _pct(pdag.get("delta_interface_aar")),
        "paired_delta_ag_h3": _pct(pdag.get("delta_h3_aar")),
        "paired_t01_aar": _pct(t01.get("sample_cdr_aar_token")),
        "paired_t05_aar": _pct(t05.get("sample_cdr_aar_token")),
        "paired_t05_div": _pct(t05.get("pairwise_cdr_diversity")),
        "vhh_ppl": vtf.get("token_cdr_ppl"),
        "vhh_3cdr_aar": _pct(vtf.get("token_cdr_aar")),
        "vhh_h3_aar": _pct(v_per.get("H3")),
        "vhh_iface_aar": _pct(vtf.get("interface_cdr_aar")),
        "vhh_delta_ag_iface": _pct(vdag.get("delta_interface_aar")),
        "raw_exp_name": raw_exp_name,
        "run_dir": run_dir,
    }


def main() -> None:
    staged: list[tuple[tuple[int, int, str], dict]] = []

    baselines = [
        ("vanilla_mpnn", "mpnn_0shot", "ProteinMPNN (0-shot)", "v_48_020.pt", 0),
        ("abmpnn", "abmpnn_0shot", "AbMPNN (0-shot)", "abmpnn.pt", 1),
    ]
    for raw_name, cid, dname, ckpt, sort_idx in baselines:
        ep = RESULTS_DIR / f"{raw_name}_eval.json"
        if ep.exists():
            ev = json.loads(ep.read_text(encoding="utf-8"))
            row = _extract_row(
                canonical_id=cid,
                display_name=dname,
                ablation_group="baseline",
                is_mainline=True,
                backbone_init=ckpt,
                film_layers="none",
                freeze_mpnn=True,
                train_data="zeroshot",
                augment_eps=None,
                lr_scheduler="zeroshot",
                label_smoothing=None,
                seed=42,
                trainable_params=0,
                best_epoch=0,
                stop_epoch=0,
                best_val_nll=None,
                ev=ev,
                raw_exp_name=raw_name,
                run_dir=ckpt,
            )
            staged.append(((GROUP_ORDER["baseline"], sort_idx, cid), row))

    for ts_path in sorted(ABL_DIR.glob("*_train_summary.json")):
        raw_name = ts_path.name.replace("_train_summary.json", "")
        ev_path = ABL_DIR / f"{raw_name}_eval.json"
        if not ev_path.exists():
            continue
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        rd = Path(ts["run_dir"])
        meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
        cfg = meta["config"]

        cid, dname, grp, sub_ord = _infer_canonical(raw_name, cfg)
        ckpt_name = Path(cfg["pretrained_ckpt"]).name
        is_main = ckpt_name == "v_48_020.pt"
        layers_str = ",".join(cfg.get("film_layers", [])) or "none"
        train_data = "+".join(Path(d).name for d in cfg.get("data_dirs", []))
        row = _extract_row(
            canonical_id=cid,
            display_name=dname,
            ablation_group=grp,
            is_mainline=is_main,
            backbone_init=ckpt_name,
            film_layers=layers_str,
            freeze_mpnn=bool(cfg.get("freeze_mpnn", False)),
            train_data=train_data,
            augment_eps=float(cfg.get("augment_eps", 0.0)),
            lr_scheduler=str(cfg.get("lr_scheduler", "cosine")),
            label_smoothing=float(cfg.get("label_smoothing", 0.0)),
            seed=int(cfg.get("seed", 42)),
            trainable_params=int(ts["trainable_params"]),
            best_epoch=int(ts["best_epoch"]),
            stop_epoch=int(ts["epochs_completed"]),
            best_val_nll=float(ts["best_val_macro_nll"]),
            ev=ev,
            raw_exp_name=raw_name,
            run_dir=str(rd),
        )
        staged.append(((GROUP_ORDER.get(grp, 99), sub_ord, cid), row))

    staged.sort(key=lambda x: x[0])
    rows = [r for _, r in staged]
    if not rows:
        raise RuntimeError("No Phase 1 evaluation outputs found")

    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()

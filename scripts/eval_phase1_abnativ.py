#!/usr/bin/env python3
"""Step 1.5: Evaluate AbNatiV2 humanness/nativeness and ANARCI annotatability on Phase 1 test designs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

# Configure AbNatiV model directory & PATH (for hmmscan) BEFORE importing abnativ
_REPO_DIR = Path(__file__).resolve().parents[1]
_THESIS_ROOT = _REPO_DIR.parent
_CONDA_BIN = str(Path(sys.executable).resolve().parent)
if _CONDA_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CONDA_BIN + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("ABNATIV_MODELS_DIR", str(_THESIS_ROOT / "tools/abnativ_models"))

import numpy as np
import pandas as pd
import torch
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="lightning_fabric")

sys.path.insert(0, str(_REPO_DIR / "src"))
from abnativ.init import PRETRAINED_MODELS_DIR
from abnativ.model.scoring_functions import abnativ_scoring, abnativ_scoring_paired
from abdev.data.dataset import AntibodyComplexDataset, collate_complex_batch, load_antiberty_caches
from abdev.eval.metrics import _sample_model, load_model_for_eval
from abdev.models.protein_mpnn import MPNN_ALPHABET, UNK_AA_IDX
from abdev.train.trainer import _move_batch_to_device

DEFAULT_MODELS = [
    ("mpnn_0shot", "vanilla_mpnn", "/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/vanilla_model_weights/v_48_020.pt"),
    ("abmpnn_0shot", "abmpnn", "/mnt/data4T/ZhangXuanZhe/AbMPNN/abmpnn.pt"),
    ("mpnn_nofilm_hl_eps01", "film_mpnn", str(_THESIS_ROOT / "runs/phase1_mpnn/20261217_120348_ablation_no_film/best.pt")),
    ("mpnn_E012_hl_eps01_frozen", "film_mpnn", str(_THESIS_ROOT / "runs/phase1_mpnn/20261217_154434_ablation_film_enc012_frozen_mpnn/best.pt")),
    ("mpnn_E2_hl_eps01", "film_mpnn", str(_THESIS_ROOT / "runs/phase1_mpnn/20261217_141348_ablation_film_enc2/best.pt")),
    ("mpnn_D2_hl_eps00_cos", "film_mpnn", str(_THESIS_ROOT / "runs/phase1_mpnn/20261218_031236_mpnn_D2_hl_eps00_cos/best.pt")),
    ("mpnn_E2D2_hl_eps00_plateau", "film_mpnn", str(_THESIS_ROOT / "runs/phase1_mpnn/20261218_071902_mpnn_E2D2_hl_eps00_plateau/best.pt")),
    ("mpnn_D2_joint_eps00_plateau", "film_mpnn", str(_THESIS_ROOT / "runs/phase1_mpnn/20261218_081406_mpnn_D2_joint_eps00_plateau/best.pt")),
]


def _git_provenance(repo_dir: Path) -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--", ":(exclude)results"],
            text=True,
        ).strip()
    )
    return sha, dirty


def _seq_from_tokens(toks: torch.Tensor) -> str:
    return "".join(MPNN_ALPHABET[int(x)] for x in toks.tolist())


def _extract_native_records(dataset: AntibodyComplexDataset) -> list[dict]:
    records = []
    for idx in range(len(dataset)):
        it = dataset[idx]
        cl = it["chain_labels"]
        sl = it["seq_labels"]
        h_seq = _seq_from_tokens(sl[cl == 0])
        l_seq = _seq_from_tokens(sl[cl == 1]) if it["has_light_chain"] else ""
        records.append({
            "sample_id": it["sample_id"],
            "h_seq": h_seq,
            "l_seq": l_seq,
            "is_unseen": it["is_unseen_antigen"],
        })
    return records


@torch.no_grad()
def _sample_designs_for_model(
    model: torch.nn.Module,
    dec_mode: str,
    dataloader: DataLoader,
    device: torch.device,
    temperature: float,
    num_samples: int,
    base_seed: int,
) -> tuple[list[dict], dict]:
    """Generate deterministic CDR-redesigned Fv sequences and AAR/diversity metrics."""
    model.eval()
    rows: list[dict] = []
    cdr_corr = 0
    cdr_tot = 0
    h3_corr = 0
    h3_tot = 0
    complex_samples: dict[str, list[tuple[int, ...]]] = {}

    t_val = float(temperature)
    for batch_idx, raw_batch in enumerate(dataloader):
        batch = _move_batch_to_device(raw_batch, device)
        design_mask = batch["design_mask"] > 0.5
        h3_mask = (batch["cdr_region_id"] == 3) & design_mask
        seq_labels = batch["seq_labels"]
        chain_labels = batch["chain_labels"]
        bsz = seq_labels.shape[0]

        for s_idx in range(num_samples):
            gen = torch.Generator(device=device)
            gen.manual_seed(int(base_seed + s_idx * 4099 + batch_idx * 97))
            randn = torch.randn(batch["mask"].shape, generator=gen, device=device, dtype=torch.float32)
            seed_step = int(base_seed + s_idx * 4099 + batch_idx * 97 + round(t_val * 100))
            torch.manual_seed(seed_step)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed_step)

            out = _sample_model(model, batch, randn=randn, temperature=t_val, decoding_mode=dec_mode)
            pred_s = torch.where(design_mask, out["S"], seq_labels)

            cdr_corr += int(((pred_s == seq_labels) & design_mask).sum().item())
            cdr_tot += int(design_mask.sum().item())
            if h3_mask.any():
                h3_corr += int(((pred_s == seq_labels) & h3_mask).sum().item())
                h3_tot += int(h3_mask.sum().item())

            for b in range(bsz):
                L_b = int(batch["lengths"][b])
                sid = str(batch["sample_id"][b])
                cl_b = chain_labels[b, :L_b]
                tok_b = pred_s[b, :L_b]
                dm_b = design_mask[b, :L_b]
                h_seq = _seq_from_tokens(tok_b[cl_b == 0])
                l_seq = _seq_from_tokens(tok_b[cl_b == 1]) if bool(batch["has_light_chain"][b]) else ""
                rows.append({
                    "seq_id": f"{sid}__s{s_idx}",
                    "sample_id": sid,
                    "sample_idx": s_idx,
                    "h_seq": h_seq,
                    "l_seq": l_seq,
                })
                if dm_b.any():
                    complex_samples.setdefault(sid, []).append(tuple(tok_b[dm_b].cpu().tolist()))

    divs = []
    for vecs in complex_samples.values():
        k = len(vecs)
        if k < 2:
            continue
        n_pos = len(vecs[0])
        for i in range(k):
            for j in range(i + 1, k):
                diff = sum(1 for a, b in zip(vecs[i], vecs[j]) if a != b) / max(1, n_pos)
                divs.append(diff)

    sampling_metrics = {
        "sampled_cdr_aar": round(cdr_corr / max(1, cdr_tot), 6),
        "sampled_h3_aar": round(h3_corr / max(1, h3_tot), 6),
        "pairwise_cdr_diversity": round(float(np.mean(divs)) if divs else 0.0, 6),
    }
    return rows, sampling_metrics


def _score_paired_abnativ(
    records: list[dict],
    ncpu: int,
    native_scores_by_sample: dict[str, float] | None = None,
) -> tuple[dict, dict[str, float]]:
    """Run AbNatiV2 VPaired2 on paired H+L Fv records and summarize metrics."""
    df_in = pd.DataFrame([{"ID": r["seq_id"], "vh_seq": r["h_seq"], "vl_seq": r["l_seq"]} for r in records])
    df_mean, _ = abnativ_scoring_paired(
        df_in,
        col_id="ID",
        col_vh="vh_seq",
        col_vl="vl_seq",
        batch_size=256,
        mean_score_only=True,
        do_align=True,
        is_plotting_profiles=False,
        verbose=False,
        run_parall_al=ncpu,
    )
    score_col = "AbNatiV Heavy-Light Score"
    df_valid = df_mean.dropna(subset=[score_col]).copy()
    df_valid["sample_id"] = df_valid["seq_id"].astype(str).apply(lambda s: s.split("__s")[0])

    n_total = len(df_in)
    n_valid = len(df_valid)
    vals = df_valid[score_col].to_numpy(dtype=float)

    sample_mean_map = df_valid.groupby("sample_id")[score_col].mean().to_dict()
    deltas = []
    human_vals = []
    human_deltas = []
    if native_scores_by_sample:
        for _, row in df_valid.iterrows():
            sid = row["sample_id"]
            if sid in native_scores_by_sample:
                nv = native_scores_by_sample[sid]
                sc = float(row[score_col])
                deltas.append(sc - nv)
                if nv >= 0.80:
                    human_vals.append(sc)
                    human_deltas.append(sc - nv)

    def _col_mean(col: str) -> float | None:
        return round(float(df_valid[col].mean()), 6) if col in df_valid.columns and n_valid > 0 else None

    summary = {
        "n_total_seqs": n_total,
        "n_anarci_scored": n_valid,
        "anarci_annotatable_rate": round(n_valid / max(1, n_total), 6),
        "abnativ_overall_mean": round(float(np.mean(vals)), 6) if n_valid else None,
        "abnativ_overall_median": round(float(np.median(vals)), 6) if n_valid else None,
        "abnativ_overall_std": round(float(np.std(vals)), 6) if n_valid else None,
        "abnativ_pass_080_rate": round(float(np.mean(vals >= 0.80)), 6) if n_valid else None,
        "delta_vs_native_mean": round(float(np.mean(deltas)), 6) if deltas else (0.0 if native_scores_by_sample is None else None),
        "human_subset_n_seqs": len(human_vals) if native_scores_by_sample else int(np.sum(vals >= 0.80)),
        "human_subset_abnativ_mean": (
            round(float(np.mean(human_vals)), 6)
            if human_vals
            else (round(float(np.mean(vals[vals >= 0.80])), 6) if (native_scores_by_sample is None and np.any(vals >= 0.80)) else None)
        ),
        "human_subset_pass_080_rate": (
            round(float(np.mean(np.array(human_vals) >= 0.80)), 6)
            if human_vals
            else (1.0 if (native_scores_by_sample is None and np.any(vals >= 0.80)) else None)
        ),
        "human_subset_delta_vs_native": round(float(np.mean(human_deltas)), 6) if human_deltas else (0.0 if native_scores_by_sample is None else None),
        "pairing_score_mean": _col_mean("AbNatiV Pairing Score (%)"),
        "h_score_mean": _col_mean("AbNatiV Heavy Score"),
        "l_score_mean": _col_mean("AbNatiV Light Score"),
        "fr_h_mean": _col_mean("AbNatiV FR-Heavy Score"),
        "cdr1_h_mean": _col_mean("AbNatiV CDR1-Heavy Score"),
        "cdr2_h_mean": _col_mean("AbNatiV CDR2-Heavy Score"),
        "cdr3_h_mean": _col_mean("AbNatiV CDR3-Heavy Score"),
        "fr_l_mean": _col_mean("AbNatiV FR-Light Score"),
        "cdr1_l_mean": _col_mean("AbNatiV CDR1-Light Score"),
        "cdr2_l_mean": _col_mean("AbNatiV CDR2-Light Score"),
        "cdr3_l_mean": _col_mean("AbNatiV CDR3-Light Score"),
    }
    return summary, sample_mean_map


def _score_vhh_abnativ(
    records: list[dict],
    ncpu: int,
    native_scores_by_sample: dict[str, float] | None = None,
) -> tuple[dict, dict[str, float]]:
    """Run AbNatiV2 VHH2 on VHH H_Fv records and summarize metrics."""
    seq_records = [SeqRecord(Seq(r["h_seq"]), id=r["seq_id"], description="") for r in records]
    df_mean, _ = abnativ_scoring(
        model_type="VHH2",
        seq_records=seq_records,
        batch_size=256,
        mean_score_only=True,
        do_align=True,
        is_VHH=True,
        is_plotting_profiles=False,
        verbose=False,
        run_parall_al=ncpu,
    )
    score_col = "AbNatiV VHH2 Score"
    df_valid = df_mean.dropna(subset=[score_col]).copy()
    df_valid["sample_id"] = df_valid["seq_id"].astype(str).apply(lambda s: s.split("__s")[0])

    n_total = len(seq_records)
    n_valid = len(df_valid)
    vals = df_valid[score_col].to_numpy(dtype=float)

    sample_mean_map = df_valid.groupby("sample_id")[score_col].mean().to_dict()
    deltas = []
    if native_scores_by_sample:
        for _, row in df_valid.iterrows():
            sid = row["sample_id"]
            if sid in native_scores_by_sample:
                deltas.append(float(row[score_col]) - native_scores_by_sample[sid])

    def _col_mean(col: str) -> float | None:
        return round(float(df_valid[col].mean()), 6) if col in df_valid.columns and n_valid > 0 else None

    summary = {
        "n_total_seqs": n_total,
        "n_anarci_scored": n_valid,
        "anarci_annotatable_rate": round(n_valid / max(1, n_total), 6),
        "abnativ_overall_mean": round(float(np.mean(vals)), 6) if n_valid else None,
        "abnativ_overall_median": round(float(np.median(vals)), 6) if n_valid else None,
        "abnativ_overall_std": round(float(np.std(vals)), 6) if n_valid else None,
        "abnativ_pass_080_rate": round(float(np.mean(vals >= 0.80)), 6) if n_valid else None,
        "delta_vs_native_mean": round(float(np.mean(deltas)), 6) if deltas else (0.0 if native_scores_by_sample is None else None),
        "human_subset_n_seqs": None,
        "human_subset_abnativ_mean": None,
        "human_subset_pass_080_rate": None,
        "human_subset_delta_vs_native": None,
        "pairing_score_mean": None,
        "h_score_mean": _col_mean("AbNatiV VHH2 Score"),
        "l_score_mean": None,
        "fr_h_mean": _col_mean("AbNatiV FR-VHH2 Score"),
        "cdr1_h_mean": _col_mean("AbNatiV CDR1-VHH2 Score"),
        "cdr2_h_mean": _col_mean("AbNatiV CDR2-VHH2 Score"),
        "cdr3_h_mean": _col_mean("AbNatiV CDR3-VHH2 Score"),
        "fr_l_mean": None,
        "cdr1_l_mean": None,
        "cdr2_l_mean": None,
        "cdr3_l_mean": None,
    }
    return summary, sample_mean_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 designs with AbNatiV2 + ANARCI.")
    parser.add_argument("--paired_dir", default=str(_THESIS_ROOT / "data/paired_hl_6cdr"))
    parser.add_argument("--vhh_dir", default=str(_THESIS_ROOT / "data/vhh_3cdr"))
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.1, 0.3])
    parser.add_argument("--num_samples", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ncpu", type=int, default=16)
    parser.add_argument("--out_csv", default=str(_REPO_DIR / "results/phase1_mpnn/abnativ_summary.csv"))
    parser.add_argument("--out_json", default=str(_REPO_DIR / "results/phase1_mpnn/abnativ_details.json"))
    args = parser.parse_args()

    for req in ("vpaired2_model.ckpt", "vhh2_model.ckpt"):
        fp = Path(PRETRAINED_MODELS_DIR) / req
        if not fp.is_file():
            raise FileNotFoundError(f"Missing AbNatiV2 checkpoint: {fp}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_sha, git_dirty = _git_provenance(_REPO_DIR)

    data_specs = [
        ("paired_hl_6cdr", Path(args.paired_dir)),
        ("vhh_3cdr", Path(args.vhh_dir)),
    ]
    caches = load_antiberty_caches([p for _, p in data_specs])

    datasets = {}
    dataloaders = {}
    native_maps: dict[str, dict[str, float]] = {}
    all_rows: list[dict] = []

    for ds_name, ds_dir in data_specs:
        ds = AntibodyComplexDataset(
            ds_dir,
            split="test",
            crop_radius=25.0,
            max_ag_residues=512,
            antiberty_caches=caches,
            preload=True,
        )
        datasets[ds_name] = ds
        dataloaders[ds_name] = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_complex_batch
        )

        # Native ground-truth reference
        nat_raw = _extract_native_records(ds)
        nat_records = [{"seq_id": f"{r['sample_id']}__s0", **r} for r in nat_raw]
        if ds_name == "paired_hl_6cdr":
            nat_sum, nat_map = _score_paired_abnativ(nat_records, ncpu=args.ncpu)
        else:
            nat_sum, nat_map = _score_vhh_abnativ(nat_records, ncpu=args.ncpu)
        native_maps[ds_name] = nat_map
        row = {
            "model_name": "native",
            "dataset": ds_name,
            "temperature": 0.0,
            "num_samples_per_complex": 1,
            "sampled_cdr_aar": 1.0,
            "sampled_h3_aar": 1.0,
            "pairwise_cdr_diversity": 0.0,
            **nat_sum,
            "checkpoint": "native_test_set",
        }
        all_rows.append(row)
        print(
            f"[native | {ds_name}] scored={nat_sum['n_anarci_scored']}/{nat_sum['n_total_seqs']} "
            f"abnativ={nat_sum['abnativ_overall_mean']:.4f} pass0.8={nat_sum['abnativ_pass_080_rate']:.4f}",
            flush=True,
        )

    for model_name, model_kind, ckpt in DEFAULT_MODELS:
        model, dec_mode = load_model_for_eval(model_kind, ckpt, device=device)
        for ds_name, _ in data_specs:
            dl = dataloaders[ds_name]
            nat_map = native_maps[ds_name]
            for temp in args.temperatures:
                sampled_rows, s_metrics = _sample_designs_for_model(
                    model=model,
                    dec_mode=dec_mode,
                    dataloader=dl,
                    device=device,
                    temperature=float(temp),
                    num_samples=int(args.num_samples),
                    base_seed=int(args.seed),
                )
                if ds_name == "paired_hl_6cdr":
                    ab_sum, _ = _score_paired_abnativ(sampled_rows, ncpu=args.ncpu, native_scores_by_sample=nat_map)
                else:
                    ab_sum, _ = _score_vhh_abnativ(sampled_rows, ncpu=args.ncpu, native_scores_by_sample=nat_map)

                row = {
                    "model_name": model_name,
                    "dataset": ds_name,
                    "temperature": float(temp),
                    "num_samples_per_complex": int(args.num_samples),
                    **s_metrics,
                    **ab_sum,
                    "checkpoint": ckpt,
                }
                all_rows.append(row)
                print(
                    f"[{model_name} | {ds_name} | T={temp}] "
                    f"ANARCI={ab_sum['anarci_annotatable_rate']*100:.2f}% "
                    f"AbNatiV={ab_sum['abnativ_overall_mean']:.4f} "
                    f"dNat={ab_sum['delta_vs_native_mean']:+.4f} "
                    f"pass0.8={ab_sum['abnativ_pass_080_rate']*100:.2f}% "
                    f"CDR3={ab_sum['cdr3_h_mean']:.4f} "
                    f"AAR={s_metrics['sampled_cdr_aar']*100:.2f}%",
                    flush=True,
                )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    out_json = Path(args.out_json)
    payload = {
        "provenance": {
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "seed": int(args.seed),
            "num_samples_per_complex": int(args.num_samples),
            "temperatures": [float(t) for t in args.temperatures],
            "abnativ_models_dir": str(PRETRAINED_MODELS_DIR),
            "paired_scorer": "VPaired2 (vpaired2_model.ckpt)",
            "vhh_scorer": "VHH2 (vhh2_model.ckpt)",
        },
        "rows": all_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(all_rows)} rows -> {out_csv} & {out_json}", flush=True)


if __name__ == "__main__":
    main()

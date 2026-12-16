"""CLI evaluation entrypoint for Vanilla ProteinMPNN, AbMPNN, and FiLM-MPNN v2 checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from abdev.eval.metrics import evaluate_dataset_suite, load_model_for_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate antibody CDR design models on SAbDab2 test sets.")
    parser.add_argument("--model_name", required=True, help="Identifier used for output JSON/CSV rows.")
    parser.add_argument("--model_kind", required=True, choices=["vanilla_mpnn", "abmpnn", "film_mpnn"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--data_dirs",
        nargs="+",
        default=[
            "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/data/paired_hl_6cdr",
            "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/data/vhh_3cdr",
        ],
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--crop_radius", type=float, default=25.0)
    parser.add_argument("--max_ag_residues", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_full_length", action="store_true")
    parser.add_argument("--skip_temp_sweep", action="store_true")
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5, 0.8])
    parser.add_argument("--num_samples", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, dec_mode = load_model_for_eval(args.model_kind, args.checkpoint, device=device)

    all_results: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for d in args.data_dirs:
        d_path = Path(d)
        res = evaluate_dataset_suite(
            model=model,
            data_dir=d_path,
            split=args.split,
            device=device,
            decoding_mode=dec_mode,
            crop_radius=args.crop_radius,
            max_ag_residues=args.max_ag_residues,
            batch_size=args.batch_size,
            num_seeds=args.num_seeds,
            base_seed=args.seed,
            temperatures=tuple(args.temperatures),
            num_samples=args.num_samples,
            run_full_length_check=not args.skip_full_length,
            run_temp_sweep=not args.skip_temp_sweep,
        )
        all_results[d_path.name] = res

        tf = res["teacher_forcing_plus_ag"]
        da = res["delta_ag"]
        fl = res["full_length_consistency"] or {}
        csv_rows.append({
            "model_name": args.model_name,
            "model_kind": args.model_kind,
            "dataset": d_path.name,
            "split": args.split,
            "num_complexes": tf["num_complexes"],
            "macro_cdr_nll": tf["macro_cdr_nll"],
            "token_cdr_ppl": tf["token_cdr_ppl"],
            "token_cdr_aar": tf["token_cdr_aar"],
            "macro_cdr_aar": tf["macro_cdr_aar"],
            "h1_aar": tf["per_cdr_aar"].get("H1"),
            "h2_aar": tf["per_cdr_aar"].get("H2"),
            "h3_aar": tf["per_cdr_aar"].get("H3"),
            "l1_aar": tf["per_cdr_aar"].get("L1"),
            "l2_aar": tf["per_cdr_aar"].get("L2"),
            "l3_aar": tf["per_cdr_aar"].get("L3"),
            "interface_cdr_aar": tf["interface_cdr_aar"],
            "non_interface_cdr_aar": tf["non_interface_cdr_aar"],
            "unseen_ag_cdr_aar": tf["unseen_ag_cdr_aar"],
            "scfv_cdr_aar": tf["scfv_cdr_aar"],
            "delta_ag_cdr_aar": da["delta_cdr_aar"],
            "delta_ag_h3_aar": da["delta_h3_aar"],
            "delta_ag_interface_aar": da["delta_interface_aar"],
            "crop_minus_full_aar": fl.get("crop_minus_full_cdr_aar"),
        })

    json_path = out_dir / f"{args.model_name}_eval.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)

    csv_path = out_dir / f"{args.model_name}_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"Saved evaluation JSON -> {json_path}")
    print(json.dumps(csv_rows, indent=2), flush=True)


if __name__ == "__main__":
    main()

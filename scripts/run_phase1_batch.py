"""Run a batch of Phase 1 configs sequentially sharing AntiBERTy caches & preloaded datasets."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from abdev.data.dataset import AntibodyComplexDataset, collate_complex_batch, load_antiberty_caches
from abdev.eval.metrics import evaluate_dataset_suite, load_model_for_eval
from abdev.models.film_mpnn import FiLMProteinMPNN
from abdev.train.trainer import set_global_seed, train_phase1
from train_phase1 import load_yaml_with_base


def _sweep_entry(temp_sweep: list[dict] | None, target_t: float) -> dict:
    if not temp_sweep:
        return {}
    for row in temp_sweep:
        if abs(float(row["temperature"]) - target_t) < 1e-6:
            return row
    return {}


def _build_csv_rows(
    model_name: str,
    film_layers_str: str,
    freeze_mpnn: bool | str,
    trainable_params: int | str,
    best_epoch: int | str,
    eval_blob: dict,
    run_dir: str,
) -> list[dict]:
    rows: list[dict] = []
    for ds_name, res in eval_blob.items():
        tf = res["teacher_forcing_plus_ag"]
        da = res["delta_ag"]
        t01 = _sweep_entry(res.get("temperature_sweep"), 0.1)
        t05 = _sweep_entry(res.get("temperature_sweep"), 0.5)
        rows.append({
            "model_name": model_name,
            "film_layers": film_layers_str,
            "freeze_mpnn": freeze_mpnn,
            "trainable_params": trainable_params,
            "best_epoch": best_epoch,
            "dataset": ds_name,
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
            "t01_sample_aar": t01.get("sample_cdr_aar_token"),
            "t01_h3_aar": t01.get("sample_h3_aar"),
            "t01_diversity": t01.get("pairwise_cdr_diversity"),
            "t05_sample_aar": t05.get("sample_cdr_aar_token"),
            "t05_diversity": t05.get("pairwise_cdr_diversity"),
            "run_dir": run_dir,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Phase 1 ablation batch sequentially on GPU.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument(
        "--results_dir",
        default="/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo/results/phase1_mpnn",
    )
    parser.add_argument(
        "--summary_csv",
        default="/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo/results/phase1_mpnn/batch_a_comparison.csv",
    )
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent.parent
    results_dir = Path(args.results_dir)
    ablations_dir = results_dir / "ablations"
    ablations_dir.mkdir(parents=True, exist_ok=True)

    cfg_items: list[tuple[Path, dict]] = []
    all_dirs: set[str] = set()
    for cfg_str in args.configs:
        cp = Path(cfg_str).resolve()
        cfg = load_yaml_with_base(cp)
        cfg_items.append((cp, cfg))
        for key in ("data_dirs", "eval_data_dirs"):
            val = cfg.get(key, [])
            if isinstance(val, str):
                all_dirs.add(val)
            else:
                all_dirs.update(val)

    print(f"Loading shared AntiBERTy FP16 caches from {len(all_dirs)} directories ...", flush=True)
    shared_caches = load_antiberty_caches(sorted(all_dirs))
    print(f"Loaded {len(shared_caches)} shared AntiBERTy embeddings.", flush=True)

    dataset_cache: dict[tuple, tuple[AntibodyComplexDataset, AntibodyComplexDataset]] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_rows: list[dict] = []
    # Prepend zero-shot baselines if available
    for base_name, eval_file, ckpt_ref in (
        ("vanilla_mpnn", results_dir / "vanilla_mpnn_eval.json", "v_48_020.pt"),
        ("abmpnn", results_dir / "abmpnn_eval.json", "abmpnn.pt"),
    ):
        if eval_file.exists():
            eval_blob = json.loads(eval_file.read_text(encoding="utf-8"))
            summary_rows.extend(
                _build_csv_rows(base_name, "baseline", True, 0, "zeroshot", eval_blob, ckpt_ref)
            )

    for idx, (cp, cfg) in enumerate(cfg_items, start=1):
        exp_name = str(cfg.get("exp_name") or cp.stem)
        out_eval_json = ablations_dir / f"{exp_name}_eval.json"
        out_train_json = ablations_dir / f"{exp_name}_train_summary.json"
        rel_cfg = str(cp.relative_to(repo_dir)) if cp.is_relative_to(repo_dir) else str(cp)

        if args.skip_existing and out_eval_json.exists() and out_train_json.exists():
            print(f"\n[{idx}/{len(cfg_items)}] Skipping existing {exp_name} ...", flush=True)
            train_sum = json.loads(out_train_json.read_text(encoding="utf-8"))
            test_results = json.loads(out_eval_json.read_text(encoding="utf-8"))
            summary_rows.extend(
                _build_csv_rows(
                    model_name=exp_name,
                    film_layers_str=",".join(cfg.get("film_layers", [])) or "none",
                    freeze_mpnn=bool(cfg.get("freeze_mpnn", False)),
                    trainable_params=train_sum.get("trainable_params", ""),
                    best_epoch=train_sum.get("best_epoch", ""),
                    eval_blob=test_results,
                    run_dir=train_sum.get("run_dir", ""),
                )
            )
            continue

        set_global_seed(int(cfg.get("seed", 42)))
        data_dirs = [cfg["data_dirs"]] if isinstance(cfg["data_dirs"], str) else list(cfg["data_dirs"])
        ds_key = (
            tuple(data_dirs),
            float(cfg.get("crop_radius", 25.0)),
            int(cfg.get("max_ag_residues", 512)),
            bool(cfg.get("drop_antigen", False)),
            cfg.get("max_train_samples"),
            cfg.get("max_val_samples"),
            bool(cfg.get("preload", True)),
        )
        if ds_key not in dataset_cache:
            print(f"\nPreloading datasets for {data_dirs} ...", flush=True)
            tr_ds = AntibodyComplexDataset(
                data_dirs=data_dirs,
                split="train",
                crop_radius=float(cfg.get("crop_radius", 25.0)),
                max_ag_residues=int(cfg.get("max_ag_residues", 512)),
                drop_antigen=bool(cfg.get("drop_antigen", False)),
                antiberty_caches=shared_caches,
                max_samples=cfg.get("max_train_samples"),
                preload=bool(cfg.get("preload", True)),
            )
            va_ds = AntibodyComplexDataset(
                data_dirs=data_dirs,
                split="val",
                crop_radius=float(cfg.get("crop_radius", 25.0)),
                max_ag_residues=int(cfg.get("max_ag_residues", 512)),
                drop_antigen=False,
                antiberty_caches=shared_caches,
                max_samples=cfg.get("max_val_samples"),
                preload=bool(cfg.get("preload", True)),
            )
            dataset_cache[ds_key] = (tr_ds, va_ds)
        train_ds, val_ds = dataset_cache[ds_key]

        batch_size = int(cfg.get("batch_size", 8))
        eval_batch_size = int(cfg.get("eval_batch_size", 16))
        num_workers = int(cfg.get("num_workers", 0))
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_complex_batch,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_complex_batch,
        )

        model = FiLMProteinMPNN(
            num_letters=21,
            node_features=int(cfg.get("hidden_dim", 128)),
            edge_features=int(cfg.get("hidden_dim", 128)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_encoder_layers=int(cfg.get("num_encoder_layers", 3)),
            num_decoder_layers=int(cfg.get("num_decoder_layers", 3)),
            k_neighbors=int(cfg.get("k_neighbors", 48)),
            augment_eps=float(cfg.get("augment_eps", 0.1)),
            dropout=float(cfg.get("dropout", 0.1)),
            bert_dim=int(cfg.get("bert_dim", 512)),
            film_hidden_dim=int(cfg.get("film_hidden_dim", 64)),
            film_scale_gamma=float(cfg.get("film_scale_gamma", 0.5)),
            film_scale_beta=float(cfg.get("film_scale_beta", 0.5)),
            film_layers=tuple(cfg.get("film_layers", ())),
            freeze_mpnn=bool(cfg.get("freeze_mpnn", False)),
            decoding_mode=str(cfg.get("decoding_mode", "random")),
        )
        model.load_pretrained_mpnn(cfg["pretrained_ckpt"])
        model.to(device)

        runs_root = Path(cfg.get("runs_root", "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/runs/phase1_mpnn"))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = runs_root / f"{stamp}_{exp_name}"

        print(
            f"\n=== [{idx}/{len(cfg_items)}] {exp_name} | film_layers={model.film_layers} "
            f"| freeze_mpnn={model.freeze_mpnn} | trainable={model.count_trainable_parameters():,} ===",
            flush=True,
        )
        train_sum = train_phase1(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            output_dir=output_dir,
            cfg=cfg,
            device=device,
            repo_dir=repo_dir,
            run_command=f"python scripts/run_phase1_batch.py --configs {rel_cfg}",
        )
        train_sum["run_dir"] = str(output_dir)

        best_model, dec_mode = load_model_for_eval("film_mpnn", output_dir / "best.pt", device)
        eval_dirs = cfg.get("eval_data_dirs", data_dirs)
        if isinstance(eval_dirs, str):
            eval_dirs = [eval_dirs]
        test_results: dict[str, dict] = {}
        for ed in eval_dirs:
            ed_path = Path(ed)
            print(f"  Evaluating {exp_name} on {ed_path.name}/test ...", flush=True)
            test_results[ed_path.name] = evaluate_dataset_suite(
                model=best_model,
                data_dir=ed_path,
                split="test",
                device=device,
                decoding_mode=dec_mode,
                crop_radius=float(cfg.get("crop_radius", 25.0)),
                max_ag_residues=int(cfg.get("max_ag_residues", 512)),
                batch_size=eval_batch_size,
                num_seeds=3,
                base_seed=int(cfg.get("seed", 42)),
                run_full_length_check=False,
                run_temp_sweep=True,
                antiberty_caches=shared_caches,
            )

        with open(output_dir / "test_eval.json", "w", encoding="utf-8") as fh:
            json.dump(test_results, fh, indent=2)
        with open(out_train_json, "w", encoding="utf-8") as fh:
            json.dump(train_sum, fh, indent=2)
        with open(out_eval_json, "w", encoding="utf-8") as fh:
            json.dump(test_results, fh, indent=2)

        summary_rows.extend(
            _build_csv_rows(
                model_name=exp_name,
                film_layers_str=",".join(cfg.get("film_layers", [])) or "none",
                freeze_mpnn=bool(cfg.get("freeze_mpnn", False)),
                trainable_params=train_sum["trainable_params"],
                best_epoch=train_sum["best_epoch"],
                eval_blob=test_results,
                run_dir=str(output_dir),
            )
        )

    csv_path = Path(args.summary_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    print(f"\nSaved batch comparison CSV ({len(summary_rows)} rows) -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()

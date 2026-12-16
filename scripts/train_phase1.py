"""CLI entrypoint to train Phase 1 FiLM-MPNN v2 models and ablations."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from abdev.data.dataset import AntibodyComplexDataset, collate_complex_batch, load_antiberty_caches
from abdev.eval.metrics import evaluate_dataset_suite, load_model_for_eval
from abdev.models.film_mpnn import FiLMProteinMPNN
from abdev.train.trainer import set_global_seed, train_phase1


def load_yaml_with_base(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    base_ref = cfg.pop("_base_", None)
    if base_ref:
        base_cfg = load_yaml_with_base(config_path.parent / base_ref)
        base_cfg.update(cfg)
        cfg = base_cfg
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 FiLM-MPNN v2 model.")
    parser.add_argument("--config", required=True, help="Path to YAML config under configs/phase1/.")
    parser.add_argument("--run_name", default=None, help="Optional override for output run directory name.")
    parser.add_argument("--eval_test_after_train", action="store_true", help="Run full test eval after training.")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = load_yaml_with_base(cfg_path)
    set_global_seed(int(cfg.get("seed", 42)))

    repo_dir = Path(__file__).resolve().parent.parent
    runs_root = Path(cfg.get("runs_root", "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/runs/phase1_mpnn"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = args.run_name or cfg.get("exp_name") or cfg_path.stem
    output_dir = runs_root / f"{stamp}_{exp_name}"

    data_dirs = cfg["data_dirs"]
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    cache_map = load_antiberty_caches(data_dirs)

    train_ds = AntibodyComplexDataset(
        data_dirs=data_dirs,
        split="train",
        crop_radius=float(cfg.get("crop_radius", 25.0)),
        max_ag_residues=int(cfg.get("max_ag_residues", 512)),
        drop_antigen=bool(cfg.get("drop_antigen", False)),
        antiberty_caches=cache_map,
        max_samples=cfg.get("max_train_samples"),
        preload=bool(cfg.get("preload", False)),
    )
    val_ds = AntibodyComplexDataset(
        data_dirs=data_dirs,
        split="val",
        crop_radius=float(cfg.get("crop_radius", 25.0)),
        max_ag_residues=int(cfg.get("max_ag_residues", 512)),
        drop_antigen=False,
        antiberty_caches=cache_map,
        max_samples=cfg.get("max_val_samples"),
        preload=bool(cfg.get("preload", False)),
    )

    batch_size = int(cfg.get("batch_size", 8))
    eval_batch_size = int(cfg.get("eval_batch_size", 16))
    num_workers = int(cfg.get("num_workers", 2))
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    print(
        f"[{exp_name}] device={device} train={len(train_ds)} val={len(val_ds)} "
        f"film_layers={model.film_layers} freeze_mpnn={model.freeze_mpnn} "
        f"trainable={model.count_trainable_parameters():,}/{model.count_total_parameters():,}",
        flush=True,
    )

    run_cmd = f"python scripts/train_phase1.py --config {args.config}"
    summary = train_phase1(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=output_dir,
        cfg=cfg,
        device=device,
        repo_dir=repo_dir,
        run_command=run_cmd,
    )

    if args.eval_test_after_train and (output_dir / "best.pt").exists():
        best_model, dec_mode = load_model_for_eval("film_mpnn", output_dir / "best.pt", device)
        eval_dirs = cfg.get("eval_data_dirs", data_dirs)
        if isinstance(eval_dirs, str):
            eval_dirs = [eval_dirs]
        eval_cache_map = load_antiberty_caches(eval_dirs)
        test_results = {}
        for ed in eval_dirs:
            ed_path = Path(ed)
            res = evaluate_dataset_suite(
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
                antiberty_caches=eval_cache_map,
            )
            test_results[ed_path.name] = res
        with open(output_dir / "test_eval.json", "w", encoding="utf-8") as fh:
            json.dump(test_results, fh, indent=2)
        summary["test_eval_path"] = str(output_dir / "test_eval.json")

    print(json.dumps({"output_dir": str(output_dir), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Evaluation suite: +Ag/-Ag Teacher Forcing, full-length consistency, and T-diversity curves."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader

from abdev.data.dataset import AntibodyComplexDataset, collate_complex_batch, load_antiberty_caches
from abdev.models.film_mpnn import FiLMProteinMPNN
from abdev.models.protein_mpnn import UNK_AA_IDX, ProteinMPNN
from abdev.train.trainer import _move_batch_to_device, evaluate_teacher_forcing


def _sample_model(
    model: torch.nn.Module,
    batch: dict,
    randn: torch.Tensor,
    temperature: float,
    decoding_mode: str = "random",
    antiberty_encoder=None,
) -> dict[str, torch.Tensor]:
    if isinstance(model, FiLMProteinMPNN):
        bert_features = batch["bert_features"]
        if bert_features is None and len(model.film_generators) > 0:
            if antiberty_encoder is None:
                raise RuntimeError("bert_features missing and no antiberty_encoder provided")
            bert_features = antiberty_encoder.encode_complex_batch(
                batch["h_masked_seq"],
                batch["l_masked_seq"],
                batch["has_light_chain"],
                batch["lengths"],
                device=batch["coords"].device,
            )
        return model.sample(
            X=batch["coords"],
            S_true=batch["seq_labels"],
            mask=batch["mask"],
            chain_M=batch["design_mask"],
            residue_idx=batch["residue_idx"],
            chain_encoding_all=batch["chain_encoding"],
            bert_features=bert_features,
            ab_mask=batch["ab_mask"],
            randn=randn,
            temperature=temperature,
            greedy=False,
            omit_unk=True,
            decoding_mode=decoding_mode,
        )
    return model.sample(
        X=batch["coords"],
        S_true=batch["seq_labels"],
        mask=batch["mask"],
        chain_M=batch["design_mask"],
        residue_idx=batch["residue_idx"],
        chain_encoding_all=batch["chain_encoding"],
        randn=randn,
        temperature=temperature,
        greedy=False,
        omit_unk=True,
        decoding_mode=decoding_mode,
    )


@torch.no_grad()
def evaluate_temperature_sweep(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    temperatures: Iterable[float] = (0.1, 0.2, 0.3, 0.5, 0.8),
    num_samples: int = 5,
    base_seed: int = 42,
    decoding_mode: str = "random",
    antiberty_encoder=None,
) -> list[dict]:
    """Run autoregressive sampling across temperatures to measure CDR AAR and pairwise diversity."""
    model.eval()
    results: list[dict] = []

    for temp in temperatures:
        t_val = float(temp)
        cdr_corr = 0
        cdr_tot = 0
        h3_corr = 0
        h3_tot = 0
        iface_corr = 0
        iface_tot = 0
        unk_count = 0

        macro_aars: list[float] = []
        diversities: list[float] = []
        unique_fracs: list[float] = []

        # Per-complex sample collector
        complex_samples: dict[str, list[tuple[int, ...]]] = {}

        for batch_idx, raw_batch in enumerate(dataloader):
            batch = _move_batch_to_device(raw_batch, device)
            design_mask = batch["design_mask"] > 0.5
            h3_mask = (batch["cdr_region_id"] == 3) & design_mask
            iface_mask = (batch["interface_cdr_mask"] > 0.5) & design_mask
            seq_labels = batch["seq_labels"]
            bsz = seq_labels.shape[0]

            for s_idx in range(num_samples):
                gen = torch.Generator(device=device)
                gen.manual_seed(int(base_seed + s_idx * 4099 + batch_idx * 97))
                randn = torch.randn(batch["mask"].shape, generator=gen, device=device, dtype=torch.float32)

                # Multinomial draw uses global CUDA/CPU RNG; seed cleanly per sample step
                torch.manual_seed(int(base_seed + s_idx * 4099 + batch_idx * 97 + round(t_val * 100)))
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(int(base_seed + s_idx * 4099 + batch_idx * 97 + round(t_val * 100)))

                out = _sample_model(
                    model, batch, randn=randn, temperature=t_val,
                    decoding_mode=decoding_mode, antiberty_encoder=antiberty_encoder,
                )
                pred_s = out["S"]

                unk_count += int(((pred_s == UNK_AA_IDX) & design_mask).sum().item())
                cdr_corr += int(((pred_s == seq_labels) & design_mask).sum().item())
                cdr_tot += int(design_mask.sum().item())
                if h3_mask.any():
                    h3_corr += int(((pred_s == seq_labels) & h3_mask).sum().item())
                    h3_tot += int(h3_mask.sum().item())
                if iface_mask.any():
                    iface_corr += int(((pred_s == seq_labels) & iface_mask).sum().item())
                    iface_tot += int(iface_mask.sum().item())

                for b in range(bsz):
                    dm_b = design_mask[b]
                    n_cdr = int(dm_b.sum().item())
                    if n_cdr == 0:
                        continue
                    pred_vec = tuple(pred_s[b, dm_b].cpu().tolist())
                    true_vec = seq_labels[b, dm_b]
                    aar_b = float((pred_s[b, dm_b] == true_vec).float().mean().item())
                    macro_aars.append(aar_b)
                    sid = f"{batch['modality'][b]}::{batch['sample_id'][b]}"
                    complex_samples.setdefault(sid, []).append(pred_vec)

        if unk_count != 0:
            raise AssertionError(f"Detected {unk_count} UNK predictions during omit_unk sampling at T={t_val}")

        for seqs in complex_samples.values():
            m = len(seqs)
            if m < 2:
                continue
            unique_fracs.append(len(set(seqs)) / float(m))
            l_seq = len(seqs[0])
            pair_dists = []
            for i in range(m):
                for j in range(i + 1, m):
                    matches = sum(1 for a, b in zip(seqs[i], seqs[j]) if a == b)
                    pair_dists.append(1.0 - matches / float(l_seq))
            diversities.append(sum(pair_dists) / float(len(pair_dists)))

        results.append({
            "temperature": round(t_val, 3),
            "num_samples": num_samples,
            "num_complexes": len(complex_samples),
            "sample_cdr_aar_token": round(cdr_corr / max(1, cdr_tot), 6),
            "sample_cdr_aar_macro": round(sum(macro_aars) / max(1, len(macro_aars)), 6),
            "sample_h3_aar": round(h3_corr / max(1, h3_tot), 6) if h3_tot > 0 else None,
            "sample_interface_aar": round(iface_corr / max(1, iface_tot), 6) if iface_tot > 0 else None,
            "pairwise_cdr_diversity": round(sum(diversities) / max(1, len(diversities)), 6) if diversities else 0.0,
            "unique_cdr_fraction": round(sum(unique_fracs) / max(1, len(unique_fracs)), 6) if unique_fracs else 1.0,
        })

    return results


def load_model_for_eval(
    model_kind: str,
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
    """Load vanilla_mpnn, abmpnn, or trained film_mpnn checkpoint in clean eval mode."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if model_kind in ("vanilla_mpnn", "abmpnn"):
        model = ProteinMPNN(
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            vocab=21,
            k_neighbors=48,
            augment_eps=0.0,
            dropout=0.0,
        )
        sd = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        return model, "random"

    if model_kind == "film_mpnn":
        cfg = ckpt.get("config", {})
        film_layers = tuple(cfg.get("film_layers", ("enc0",)))
        model = FiLMProteinMPNN(
            num_letters=21,
            node_features=int(cfg.get("hidden_dim", 128)),
            edge_features=int(cfg.get("hidden_dim", 128)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_encoder_layers=int(cfg.get("num_encoder_layers", 3)),
            num_decoder_layers=int(cfg.get("num_decoder_layers", 3)),
            k_neighbors=int(cfg.get("k_neighbors", 48)),
            augment_eps=0.0,
            dropout=0.0,
            bert_dim=int(cfg.get("bert_dim", 512)),
            film_hidden_dim=int(cfg.get("film_hidden_dim", 64)),
            film_scale_gamma=float(cfg.get("film_scale_gamma", 0.5)),
            film_scale_beta=float(cfg.get("film_scale_beta", 0.5)),
            film_layers=film_layers,
            freeze_mpnn=bool(cfg.get("freeze_mpnn", False)),
            decoding_mode=str(cfg.get("decoding_mode", "random")),
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.to(device).eval()
        return model, str(cfg.get("decoding_mode", "random"))

    raise ValueError(f"Unknown model_kind: {model_kind}")


def evaluate_dataset_suite(
    model: torch.nn.Module,
    data_dir: Path,
    split: str,
    device: torch.device,
    decoding_mode: str = "random",
    crop_radius: float = 25.0,
    max_ag_residues: int = 512,
    batch_size: int = 16,
    num_seeds: int = 3,
    base_seed: int = 42,
    temperatures: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 0.8),
    num_samples: int = 5,
    run_full_length_check: bool = True,
    run_temp_sweep: bool = True,
    antiberty_caches: dict | None = None,
) -> dict:
    """Evaluate +Ag cropped, -Ag delta, full-length cropping consistency, and T sweep."""
    if antiberty_caches is None and isinstance(model, FiLMProteinMPNN) and len(model.film_generators) > 0:
        antiberty_caches = load_antiberty_caches(data_dir)

    ds_plus = AntibodyComplexDataset(
        data_dirs=data_dir,
        split=split,
        crop_radius=crop_radius,
        max_ag_residues=max_ag_residues,
        drop_antigen=False,
        antiberty_caches=antiberty_caches,
    )
    dl_plus = DataLoader(
        ds_plus, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_complex_batch
    )
    tf_plus = evaluate_teacher_forcing(
        model, dl_plus, device=device, num_seeds=num_seeds, base_seed=base_seed, decoding_mode=decoding_mode
    )

    ds_minus = AntibodyComplexDataset(
        data_dirs=data_dir,
        split=split,
        crop_radius=crop_radius,
        max_ag_residues=max_ag_residues,
        drop_antigen=True,
        antiberty_caches=antiberty_caches,
    )
    dl_minus = DataLoader(
        ds_minus, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_complex_batch
    )
    tf_minus = evaluate_teacher_forcing(
        model, dl_minus, device=device, num_seeds=num_seeds, base_seed=base_seed, decoding_mode=decoding_mode
    )

    def _diff(a: float | None, b: float | None) -> float | None:
        return round(a - b, 6) if (a is not None and b is not None) else None

    delta_ag = {
        "delta_cdr_aar": _diff(tf_plus["token_cdr_aar"], tf_minus["token_cdr_aar"]),
        "delta_h3_aar": _diff(tf_plus["per_cdr_aar"].get("H3"), tf_minus["per_cdr_aar"].get("H3")),
        "delta_interface_aar": _diff(tf_plus["interface_cdr_aar"], tf_minus["interface_cdr_aar"]),
        "delta_non_interface_aar": _diff(tf_plus["non_interface_cdr_aar"], tf_minus["non_interface_cdr_aar"]),
        "delta_cdr_nll": _diff(tf_minus["macro_cdr_nll"], tf_plus["macro_cdr_nll"]),
    }

    full_check = None
    if run_full_length_check:
        ds_full = AntibodyComplexDataset(
            data_dirs=data_dir,
            split=split,
            crop_radius=None,
            max_ag_residues=None,
            drop_antigen=False,
            antiberty_caches=antiberty_caches,
        )
        dl_full = DataLoader(
            ds_full, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_complex_batch
        )
        tf_full = evaluate_teacher_forcing(
            model, dl_full, device=device, num_seeds=num_seeds, base_seed=base_seed, decoding_mode=decoding_mode
        )
        full_check = {
            "full_token_cdr_aar": tf_full["token_cdr_aar"],
            "full_h3_aar": tf_full["per_cdr_aar"].get("H3"),
            "full_interface_cdr_aar": tf_full["interface_cdr_aar"],
            "crop_minus_full_cdr_aar": _diff(tf_plus["token_cdr_aar"], tf_full["token_cdr_aar"]),
            "crop_minus_full_h3_aar": _diff(tf_plus["per_cdr_aar"].get("H3"), tf_full["per_cdr_aar"].get("H3")),
        }

    temp_sweep = None
    if run_temp_sweep and temperatures:
        temp_sweep = evaluate_temperature_sweep(
            model,
            dl_plus,
            device=device,
            temperatures=temperatures,
            num_samples=num_samples,
            base_seed=base_seed,
            decoding_mode=decoding_mode,
        )

    return {
        "dataset": data_dir.name,
        "split": split,
        "teacher_forcing_plus_ag": tf_plus,
        "teacher_forcing_minus_ag": tf_minus,
        "delta_ag": delta_ag,
        "full_length_consistency": full_check,
        "temperature_sweep": temp_sweep,
    }

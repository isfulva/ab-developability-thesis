"""PyTorch Dataset and dynamic antigen cropping DataLoader for paired H+L and VHH complexes."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset


def crop_antigen_indices(
    coords: torch.Tensor,
    mask: torch.Tensor,
    chain_labels: torch.Tensor,
    crop_radius: float | None = 25.0,
    max_ag_residues: int | None = 512,
    drop_antigen: bool = False,
) -> torch.Tensor:
    """Select all Fv indices plus antigen residues within crop_radius (capped at max_ag_residues)."""
    ab_idx = torch.where(chain_labels < 2)[0]
    if drop_antigen:
        return ab_idx
    if crop_radius is None:
        return torch.arange(coords.shape[0], dtype=torch.long)

    ab_valid = torch.where((chain_labels < 2) & (mask > 0.5))[0]
    ag_valid = torch.where((chain_labels == 2) & (mask > 0.5))[0]
    if len(ab_valid) == 0 or len(ag_valid) == 0:
        return ab_idx

    ab_ca = coords[ab_valid, 1, :]
    ag_ca = coords[ag_valid, 1, :]
    min_dists = torch.cdist(ag_ca, ab_ca).min(dim=1).values

    keep_rel = torch.where(min_dists <= float(crop_radius))[0]
    if max_ag_residues is not None and len(keep_rel) > int(max_ag_residues):
        top_rel = torch.topk(min_dists[keep_rel], int(max_ag_residues), largest=False).indices
        keep_rel = keep_rel[top_rel]

    kept_ag_idx = torch.sort(ag_valid[keep_rel]).values
    return torch.cat([ab_idx, kept_ag_idx], dim=0)


def compute_interface_cdr_mask(
    coords: torch.Tensor,
    mask: torch.Tensor,
    chain_labels: torch.Tensor,
    cdr_mask: torch.Tensor,
    interface_cutoff: float = 8.0,
) -> torch.Tensor:
    """Compute binary CDR interface mask (CA <= interface_cutoff A of any valid antigen CA) before cropping."""
    out = torch.zeros_like(cdr_mask, dtype=torch.float32)
    ag_valid = torch.where((chain_labels == 2) & (mask > 0.5))[0]
    cdr_valid = torch.where((cdr_mask > 0.5) & (mask > 0.5))[0]
    if len(ag_valid) == 0 or len(cdr_valid) == 0:
        return out

    min_dists = torch.cdist(coords[cdr_valid, 1, :], coords[ag_valid, 1, :]).min(dim=1).values
    hits = cdr_valid[min_dists <= float(interface_cutoff)]
    out[hits] = 1.0
    return out


def load_antiberty_caches(data_dirs: str | Path | Iterable[str | Path]) -> dict[tuple[str, str], dict]:
    """Load precomputed antiberty_cache_fp16.pt files keyed by (modality, sample_id)."""
    dirs = [Path(data_dirs)] if isinstance(data_dirs, (str, Path)) else [Path(d) for d in data_dirs]
    merged: dict[tuple[str, str], dict] = {}
    for d in dirs:
        cache_path = d / "antiberty_cache_fp16.pt"
        if not cache_path.exists():
            continue
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        for key, val in blob.items():
            if isinstance(key, tuple) and len(key) == 2:
                merged[key] = val
            else:
                mod = val.get("modality", "paired_hl" if val.get("l") is not None else "vhh")
                merged[(mod, str(key))] = val
    return merged


class AntibodyComplexDataset(Dataset):
    """Unified dataset supporting paired H+L, scFv, and VHH complexes with dynamic antigen cropping."""

    def __init__(
        self,
        data_dirs: str | Path | Iterable[str | Path],
        split: str,
        crop_radius: float | None = 25.0,
        max_ag_residues: int | None = 512,
        drop_antigen: bool = False,
        interface_cutoff: float = 8.0,
        antiberty_caches: dict[tuple[str, str], dict] | None = None,
        max_samples: int | None = None,
        preload: bool = False,
    ) -> None:
        super().__init__()
        self.data_dirs = (
            [Path(data_dirs)]
            if isinstance(data_dirs, (str, Path))
            else [Path(d) for d in data_dirs]
        )
        self.split = str(split)
        self.crop_radius = crop_radius
        self.max_ag_residues = max_ag_residues
        self.drop_antigen = bool(drop_antigen)
        self.interface_cutoff = float(interface_cutoff)
        self.antiberty_caches = antiberty_caches
        self.preload = bool(preload)

        self.entries: list[dict] = []
        for root in self.data_dirs:
            manifest_path = root / "manifest.csv"
            if not manifest_path.exists():
                raise FileNotFoundError(f"Missing manifest.csv in {root}")
            with open(manifest_path, "r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["split"] != self.split:
                        continue
                    self.entries.append({
                        "sample_id": row["sample_id"],
                        "pdb_id": row["pdb_id"],
                        "modality": row["modality"],
                        "has_light_chain": bool(int(row["has_light_chain"])),
                        "is_scfv": bool(int(row["is_scfv"])),
                        "is_unseen_antigen": bool(int(row["is_unseen_antigen"])),
                        "is_post2024_strict": bool(int(row["is_post2024_strict"])),
                        "pt_path": root / row["pt_relpath"],
                    })

        if max_samples is not None:
            self.entries = self.entries[:int(max_samples)]

        self._preloaded: list[dict] | None = None
        if self.preload:
            self._preloaded = [self._load_cropped_item(i) for i in range(len(self.entries))]

    def __len__(self) -> int:
        return len(self.entries)

    def _load_cropped_item(self, idx: int) -> dict:
        meta = self.entries[idx]
        d = torch.load(meta["pt_path"], map_location="cpu", weights_only=False)

        coords = d["coords"]
        mask = d["mask"]
        chain_labels = d["chain_labels"]
        chain_encoding = d["chain_encoding"]
        residue_idx = d["residue_idx"]
        seq_labels = d["seq_labels"]
        cdr_region_id = d["cdr_region_id"]
        cdr_mask = d["cdr_mask"]
        has_light = bool(d["has_light_chain"])
        modality = str(d["modality"])
        sample_id = str(d["sample_id"])

        full_iface_mask = compute_interface_cdr_mask(
            coords=coords,
            mask=mask,
            chain_labels=chain_labels,
            cdr_mask=cdr_mask,
            interface_cutoff=self.interface_cutoff,
        )

        keep_idx = crop_antigen_indices(
            coords=coords,
            mask=mask,
            chain_labels=chain_labels,
            crop_radius=self.crop_radius,
            max_ag_residues=self.max_ag_residues,
            drop_antigen=self.drop_antigen,
        )

        # Preserve exact residue_idx and chain_encoding values after spatial cropping
        return {
            "sample_id": sample_id,
            "pdb_id": str(d["pdb_id"]),
            "modality": modality,
            "has_light_chain": has_light,
            "is_scfv": bool(d["is_scfv"]),
            "is_unseen_antigen": bool(d["is_unseen_antigen"]),
            "is_post2024_strict": bool(d["is_post2024_strict"]),
            "h_masked_seq": str(d["h_masked_seq"]),
            "l_masked_seq": str(d["l_masked_seq"]),
            "coords": coords[keep_idx],
            "mask": mask[keep_idx],
            "chain_labels": chain_labels[keep_idx],
            "chain_encoding": chain_encoding[keep_idx],
            "residue_idx": residue_idx[keep_idx],
            "seq_labels": seq_labels[keep_idx],
            "cdr_region_id": cdr_region_id[keep_idx],
            "cdr_mask": cdr_mask[keep_idx],
            "interface_cdr_mask": full_iface_mask[keep_idx],
        }

    def _attach_bert_features(self, item: dict) -> dict:
        bert_features = None
        if self.antiberty_caches is not None:
            cache_entry = self.antiberty_caches.get((item["modality"], item["sample_id"]))
            if cache_entry is not None:
                bert_dim = int(cache_entry["h"].shape[-1])
                bert_features = torch.zeros((item["coords"].shape[0], bert_dim), dtype=torch.float32)
                lh = int(cache_entry["h"].shape[0])
                bert_features[:lh] = cache_entry["h"].float()
                if item["has_light_chain"] and cache_entry.get("l") is not None:
                    ll = int(cache_entry["l"].shape[0])
                    bert_features[lh:lh + ll] = cache_entry["l"].float()
        item["bert_features"] = bert_features
        return item

    def __getitem__(self, idx: int) -> dict:
        base = dict(self._preloaded[idx]) if self._preloaded is not None else self._load_cropped_item(idx)
        return self._attach_bert_features(base)


def collate_complex_batch(batch: list[dict]) -> dict:
    """Pad variable-length antibody-antigen complexes into a clean batch dictionary."""
    bsz = len(batch)
    lengths = [int(item["coords"].shape[0]) for item in batch]
    max_len = max(lengths)

    coords = torch.zeros((bsz, max_len, 4, 3), dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    chain_labels = torch.full((bsz, max_len), 2, dtype=torch.long)
    chain_encoding = torch.zeros((bsz, max_len), dtype=torch.long)
    residue_idx = torch.zeros((bsz, max_len), dtype=torch.long)
    seq_labels = torch.zeros((bsz, max_len), dtype=torch.long)
    cdr_region_id = torch.zeros((bsz, max_len), dtype=torch.long)
    cdr_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    interface_cdr_mask = torch.zeros((bsz, max_len), dtype=torch.float32)

    has_bert = all(item["bert_features"] is not None for item in batch)
    bert_features = (
        torch.zeros((bsz, max_len, int(batch[0]["bert_features"].shape[-1])), dtype=torch.float32)
        if has_bert
        else None
    )

    for i, item in enumerate(batch):
        n = lengths[i]
        coords[i, :n] = item["coords"]
        mask[i, :n] = item["mask"]
        chain_labels[i, :n] = item["chain_labels"]
        chain_encoding[i, :n] = item["chain_encoding"]
        residue_idx[i, :n] = item["residue_idx"]
        seq_labels[i, :n] = item["seq_labels"]
        cdr_region_id[i, :n] = item["cdr_region_id"]
        cdr_mask[i, :n] = item["cdr_mask"]
        interface_cdr_mask[i, :n] = item["interface_cdr_mask"]
        if bert_features is not None:
            bert_features[i, :n] = item["bert_features"]

    ab_mask = ((chain_labels < 2) & (mask > 0.5)).float()
    design_mask = (cdr_mask * mask).float()

    return {
        "coords": coords,
        "mask": mask,
        "chain_labels": chain_labels,
        "chain_encoding": chain_encoding,
        "residue_idx": residue_idx,
        "seq_labels": seq_labels,
        "cdr_region_id": cdr_region_id,
        "cdr_mask": cdr_mask,
        "interface_cdr_mask": interface_cdr_mask,
        "ab_mask": ab_mask,
        "design_mask": design_mask,
        "bert_features": bert_features,
        "lengths": lengths,
        "sample_id": [item["sample_id"] for item in batch],
        "pdb_id": [item["pdb_id"] for item in batch],
        "modality": [item["modality"] for item in batch],
        "has_light_chain": [item["has_light_chain"] for item in batch],
        "is_scfv": [item["is_scfv"] for item in batch],
        "is_unseen_antigen": [item["is_unseen_antigen"] for item in batch],
        "is_post2024_strict": [item["is_post2024_strict"] for item in batch],
        "h_masked_seq": [item["h_masked_seq"] for item in batch],
        "l_masked_seq": [item["l_masked_seq"] for item in batch],
    }

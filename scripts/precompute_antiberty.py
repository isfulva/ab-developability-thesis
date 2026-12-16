"""Precompute frozen raw AntiBERTy [L, 512] FP16 embeddings for paired_hl_6cdr and vhh_3cdr."""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import torch

from abdev.models.antiberty_encoder import (
    DEFAULT_ANTIBERTY_DIR,
    DEFAULT_VOCAB_FILE,
    RawAntiBERTyEncoder,
)


def precompute_for_dataset(
    data_dir: Path,
    encoder: RawAntiBERTyEncoder,
    device: torch.device,
    batch_size: int = 64,
    verify_samples: int = 10,
) -> Path:
    manifest_path = data_dir / "manifest.csv"
    with open(manifest_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    items: list[dict] = []
    for row in rows:
        d = torch.load(data_dir / row["pt_relpath"], map_location="cpu", weights_only=False)
        items.append({
            "sample_id": str(d["sample_id"]),
            "modality": str(d["modality"]),
            "has_light_chain": bool(d["has_light_chain"]),
            "h_masked_seq": str(d["h_masked_seq"]),
            "l_masked_seq": str(d["l_masked_seq"]),
        })

    t0 = time.time()
    cache: dict[str, dict] = {}
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        h_embs = encoder.encode_single_chains([x["h_masked_seq"] for x in chunk], device=device)

        l_idx = [i for i, x in enumerate(chunk) if x["has_light_chain"]]
        l_embs_list = encoder.encode_single_chains([chunk[i]["l_masked_seq"] for i in l_idx], device=device)
        l_map = dict(zip(l_idx, l_embs_list))

        for i, item in enumerate(chunk):
            l_ten = l_map[i].half().cpu() if item["has_light_chain"] else None
            cache[item["sample_id"]] = {
                "modality": item["modality"],
                "h": h_embs[i].half().cpu(),
                "l": l_ten,
            }

    # Verify accuracy against fresh FP32 single-chain inference
    rng = random.Random(42)
    sample_subset = rng.sample(items, min(verify_samples, len(items)))
    fp32_encoder = RawAntiBERTyEncoder(encoder.model_dir, encoder.vocab_file, use_bf16=False).to(device)
    max_diff = 0.0
    for item in sample_subset:
        h_ref = fp32_encoder.encode_single_chains([item["h_masked_seq"]], device=device)[0].cpu()
        h_cached = cache[item["sample_id"]]["h"].float()
        max_diff = max(max_diff, float((h_ref - h_cached).abs().max().item()))
        if item["has_light_chain"]:
            l_ref = fp32_encoder.encode_single_chains([item["l_masked_seq"]], device=device)[0].cpu()
            l_cached = cache[item["sample_id"]]["l"].float()
            max_diff = max(max_diff, float((l_ref - l_cached).abs().max().item()))

    if max_diff > 5e-3:
        raise RuntimeError(f"AntiBERTy FP16 cache verification drift too high: {max_diff:.6f}")

    out_path = data_dir / "antiberty_cache_fp16.pt"
    torch.save(cache, out_path)
    elapsed = time.time() - t0
    print(
        f"[{data_dir.name}] Saved {len(cache)} embeddings -> {out_path} "
        f"({out_path.stat().st_size / (1024**2):.1f} MB, max_fp16_diff={max_diff:.6f}, {elapsed:.1f}s)",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen raw AntiBERTy embeddings.")
    parser.add_argument(
        "--data_dirs",
        nargs="+",
        default=[
            "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/data/paired_hl_6cdr",
            "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/data/vhh_3cdr",
        ],
    )
    parser.add_argument("--antiberty_dir", default=DEFAULT_ANTIBERTY_DIR)
    parser.add_argument("--vocab_file", default=DEFAULT_VOCAB_FILE)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--use_bf16", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = RawAntiBERTyEncoder(
        model_dir=args.antiberty_dir,
        vocab_file=args.vocab_file,
        use_bf16=args.use_bf16,
    ).to(device)

    for d in args.data_dirs:
        precompute_for_dataset(Path(d), encoder, device=device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

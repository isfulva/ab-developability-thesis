"""End-to-end builder for the Abalign 6-CDR paired H+L+AG dataset."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizer

from abdev.data.abalign_runner import (
    align_fv_to_pdb_chain,
    parse_abalign_temp,
    run_abalign,
    write_fasta,
)
from abdev.data.cluster_split import (
    assign_benchmark_aligned_splits,
    deduplicate_exact,
    load_abmpnn_splits,
    run_mmseqs_cluster,
)
from abdev.data.pdb_parser import (
    AA_TO_IDX,
    UNK_AA_IDX,
    extract_complex_candidates,
)

CDR_REGION_IDS = {
    "H1": 1,
    "H2": 2,
    "H3": 3,
    "L1": 4,
    "L2": 5,
    "L3": 6,
}


def space_sequence(sequence: str) -> str:
    """Space-separate amino acids while preserving [MASK] as a single token."""
    tokens: list[str] = []
    idx = 0
    n = len(sequence)
    while idx < n:
        if sequence.startswith("[MASK]", idx):
            tokens.append("[MASK]")
            idx += 6
        else:
            tokens.append(sequence[idx])
            idx += 1
    return " ".join(tokens)


def build_masked_chain_sequence(
    fv_seq: str,
    cdr_positions: dict[str, list[int]],
) -> str:
    """Replace CDR positions in a variable chain sequence with [MASK]."""
    chars = list(fv_seq)
    for start, end in cdr_positions.values():
        for idx in range(start, end):
            chars[idx] = "[MASK]"
    return "".join(chars)


def _concat_cdr_tokens(cdr_positions: dict[str, list[int]], fv_seq: str) -> str:
    """Concatenate local CDR1+CDR2+CDR3 sequences for sequence clustering."""
    return "".join(
        fv_seq[cdr_positions[name][0]:cdr_positions[name][1]]
        for name in ("CDR1", "CDR2", "CDR3")
    )


def _compute_min_ca_dist(ab_residues: list[dict], ag_residues: list[dict]) -> float | None:
    """Compute minimum Euclidean CA distance (Angstrom) between Ab Fv and AG."""
    ab_ca = [
        r["coords"][1] for r in ab_residues if np.isfinite(r["coords"][1]).all()
    ]
    ag_ca = [
        r["coords"][1] for r in ag_residues if np.isfinite(r["coords"][1]).all()
    ]
    if not ab_ca or not ag_ca:
        return None
    ab_arr = np.asarray(ab_ca, dtype=np.float32)
    ag_arr = np.asarray(ag_ca, dtype=np.float32)
    diff = ab_arr[:, None, :] - ag_arr[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    return float(np.min(dists))


def assemble_pt_sample(
    record: dict,
    tokenizer: BertTokenizer,
) -> OrderedDict:
    """Assemble and validate a PyTorch training/evaluation sample dictionary."""
    h_res = record["h_fv_residues"]
    l_res = record["l_fv_residues"]
    ag_chain_lists = [record["ag_chains_residues"][cid] for cid in record["ag_chain_ids"]]

    l_h = len(h_res)
    l_l = len(l_res)
    physical_chains: list[tuple[int, int, list[dict]]] = [
        (0, 1, h_res),
        (1, 2, l_res),
    ]
    for idx, ag_res in enumerate(ag_chain_lists, start=3):
        physical_chains.append((2, idx, ag_res))

    all_res: list[dict] = []
    chain_labels_list: list[int] = []
    chain_encoding_list: list[int] = []
    residue_idx_list: list[int] = []

    running_idx = 0
    for c_label, c_enc, res_list in physical_chains:
        all_res.extend(res_list)
        n_res = len(res_list)
        chain_labels_list.extend([c_label] * n_res)
        chain_encoding_list.extend([c_enc] * n_res)
        residue_idx_list.extend(range(running_idx, running_idx + n_res))
        running_idx += n_res + 100

    l_total = len(all_res)
    coords_np = np.zeros((l_total, 4, 3), dtype=np.float32)
    mask_list = np.zeros((l_total,), dtype=np.float32)
    seq_labels_list = np.empty((l_total,), dtype=np.int64)

    for idx, res in enumerate(all_res):
        seq_labels_list[idx] = AA_TO_IDX.get(res["aa"], UNK_AA_IDX)
        if res["valid"]:
            coords_np[idx] = res["coords"]
            mask_list[idx] = 1.0

    coords = torch.from_numpy(coords_np)
    if not torch.isfinite(coords).all():
        raise ValueError(f"Non-finite coordinates generated for {record['sample_id']}")

    cdr_region_id = torch.zeros((l_total,), dtype=torch.long)
    h_cdr_positions = record["h_cdr_positions"]
    l_cdr_positions = record["l_cdr_positions"]
    global_cdr_positions: dict[str, list[int]] = {}

    for key, (start, end) in h_cdr_positions.items():
        global_cdr_positions[key] = [start, end]
        cdr_region_id[start:end] = CDR_REGION_IDS[key]

    for key, (start, end) in l_cdr_positions.items():
        g_start, g_end = l_h + start, l_h + end
        global_cdr_positions[key] = [g_start, g_end]
        cdr_region_id[g_start:g_end] = CDR_REGION_IDS[key]

    cdr_mask = (cdr_region_id > 0).to(torch.float32)

    h_masked_seq = build_masked_chain_sequence(
        record["h_seq"],
        {"CDR1": h_cdr_positions["H1"], "CDR2": h_cdr_positions["H2"], "CDR3": h_cdr_positions["H3"]},
    )
    l_masked_seq = build_masked_chain_sequence(
        record["l_seq"],
        {"CDR1": l_cdr_positions["L1"], "CDR2": l_cdr_positions["L2"], "CDR3": l_cdr_positions["L3"]},
    )

    mask_tok_id = tokenizer.mask_token_id
    h_toks = tokenizer.encode(space_sequence(h_masked_seq), add_special_tokens=False)
    l_toks = tokenizer.encode(space_sequence(l_masked_seq), add_special_tokens=False)
    if len(h_toks) != l_h or len(l_toks) != l_l:
        raise ValueError(
            f"Token length mismatch for {record['sample_id']}: "
            f"H({len(h_toks)}!={l_h}) L({len(l_toks)}!={l_l})"
        )

    h_mask_pos = [i for i, tid in enumerate(h_toks) if tid == mask_tok_id]
    l_mask_pos = [i for i, tid in enumerate(l_toks) if tid == mask_tok_id]
    expected_h = (cdr_mask[:l_h] > 0.5).nonzero(as_tuple=True)[0].tolist()
    expected_l = (cdr_mask[l_h:l_h + l_l] > 0.5).nonzero(as_tuple=True)[0].tolist()
    if h_mask_pos != expected_h or l_mask_pos != expected_l:
        raise ValueError(f"Tokenizer [MASK] mismatch with cdr_mask for {record['sample_id']}")

    return OrderedDict([
        ("coords", coords),
        ("mask", torch.from_numpy(mask_list)),
        ("chain_labels", torch.tensor(chain_labels_list, dtype=torch.long)),
        ("chain_encoding", torch.tensor(chain_encoding_list, dtype=torch.long)),
        ("residue_idx", torch.tensor(residue_idx_list, dtype=torch.long)),
        ("seq_labels", torch.from_numpy(seq_labels_list)),
        ("cdr_region_id", cdr_region_id),
        ("cdr_mask", cdr_mask),
        ("h_cdr_positions", h_cdr_positions),
        ("l_cdr_positions", l_cdr_positions),
        ("cdr_positions", global_cdr_positions),
        ("h_masked_seq", h_masked_seq),
        ("l_masked_seq", l_masked_seq),
        ("sample_id", record["sample_id"]),
        ("pdb_id", record["pdb_id"]),
        ("h_chain_id", record["h_chain_id"]),
        ("l_chain_id", record["l_chain_id"]),
        ("ag_chain_ids", list(record["ag_chain_ids"])),
        ("fab_id", record["fab_id"]),
        ("h_seq", record["h_seq"]),
        ("l_seq", record["l_seq"]),
        ("ag_seqs", list(record["ag_seqs"])),
        ("v_gene_h", record["v_gene_h"]),
        ("j_gene_h", record["j_gene_h"]),
        ("species_h", record["species_h"]),
        ("v_gene_l", record["v_gene_l"]),
        ("j_gene_l", record["j_gene_l"]),
        ("species_l", record["species_l"]),
        ("split", record["split"]),
        ("ab_cluster_id", int(record["ab_cluster_id"])),
        ("ag_cluster_ids", [int(x) for x in record["ag_cluster_ids"]]),
        ("abmpnn_split", record["abmpnn_split"]),
        ("is_unseen_antigen", bool(record["is_unseen_antigen"])),
        ("is_abmpnn_official_test", bool(record["is_abmpnn_official_test"])),
        ("is_abmpnn_clean_test", bool(record["is_abmpnn_clean_test"])),
        ("min_ab_ag_ca_dist", float(record["min_ab_ag_ca_dist"])),
    ])


def _write_csv(rows: list[dict], out_path: Path, fieldnames: list[str]) -> None:
    """Write a list of dictionaries to CSV with fixed headers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def build_6cdr_dataset(cfg: dict) -> dict:
    """Run the complete Step 1.2 6-CDR dataset creation pipeline."""
    source_pdb_dir = Path(cfg["source_pdb_dir"])
    abmpnn_splits_csv = Path(cfg["abmpnn_splits_csv"])
    abalign_dir = Path(cfg["abalign_dir"])
    mmseqs_bin = Path(cfg["mmseqs_bin"])
    vocab_file = Path(cfg["vocab_file"])
    out_dir = Path(cfg["output_dir"])
    results_dir = Path(cfg["repo_results_dir"])
    tmp_dir = Path(cfg["tmp_dir"])

    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    allowed_ag_types = cfg.get("allowed_ag_types", ["PROTEIN", "PEPTIDE"])
    abalign_threads = int(cfg.get("abalign_threads", 16))
    mmseqs_threads = int(cfg.get("mmseqs_threads", 16))

    print(f"[1/6] Scanning source PDBs in {source_pdb_dir} ...")
    candidates, dropped = extract_complex_candidates(source_pdb_dir, allowed_ag_types)
    print(f"  Candidates: {len(candidates)}, Header/Atom dropped: {len(dropped)}")

    abalign_out_dir = out_dir / "abalign"
    h_fasta = abalign_out_dir / "heavy_chains.fasta"
    l_fasta = abalign_out_dir / "light_chains.fasta"
    write_fasta([(c["sample_id"], "".join(r["aa"] for r in c["h_residues"])) for c in candidates], h_fasta)
    write_fasta([(c["sample_id"], "".join(r["aa"] for r in c["l_residues"])) for c in candidates], l_fasta)

    print(f"[2/6] Running Abalign H and L with {abalign_threads} threads ...")
    h_temp = run_abalign(
        h_fasta,
        abalign_out_dir / "heavy_msa.fas",
        abalign_out_dir / "heavy_numbering.txt",
        chain_type="H",
        abalign_dir=abalign_dir,
        threads=abalign_threads,
    )
    l_temp = run_abalign(
        l_fasta,
        abalign_out_dir / "light_msa.fas",
        abalign_out_dir / "light_numbering.txt",
        chain_type="L",
        abalign_dir=abalign_dir,
        threads=abalign_threads,
    )

    h_ann, h_rej = parse_abalign_temp(h_temp)
    l_ann, l_rej = parse_abalign_temp(l_temp)
    h_rej_map = dict(h_rej)
    l_rej_map = dict(l_rej)
    print(f"  Abalign annotated: H={len(h_ann)} (rej={len(h_rej)}), L={len(l_ann)} (rej={len(l_rej)})")

    print("[3/6] Aligning Fv slices to PDB coordinates and enforcing QC ...")
    min_h = int(cfg.get("min_fv_len_h", 70))
    max_h = int(cfg.get("max_fv_len_h", 170))
    min_l = int(cfg.get("min_fv_len_l", 70))
    max_l = int(cfg.get("max_fv_len_l", 160))
    max_miss = float(cfg.get("max_missing_bb_frac_ab", 0.05))
    max_ca_dist = float(cfg.get("max_ab_ag_ca_dist_angstrom", 15.0))

    qc_passed: list[dict] = []
    for cand in candidates:
        sid = cand["sample_id"]
        pid = cand["pdb_id"]

        def _drop(stage: str, reason: str) -> None:
            dropped.append({"sample_id": sid, "pdb_id": pid, "stage": stage, "reason": reason})

        if sid not in h_ann:
            _drop("abalign_h", h_rej_map.get(sid, "not_annotated_h"))
            continue
        if sid not in l_ann:
            _drop("abalign_l", l_rej_map.get(sid, "not_annotated_l"))
            continue

        ha = h_ann[sid]
        la = l_ann[sid]
        if not (min_h <= len(ha["fv_seq"]) <= max_h):
            _drop("qc_length", f"h_fv_len_out_of_range:{len(ha['fv_seq'])}")
            continue
        if not (min_l <= len(la["fv_seq"]) <= max_l):
            _drop("qc_length", f"l_fv_len_out_of_range:{len(la['fv_seq'])}")
            continue

        h_span, err_h = align_fv_to_pdb_chain(ha["fv_seq"], cand["h_residues"])
        if h_span is None:
            _drop("fv_align_h", err_h or "fv_not_in_pdb")
            continue
        l_span, err_l = align_fv_to_pdb_chain(la["fv_seq"], cand["l_residues"])
        if l_span is None:
            _drop("fv_align_l", err_l or "fv_not_in_pdb")
            continue

        h_fv_res = cand["h_residues"][h_span[0]:h_span[1]]
        l_fv_res = cand["l_residues"][l_span[0]:l_span[1]]

        h_miss_frac = sum(not r["valid"] for r in h_fv_res) / len(h_fv_res)
        l_miss_frac = sum(not r["valid"] for r in l_fv_res) / len(l_fv_res)
        if h_miss_frac > max_miss or l_miss_frac > max_miss:
            _drop("qc_backbone", "excess_missing_bb_ab")
            continue

        h_cdr_pos = {
            "H1": ha["cdr_positions"]["CDR1"],
            "H2": ha["cdr_positions"]["CDR2"],
            "H3": ha["cdr_positions"]["CDR3"],
        }
        l_cdr_pos = {
            "L1": la["cdr_positions"]["CDR1"],
            "L2": la["cdr_positions"]["CDR2"],
            "L3": la["cdr_positions"]["CDR3"],
        }
        empty_cdr = any(
            not any(r["valid"] for r in h_fv_res[s:e]) for s, e in h_cdr_pos.values()
        ) or any(
            not any(r["valid"] for r in l_fv_res[s:e]) for s, e in l_cdr_pos.values()
        )
        if empty_cdr:
            _drop("qc_backbone", "empty_valid_cdr_coords")
            continue

        ag_all_res = [
            res for cid in cand["ag_chain_ids"] for res in cand["ag_chains_residues"][cid]
        ]
        min_dist = _compute_min_ca_dist(h_fv_res + l_fv_res, ag_all_res)
        if min_dist is None or min_dist > max_ca_dist:
            _drop("qc_contact", f"ab_ag_no_contact:{min_dist}")
            continue

        total_res = len(h_fv_res) + len(l_fv_res) + len(ag_all_res)
        valid_res = (
            sum(r["valid"] for r in h_fv_res)
            + sum(r["valid"] for r in l_fv_res)
            + sum(r["valid"] for r in ag_all_res)
        )
        ag_seqs = [
            "".join(r["aa"] for r in cand["ag_chains_residues"][cid])
            for cid in cand["ag_chain_ids"]
        ]

        qc_passed.append({
            "sample_id": sid,
            "pdb_id": pid,
            "fab_id": f"{cand['h_chain_id']}{cand['l_chain_id']}",
            "h_chain_id": cand["h_chain_id"],
            "l_chain_id": cand["l_chain_id"],
            "ag_chain_ids": cand["ag_chain_ids"],
            "ag_types": cand["ag_types"],
            "h_seq": ha["fv_seq"],
            "l_seq": la["fv_seq"],
            "ag_seqs": ag_seqs,
            "h_fv_residues": h_fv_res,
            "l_fv_residues": l_fv_res,
            "ag_chains_residues": cand["ag_chains_residues"],
            "h_cdr_positions": h_cdr_pos,
            "l_cdr_positions": l_cdr_pos,
            "cdr6_seq": _concat_cdr_tokens(ha["cdr_positions"], ha["fv_seq"])
            + _concat_cdr_tokens(la["cdr_positions"], la["fv_seq"]),
            "v_gene_h": ha["v_gene"],
            "j_gene_h": ha["j_gene"],
            "species_h": ha["species"],
            "v_gene_l": la["v_gene"],
            "j_gene_l": la["j_gene"],
            "species_l": la["species"],
            "valid_bb_frac": valid_res / total_res,
            "min_ab_ag_ca_dist": min_dist,
        })

    print(f"  QC passed: {len(qc_passed)}, total dropped so far: {len(dropped)}")

    print("[4/6] Deduplicating and clustering with MMseqs2 (6-CDR@0.90 & AG@0.40) ...")
    abmpnn_map = load_abmpnn_splits(abmpnn_splits_csv)
    kept, dedup_removed = deduplicate_exact(qc_passed, abmpnn_map)
    dropped.extend(dedup_removed)
    print(f"  Unique complexes after exact dedup: {len(kept)} (removed {len(dedup_removed)})")

    mmseqs_dir = out_dir / "mmseqs"
    if mmseqs_dir.exists():
        shutil.rmtree(mmseqs_dir)
    mmseqs_dir.mkdir(parents=True, exist_ok=True)

    cdr6_items = [(r["sample_id"], r["cdr6_seq"]) for r in kept]
    ab_cluster_map = run_mmseqs_cluster(
        cdr6_items,
        min_seq_id=float(cfg.get("cdr6_min_seq_id", 0.90)),
        cov=float(cfg.get("cdr6_cov", 0.80)),
        mmseqs_bin=mmseqs_bin,
        out_prefix=mmseqs_dir / "cdr6_cluster",
        tmp_dir=tmp_dir / "mmseqs_cdr6",
        threads=mmseqs_threads,
    )

    unique_ag_seqs = sorted({seq for r in kept for seq in r["ag_seqs"]})
    ag_items = [(f"ag_{idx}", seq) for idx, seq in enumerate(unique_ag_seqs)]
    ag_item_clusters = run_mmseqs_cluster(
        ag_items,
        min_seq_id=float(cfg.get("ag_min_seq_id", 0.40)),
        cov=float(cfg.get("ag_cov", 0.80)),
        mmseqs_bin=mmseqs_bin,
        out_prefix=mmseqs_dir / "ag_cluster",
        tmp_dir=tmp_dir / "mmseqs_ag",
        threads=mmseqs_threads,
    )
    ag_seq_to_cluster = {
        seq: ag_item_clusters[f"ag_{idx}"] for idx, seq in enumerate(unique_ag_seqs)
    }
    for rec in kept:
        rec["ag_cluster_ids"] = sorted({ag_seq_to_cluster[s] for s in rec["ag_seqs"]})

    print("[5/6] Assigning benchmark-aligned cluster-disjoint splits ...")
    ratios = (
        float(cfg.get("target_train_ratio", 0.80)),
        float(cfg.get("target_val_ratio", 0.10)),
        float(cfg.get("target_test_ratio", 0.10)),
    )
    split_map, split_report = assign_benchmark_aligned_splits(
        kept, ab_cluster_map, abmpnn_map, target_ratios=ratios, seed=int(cfg.get("seed", 42))
    )

    print("[6/6] Serializing .pt tensors, manifest, and reports ...")
    tokenizer = BertTokenizer(vocab_file=str(vocab_file), do_lower_case=False)
    pt_root = out_dir / "pt"
    if pt_root.exists():
        shutil.rmtree(pt_root)
    for sp in ("train", "val", "test"):
        (pt_root / sp).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    cdr_lens = Counter()
    ca_dists: list[float] = []
    for rec in kept:
        sample = assemble_pt_sample(rec, tokenizer)
        sp = split_map[rec["sample_id"]]
        pt_path = pt_root / sp / f"{rec['sample_id']}.pt"
        torch.save(sample, pt_path)

        ca_dists.append(rec["min_ab_ag_ca_dist"])
        for name, (s, e) in {**rec["h_cdr_positions"], **rec["l_cdr_positions"]}.items():
            cdr_lens[name] += e - s

        manifest_rows.append({
            "sample_id": rec["sample_id"],
            "pdb_id": rec["pdb_id"],
            "fab_id": rec["fab_id"],
            "split": sp,
            "ab_cluster_id": rec["ab_cluster_id"],
            "ag_cluster_ids": ";".join(str(x) for x in rec["ag_cluster_ids"]),
            "abmpnn_split": rec["abmpnn_split"],
            "is_unseen_antigen": int(rec["is_unseen_antigen"]),
            "is_abmpnn_official_test": int(rec["is_abmpnn_official_test"]),
            "is_abmpnn_clean_test": int(rec["is_abmpnn_clean_test"]),
            "l_h": len(rec["h_seq"]),
            "l_l": len(rec["l_seq"]),
            "l_ag": sum(len(s) for s in rec["ag_seqs"]),
            "len_h1": rec["h_cdr_positions"]["H1"][1] - rec["h_cdr_positions"]["H1"][0],
            "len_h2": rec["h_cdr_positions"]["H2"][1] - rec["h_cdr_positions"]["H2"][0],
            "len_h3": rec["h_cdr_positions"]["H3"][1] - rec["h_cdr_positions"]["H3"][0],
            "len_l1": rec["l_cdr_positions"]["L1"][1] - rec["l_cdr_positions"]["L1"][0],
            "len_l2": rec["l_cdr_positions"]["L2"][1] - rec["l_cdr_positions"]["L2"][0],
            "len_l3": rec["l_cdr_positions"]["L3"][1] - rec["l_cdr_positions"]["L3"][0],
            "min_ab_ag_ca_dist": round(rec["min_ab_ag_ca_dist"], 3),
            "pt_relpath": str(pt_path.relative_to(out_dir)),
        })

    _write_csv(
        manifest_rows,
        out_dir / "manifest.csv",
        fieldnames=list(manifest_rows[0].keys()) if manifest_rows else ["sample_id"],
    )
    _write_csv(
        dropped,
        out_dir / "qc_dropped.csv",
        fieldnames=["sample_id", "pdb_id", "stage", "reason"],
    )

    drop_reasons = Counter(f"{d['stage']}:{d['reason'].split(':')[0]}" for d in dropped)
    n_kept = len(kept)
    dataset_summary = {
        "source_pdb_dir": str(source_pdb_dir),
        "output_dir": str(out_dir),
        "candidates_paired_hl_prot": len(candidates),
        "abalign_annotated_h": len(h_ann),
        "abalign_annotated_l": len(l_ann),
        "qc_passed_before_dedup": len(qc_passed),
        "exact_dedup_removed": len(dedup_removed),
        "final_kept_samples": n_kept,
        "total_dropped_including_dedup": len(dropped),
        "drop_reason_counts": dict(sorted(drop_reasons.items())),
        "unique_antigen_sequences": len(unique_ag_seqs),
        "num_ag_clusters": len(set(ag_seq_to_cluster.values())) if ag_seq_to_cluster else 0,
        "mean_cdr_lengths": {
            k: round(v / n_kept, 3) for k, v in sorted(cdr_lens.items())
        } if n_kept else {},
        "min_ab_ag_ca_dist_p50": round(float(np.median(ca_dists)), 3) if ca_dists else None,
        "min_ab_ag_ca_dist_p95": round(float(np.percentile(ca_dists, 95)), 3) if ca_dists else None,
        "split_sample_counts": split_report["split_sample_counts"],
    }

    for target_dir in (out_dir, results_dir):
        with open(target_dir / "dataset_summary.json", "w", encoding="utf-8") as fh:
            json.dump(dataset_summary, fh, indent=2)
        with open(target_dir / "split_report.json", "w", encoding="utf-8") as fh:
            json.dump(split_report, fh, indent=2)

    return {"dataset_summary": dataset_summary, "split_report": split_report}

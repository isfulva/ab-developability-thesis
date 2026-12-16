"""Unified SAbDab2 (mmCIF) builder for paired_hl_6cdr and vhh_3cdr datasets."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    assign_post2024_cluster_splits,
    deduplicate_exact,
    load_abmpnn_pdbids,
    run_mmseqs_cluster,
)
from abdev.data.local_repair import _worker_repair_task, classify_fv_gaps
from abdev.data.mmcif_parser import (
    AA_TO_IDX,
    UNK_AA_IDX,
    parse_mmcif_chains,
    resolve_complex_from_mmcif,
)
from abdev.data.sabdab_downloader import (
    download_cif_gz_batch,
    download_file_with_retries,
    filter_sabdab2_rows,
    load_csv_rows,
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
    return "".join(
        fv_seq[cdr_positions[name][0]:cdr_positions[name][1]]
        for name in ("CDR1", "CDR2", "CDR3")
    )


def _compute_min_ca_dist(ab_residues: list[dict], ag_residues: list[dict]) -> float | None:
    ab_ca = [r["coords"][1] for r in ab_residues if np.isfinite(r["coords"][1]).all()]
    ag_ca = [r["coords"][1] for r in ag_residues if np.isfinite(r["coords"][1]).all()]
    if not ab_ca or not ag_ca:
        return None
    ab_arr = np.asarray(ab_ca, dtype=np.float32)
    ag_arr = np.asarray(ag_ca, dtype=np.float32)
    diff = ab_arr[:, None, :] - ag_arr[None, :, :]
    return float(np.sqrt(np.sum(diff * diff, axis=-1)).min())


def _extract_scfv_window(chain_residues: list[dict], domain_seq_meta: str, pad: int = 10) -> tuple[str, list[dict]]:
    full_seq = "".join(r["aa"] for r in chain_residues)
    if domain_seq_meta:
        pos = full_seq.find(domain_seq_meta)
        if pos != -1:
            start = max(0, pos - pad)
            end = min(len(chain_residues), pos + len(domain_seq_meta) + pad)
            sliced = chain_residues[start:end]
            return "".join(r["aa"] for r in sliced), sliced
    return full_seq, chain_residues


def _parse_cif_group_worker(args: tuple) -> tuple[list[dict], list[dict]]:
    cif_path_str, entries = args
    parsed = parse_mmcif_chains(cif_path_str)
    resolved_list: list[dict] = []
    dropped: list[dict] = []

    for entry in entries:
        res, err = resolve_complex_from_mmcif(parsed, entry)
        if res is None:
            dropped.append({
                "sample_id": entry["sample_id"],
                "pdb_id": entry["pdb_id"],
                "stage": f"mmcif_resolve_{entry['modality']}",
                "reason": err or "resolve_failed",
            })
            continue
        same_scfv_chain = (
            entry["modality"] == "paired_hl"
            and entry["is_scfv"]
            and res["h_label_id"] == res["l_label_id"]
        )
        if same_scfv_chain:
            h_in_seq, h_window = _extract_scfv_window(res["h_residues"], entry.get("vh_seq_meta", ""))
            l_in_seq, l_window = _extract_scfv_window(res["l_residues"], entry.get("vl_seq_meta", ""))
        else:
            h_window = res["h_residues"]
            l_window = res["l_residues"]
            h_in_seq = "".join(r["aa"] for r in h_window)
            l_in_seq = "".join(r["aa"] for r in l_window)

        resolved_list.append({
            "entry": entry,
            "cif_path": cif_path_str,
            "h_label_id": res["h_label_id"],
            "l_label_id": res["l_label_id"],
            "ag_label_ids": res["ag_label_ids"],
            "h_auth_id": res["h_auth_id"],
            "l_auth_id": res["l_auth_id"],
            "ag_auth_ids": res["ag_auth_ids"],
            "h_window_residues": h_window,
            "l_window_residues": l_window,
            "h_input_seq": h_in_seq,
            "l_input_seq": l_in_seq,
            "ag_chains_residues": res["ag_chains_residues"],
        })
    return resolved_list, dropped


def assemble_pt_sample(
    record: dict,
    tokenizer: BertTokenizer,
) -> OrderedDict:
    """Assemble and validate a unified PyTorch sample dictionary (paired_hl or vhh)."""
    has_light = bool(record["has_light_chain"])
    h_res = record["h_fv_residues"]
    l_res = record["l_fv_residues"] if has_light else []
    ag_chain_lists = [record["ag_chains_residues"][cid] for cid in record["ag_label_ids"]]

    l_h = len(h_res)
    l_l = len(l_res)

    physical_chains: list[tuple[int, int, list[dict]]] = [(0, 1, h_res)]
    next_enc = 2
    if has_light:
        physical_chains.append((1, 2, l_res))
        next_enc = 3
    for ag_res in ag_chain_lists:
        physical_chains.append((2, next_enc, ag_res))
        next_enc += 1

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
    l_cdr_positions = record["l_cdr_positions"] if has_light else {}
    global_cdr_positions: dict[str, list[int]] = {}

    for key, (start, end) in h_cdr_positions.items():
        global_cdr_positions[key] = [start, end]
        cdr_region_id[start:end] = CDR_REGION_IDS[key]

    if has_light:
        for key, (start, end) in l_cdr_positions.items():
            g_start, g_end = l_h + start, l_h + end
            global_cdr_positions[key] = [g_start, g_end]
            cdr_region_id[g_start:g_end] = CDR_REGION_IDS[key]

    cdr_mask = (cdr_region_id > 0).to(torch.float32)
    cdr_bool = cdr_mask > 0.5
    if not bool((torch.from_numpy(mask_list)[cdr_bool] > 0.5).all()):
        raise ValueError(f"Unmasked missing coordinate inside CDR for {record['sample_id']}")

    h_masked_seq = build_masked_chain_sequence(
        record["h_seq"],
        {"CDR1": h_cdr_positions["H1"], "CDR2": h_cdr_positions["H2"], "CDR3": h_cdr_positions["H3"]},
    )
    l_masked_seq = (
        build_masked_chain_sequence(
            record["l_seq"],
            {"CDR1": l_cdr_positions["L1"], "CDR2": l_cdr_positions["L2"], "CDR3": l_cdr_positions["L3"]},
        )
        if has_light
        else ""
    )

    mask_tok_id = tokenizer.mask_token_id
    h_toks = tokenizer.encode(space_sequence(h_masked_seq), add_special_tokens=False)
    if len(h_toks) != l_h:
        raise ValueError(f"H token length mismatch for {record['sample_id']}: {len(h_toks)} != {l_h}")
    h_mask_pos = [i for i, tid in enumerate(h_toks) if tid == mask_tok_id]
    expected_h = (cdr_mask[:l_h] > 0.5).nonzero(as_tuple=True)[0].tolist()
    if h_mask_pos != expected_h:
        raise ValueError(f"H [MASK] alignment mismatch for {record['sample_id']}")

    if has_light:
        l_toks = tokenizer.encode(space_sequence(l_masked_seq), add_special_tokens=False)
        if len(l_toks) != l_l:
            raise ValueError(f"L token length mismatch for {record['sample_id']}: {len(l_toks)} != {l_l}")
        l_mask_pos = [i for i, tid in enumerate(l_toks) if tid == mask_tok_id]
        expected_l = (cdr_mask[l_h:l_h + l_l] > 0.5).nonzero(as_tuple=True)[0].tolist()
        if l_mask_pos != expected_l:
            raise ValueError(f"L [MASK] alignment mismatch for {record['sample_id']}")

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
        ("has_light_chain", has_light),
        ("modality", record["modality"]),
        ("is_scfv", bool(record["is_scfv"])),
        ("is_locally_repaired", bool(record["is_locally_repaired"])),
        ("pdb_date", record["pdb_date"]),
        ("resolution", float(record["resolution"])),
        ("sample_id", record["sample_id"]),
        ("pdb_id", record["pdb_id"]),
        ("h_chain_id", record["h_auth_id"]),
        ("l_chain_id", record["l_auth_id"]),
        ("ag_chain_ids", list(record["ag_auth_ids"])),
        ("h_seq", record["h_seq"]),
        ("l_seq", record["l_seq"]),
        ("ag_seqs", list(record["ag_seqs"])),
        ("v_gene_h", record["v_gene_h"]),
        ("j_gene_h", record["j_gene_h"]),
        ("species_h", record["species_h"]),
        ("v_gene_l", record.get("v_gene_l", "")),
        ("j_gene_l", record.get("j_gene_l", "")),
        ("species_l", record.get("species_l", "")),
        ("split", record["split"]),
        ("ab_cluster_id", int(record["ab_cluster_id"])),
        ("ag_cluster_ids", [int(x) for x in record["ag_cluster_ids"]]),
        ("is_unseen_antigen", bool(record["is_unseen_antigen"])),
        ("is_post2024_strict", bool(record["is_post2024_strict"])),
        ("min_ab_ag_ca_dist", float(record["min_ab_ag_ca_dist"])),
    ])


def _write_csv(rows: list[dict], out_path: Path, fieldnames: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _finalize_modality_dataset(
    modality: str,
    qc_passed: list[dict],
    summary_dropped: list[dict],
    parse_dropped: list[dict],
    qc_dropped: list[dict],
    abalign_stats: dict,
    out_dir: Path,
    results_dir: Path,
    tmp_dir: Path,
    cfg: dict,
    abmpnn_pdbids: set[str],
    tokenizer: BertTokenizer,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dropped = [*summary_dropped, *parse_dropped, *qc_dropped]

    kept, dedup_removed = deduplicate_exact(qc_passed)
    dropped.extend(dedup_removed)
    print(f"  [{modality}] After exact dedup: {len(kept)} unique (removed {len(dedup_removed)})")

    mmseqs_dir = out_dir / "mmseqs"
    if mmseqs_dir.exists():
        shutil.rmtree(mmseqs_dir)
    mmseqs_dir.mkdir(parents=True, exist_ok=True)

    mmseqs_bin = Path(cfg["mmseqs_bin"])
    mmseqs_threads = int(cfg.get("mmseqs_threads", 16))
    cdr_items = [(r["sample_id"], r["cdr_cluster_seq"]) for r in kept]
    ab_cluster_map = run_mmseqs_cluster(
        cdr_items,
        min_seq_id=float(cfg.get("cdr_min_seq_id", 0.90)),
        cov=float(cfg.get("cdr_cov", 0.80)),
        mmseqs_bin=mmseqs_bin,
        out_prefix=mmseqs_dir / f"{modality}_cdr_cluster",
        tmp_dir=tmp_dir / f"mmseqs_{modality}_cdr",
        threads=mmseqs_threads,
    )

    unique_ag_seqs = sorted({seq for r in kept for seq in r["ag_seqs"]})
    ag_items = [(f"ag_{idx}", seq) for idx, seq in enumerate(unique_ag_seqs)]
    ag_item_clusters = run_mmseqs_cluster(
        ag_items,
        min_seq_id=float(cfg.get("ag_min_seq_id", 0.40)),
        cov=float(cfg.get("ag_cov", 0.80)),
        mmseqs_bin=mmseqs_bin,
        out_prefix=mmseqs_dir / f"{modality}_ag_cluster",
        tmp_dir=tmp_dir / f"mmseqs_{modality}_ag",
        threads=mmseqs_threads,
    )
    ag_seq_to_cluster = {
        seq: ag_item_clusters[f"ag_{idx}"] for idx, seq in enumerate(unique_ag_seqs)
    }
    for rec in kept:
        rec["ag_cluster_ids"] = sorted({ag_seq_to_cluster[s] for s in rec["ag_seqs"]})

    ratios = (
        float(cfg.get("target_train_ratio", 0.80)),
        float(cfg.get("target_val_ratio", 0.10)),
        float(cfg.get("target_test_ratio", 0.10)),
    )
    split_map, split_report = assign_post2024_cluster_splits(
        kept,
        ab_cluster_map=ab_cluster_map,
        abmpnn_pdbids=abmpnn_pdbids,
        post2024_cutoff=str(cfg.get("post2024_cutoff", "2024/01/01")),
        target_ratios=ratios,
        seed=int(cfg.get("seed", 42)),
    )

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
        all_cdrs = {**rec["h_cdr_positions"], **rec.get("l_cdr_positions", {})}
        for name, (s, e) in all_cdrs.items():
            cdr_lens[name] += e - s

        manifest_rows.append({
            "sample_id": rec["sample_id"],
            "pdb_id": rec["pdb_id"],
            "modality": modality,
            "has_light_chain": int(rec["has_light_chain"]),
            "is_scfv": int(rec["is_scfv"]),
            "is_locally_repaired": int(rec["is_locally_repaired"]),
            "pdb_date": rec["pdb_date"],
            "resolution": round(float(rec["resolution"]), 3),
            "split": sp,
            "ab_cluster_id": rec["ab_cluster_id"],
            "ag_cluster_ids": ";".join(str(x) for x in rec["ag_cluster_ids"]),
            "is_unseen_antigen": int(rec["is_unseen_antigen"]),
            "is_post2024_strict": int(rec["is_post2024_strict"]),
            "l_h": len(rec["h_seq"]),
            "l_l": len(rec["l_seq"]),
            "l_ag": sum(len(s) for s in rec["ag_seqs"]),
            "len_h1": rec["h_cdr_positions"]["H1"][1] - rec["h_cdr_positions"]["H1"][0],
            "len_h2": rec["h_cdr_positions"]["H2"][1] - rec["h_cdr_positions"]["H2"][0],
            "len_h3": rec["h_cdr_positions"]["H3"][1] - rec["h_cdr_positions"]["H3"][0],
            "len_l1": rec["l_cdr_positions"]["L1"][1] - rec["l_cdr_positions"]["L1"][0] if rec["has_light_chain"] else 0,
            "len_l2": rec["l_cdr_positions"]["L2"][1] - rec["l_cdr_positions"]["L2"][0] if rec["has_light_chain"] else 0,
            "len_l3": rec["l_cdr_positions"]["L3"][1] - rec["l_cdr_positions"]["L3"][0] if rec["has_light_chain"] else 0,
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
        "modality": modality,
        "output_dir": str(out_dir),
        **abalign_stats,
        "qc_passed_before_dedup": len(qc_passed),
        "exact_dedup_removed": len(dedup_removed),
        "final_kept_samples": n_kept,
        "locally_repaired_count": sum(1 for r in kept if r["is_locally_repaired"]),
        "terminal_masked_fv_count": sum(
            1
            for r in kept
            if any(not res["valid"] for res in r["h_fv_residues"])
            or any(not res["valid"] for res in r["l_fv_residues"])
        ),
        "scfv_count": sum(1 for r in kept if r["is_scfv"]),
        "total_dropped_including_dedup": len(dropped),
        "drop_reason_counts": dict(sorted(drop_reasons.items())),
        "unique_antigen_sequences": len(unique_ag_seqs),
        "num_ag_clusters": len(set(ag_seq_to_cluster.values())) if ag_seq_to_cluster else 0,
        "mean_cdr_lengths": {k: round(v / n_kept, 3) for k, v in sorted(cdr_lens.items())} if n_kept else {},
        "min_ab_ag_ca_dist_p50": round(float(np.median(ca_dists)), 3) if ca_dists else None,
        "min_ab_ag_ca_dist_p95": round(float(np.percentile(ca_dists, 95)), 3) if ca_dists else None,
        "split_sample_counts": split_report["split_sample_counts"],
    }

    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as fh:
        json.dump(dataset_summary, fh, indent=2)
    with open(out_dir / "split_report.json", "w", encoding="utf-8") as fh:
        json.dump(split_report, fh, indent=2)

    prefix = "paired" if modality == "paired_hl" else "vhh"
    with open(results_dir / f"{prefix}_dataset_summary.json", "w", encoding="utf-8") as fh:
        json.dump(dataset_summary, fh, indent=2)
    with open(results_dir / f"{prefix}_split_report.json", "w", encoding="utf-8") as fh:
        json.dump(split_report, fh, indent=2)

    return {"dataset_summary": dataset_summary, "split_report": split_report}


def build_sabdab2_datasets(cfg: dict) -> dict:
    """Download fresh SAbDab2 + mmCIF data and build paired_hl_6cdr & vhh_3cdr."""
    raw_dir = Path(cfg["raw_dir"])
    summaries_dir = raw_dir / "summaries"
    cif_dir = raw_dir / "cif_gz"
    paired_dir = Path(cfg["paired_output_dir"])
    vhh_dir = Path(cfg["vhh_output_dir"])
    results_dir = Path(cfg["repo_results_dir"])
    tmp_dir = Path(cfg["tmp_dir"])

    results_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Downloading live SAbDab2 metadata CSV summaries ...", flush=True)
    all_csv_path = summaries_dir / "sabdab_summary_all.csv"
    if all_csv_path.exists() and all_csv_path.stat().st_size > 1_000_000:
        print(f"  Reusing cached summary: {all_csv_path}", flush=True)
        all_csv = all_csv_path
    else:
        all_csv = download_file_with_retries(cfg["sabdab_all_summary_url"], all_csv_path)

    sdh_csv_path = summaries_dir / "sabdab_sd_h_summary_all.csv"
    if sdh_csv_path.exists() and sdh_csv_path.stat().st_size > 100_000:
        print(f"  Reusing cached summary: {sdh_csv_path}", flush=True)
        sdh_csv = sdh_csv_path
    else:
        sdh_csv = download_file_with_retries(cfg["sabdab_sdh_summary_url"], sdh_csv_path)
    all_rows = load_csv_rows(all_csv)
    sdh_rows = load_csv_rows(sdh_csv)
    filtered_by_mod, summary_dropped = filter_sabdab2_rows(
        all_rows,
        sdh_rows,
        max_resolution=float(cfg.get("max_resolution", 5.0)),
        allowed_ag_types=cfg.get("allowed_ag_types", ["PROTEIN", "PEPTIDE"]),
        disallowed_ag_types=cfg.get("disallowed_ag_types", ["NUCLEIC-ACID", "NUCLEIC", "DNA", "RNA", "HAPTEN"]),
    )
    print(
        f"  Summary filtered -> paired_hl={len(filtered_by_mod['paired_hl'])}, "
        f"vhh={len(filtered_by_mod['vhh'])}, summary_dropped={len(summary_dropped)}"
    )

    print("[2/7] Downloading RCSB .cif.gz structures concurrently ...", flush=True)
    needed_pids = {
        e["pdb_id"]
        for mod_entries in filtered_by_mod.values()
        for e in mod_entries
    }
    cif_map = download_cif_gz_batch(
        needed_pids,
        cif_dir=cif_dir,
        url_template=cfg["rcsb_cif_url_template"],
        max_workers=int(cfg.get("download_workers", 24)),
    )

    print("[3/7] Parsing mmCIF structures across workers ...", flush=True)
    entries_by_pid: dict[str, list[dict]] = defaultdict(list)
    parse_dropped_by_mod: dict[str, list[dict]] = {"paired_hl": [], "vhh": []}

    for mod, entries in filtered_by_mod.items():
        for entry in entries:
            pid = entry["pdb_id"]
            if pid not in cif_map:
                parse_dropped_by_mod[mod].append({
                    "sample_id": entry["sample_id"],
                    "pdb_id": pid,
                    "stage": f"download_{mod}",
                    "reason": "cif_download_failed",
                })
            else:
                entries_by_pid[pid].append(entry)

    resolved_by_mod: dict[str, list[dict]] = {"paired_hl": [], "vhh": []}
    tasks = [(str(cif_map[pid]), entries) for pid, entries in sorted(entries_by_pid.items())]
    parse_workers = int(cfg.get("parse_workers", 16))
    with ProcessPoolExecutor(max_workers=parse_workers) as pool:
        futures = [pool.submit(_parse_cif_group_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futures):
            res_list, drop_list = fut.result()
            done += 1
            for item in res_list:
                resolved_by_mod[item["entry"]["modality"]].append(item)
            for d in drop_list:
                mod = "paired_hl" if d["stage"].endswith("paired_hl") else "vhh"
                parse_dropped_by_mod[mod].append(d)
            if done % 1000 == 0 or done == len(tasks):
                print(f"    ... parsed {done}/{len(tasks)} PDBs", flush=True)

    for mod in ("paired_hl", "vhh"):
        resolved_by_mod[mod].sort(key=lambda x: x["entry"]["sample_id"])
    print(
        f"  mmCIF resolved -> paired_hl={len(resolved_by_mod['paired_hl'])}, "
        f"vhh={len(resolved_by_mod['vhh'])}"
    )

    print("[4/7] Running lab Abalign_Linux (IMGT) for paired_hl (H+L) and vhh (H) ...", flush=True)
    abalign_dir = Path(cfg["abalign_dir"])
    abalign_threads = int(cfg.get("abalign_threads", 16))

    paired_abalign_dir = paired_dir / "abalign"
    vhh_abalign_dir = vhh_dir / "abalign"

    write_fasta([(r["entry"]["sample_id"], r["h_input_seq"]) for r in resolved_by_mod["paired_hl"]], paired_abalign_dir / "heavy_chains.fasta")
    write_fasta([(r["entry"]["sample_id"], r["l_input_seq"]) for r in resolved_by_mod["paired_hl"]], paired_abalign_dir / "light_chains.fasta")
    write_fasta([(r["entry"]["sample_id"], r["h_input_seq"]) for r in resolved_by_mod["vhh"]], vhh_abalign_dir / "heavy_chains.fasta")

    ph_temp = run_abalign(paired_abalign_dir / "heavy_chains.fasta", paired_abalign_dir / "heavy_msa.fas", paired_abalign_dir / "heavy_numbering.txt", "H", abalign_dir, abalign_threads)
    pl_temp = run_abalign(paired_abalign_dir / "light_chains.fasta", paired_abalign_dir / "light_msa.fas", paired_abalign_dir / "light_numbering.txt", "L", abalign_dir, abalign_threads)
    vh_temp = run_abalign(vhh_abalign_dir / "heavy_chains.fasta", vhh_abalign_dir / "heavy_msa.fas", vhh_abalign_dir / "heavy_numbering.txt", "H", abalign_dir, abalign_threads)

    ph_ann, ph_rej = parse_abalign_temp(ph_temp)
    pl_ann, pl_rej = parse_abalign_temp(pl_temp)
    vh_ann, vh_rej = parse_abalign_temp(vh_temp)
    print(
        f"  Abalign annotated -> paired H={len(ph_ann)}, paired L={len(pl_ann)}, vhh H={len(vh_ann)}"
    )

    print("[5/7] Aligning Fv slices, screening QC & gaps, and running local PDBFixer+OpenMM relax ...", flush=True)
    min_h = int(cfg.get("min_fv_len_h", 70))
    max_h = int(cfg.get("max_fv_len_h", 170))
    min_l = int(cfg.get("min_fv_len_l", 70))
    max_l = int(cfg.get("max_fv_len_l", 160))
    max_cdr_gap = int(cfg.get("max_cdr_consecutive_missing", 2))
    max_miss_frac = float(cfg.get("max_fv_missing_frac_for_repair", 0.15))
    max_ca_dist = float(cfg.get("max_ab_ag_ca_dist_angstrom", 15.0))

    qc_dropped_by_mod: dict[str, list[dict]] = {"paired_hl": [], "vhh": []}
    intact_by_mod: dict[str, list[dict]] = {"paired_hl": [], "vhh": []}
    repair_queue: list[dict] = []

    def _screen_resolved(mod: str, h_ann: dict, h_rej: list, l_ann: dict | None = None, l_rej: list | None = None) -> None:
        h_rej_map = dict(h_rej)
        l_rej_map = dict(l_rej or [])
        has_light = mod == "paired_hl"

        for item in resolved_by_mod[mod]:
            e = item["entry"]
            sid = e["sample_id"]
            pid = e["pdb_id"]

            def _drop(stage: str, reason: str) -> None:
                qc_dropped_by_mod[mod].append({"sample_id": sid, "pdb_id": pid, "stage": stage, "reason": reason})

            if sid not in h_ann:
                _drop("abalign_h", h_rej_map.get(sid, "not_annotated_h"))
                continue
            if has_light and (l_ann is None or sid not in l_ann):
                _drop("abalign_l", l_rej_map.get(sid, "not_annotated_l"))
                continue

            ha = h_ann[sid]
            if not (min_h <= len(ha["fv_seq"]) <= max_h):
                _drop("qc_length", f"h_fv_len_out_of_range:{len(ha['fv_seq'])}")
                continue
            h_span, err_h = align_fv_to_pdb_chain(ha["fv_seq"], item["h_window_residues"])
            if h_span is None:
                _drop("fv_align_h", err_h or "fv_not_in_cif")
                continue
            h_fv_res = item["h_window_residues"][h_span[0]:h_span[1]]
            h_cdr_pos = {
                "H1": ha["cdr_positions"]["CDR1"],
                "H2": ha["cdr_positions"]["CDR2"],
                "H3": ha["cdr_positions"]["CDR3"],
            }
            h_gap_status, h_gap_info = classify_fv_gaps(h_fv_res, h_cdr_pos, max_cdr_gap, max_miss_frac)
            if h_gap_status in ("cdr_large_gap", "excess_missing", "broken_peptide_bond"):
                _drop("qc_fv_gaps", f"h_{h_gap_status}:{h_gap_info}")
                continue

            la = None
            l_fv_res: list[dict] = []
            l_cdr_pos: dict[str, list[int]] = {}
            l_gap_status = "intact"
            if has_light:
                assert l_ann is not None
                la = l_ann[sid]
                if not (min_l <= len(la["fv_seq"]) <= max_l):
                    _drop("qc_length", f"l_fv_len_out_of_range:{len(la['fv_seq'])}")
                    continue
                l_span, err_l = align_fv_to_pdb_chain(la["fv_seq"], item["l_window_residues"])
                if l_span is None:
                    _drop("fv_align_l", err_l or "fv_not_in_cif")
                    continue
                l_fv_res = item["l_window_residues"][l_span[0]:l_span[1]]
                l_cdr_pos = {
                    "L1": la["cdr_positions"]["CDR1"],
                    "L2": la["cdr_positions"]["CDR2"],
                    "L3": la["cdr_positions"]["CDR3"],
                }
                l_gap_status, l_gap_info = classify_fv_gaps(l_fv_res, l_cdr_pos, max_cdr_gap, max_miss_frac)
                if l_gap_status in ("cdr_large_gap", "excess_missing", "broken_peptide_bond"):
                    _drop("qc_fv_gaps", f"l_{l_gap_status}:{l_gap_info}")
                    continue

            ag_all_res = [res for cid in item["ag_label_ids"] for res in item["ag_chains_residues"][cid]]
            min_dist = _compute_min_ca_dist(h_fv_res + l_fv_res, ag_all_res)
            if min_dist is None or min_dist > max_ca_dist:
                _drop("qc_contact", f"ab_ag_no_contact:{min_dist}")
                continue

            ag_seqs = [
                "".join(r["aa"] for r in item["ag_chains_residues"][cid])
                for cid in item["ag_label_ids"]
            ]
            cdr_seq = _concat_cdr_tokens(ha["cdr_positions"], ha["fv_seq"])
            if has_light and la is not None:
                cdr_seq += _concat_cdr_tokens(la["cdr_positions"], la["fv_seq"])

            rec = {
                "sample_id": sid,
                "pdb_id": pid,
                "modality": mod,
                "has_light_chain": has_light,
                "is_scfv": e["is_scfv"],
                "is_locally_repaired": False,
                "pdb_date": e["pdb_date"],
                "resolution": e["resolution"],
                "cif_path": item["cif_path"],
                "h_label_id": item["h_label_id"],
                "l_label_id": item["l_label_id"],
                "ag_label_ids": item["ag_label_ids"],
                "h_auth_id": item["h_auth_id"],
                "l_auth_id": item["l_auth_id"],
                "ag_auth_ids": item["ag_auth_ids"],
                "h_seq": ha["fv_seq"],
                "l_seq": la["fv_seq"] if la is not None else "",
                "ag_seqs": ag_seqs,
                "h_fv_residues": h_fv_res,
                "l_fv_residues": l_fv_res,
                "ag_chains_residues": item["ag_chains_residues"],
                "h_cdr_positions": h_cdr_pos,
                "l_cdr_positions": l_cdr_pos,
                "cdr_cluster_seq": cdr_seq,
                "v_gene_h": ha["v_gene"],
                "j_gene_h": ha["j_gene"],
                "species_h": ha["species"],
                "v_gene_l": la["v_gene"] if la is not None else "",
                "j_gene_l": la["j_gene"] if la is not None else "",
                "species_l": la["species"] if la is not None else "",
                "min_ab_ag_ca_dist": min_dist,
            }

            if h_gap_status == "repairable" or l_gap_status == "repairable":
                repair_queue.append(rec)
            else:
                total_res = len(h_fv_res) + len(l_fv_res) + len(ag_all_res)
                valid_res = sum(r["valid"] for r in h_fv_res) + sum(r["valid"] for r in l_fv_res) + sum(r["valid"] for r in ag_all_res)
                rec["valid_bb_frac"] = valid_res / total_res
                intact_by_mod[mod].append(rec)

    _screen_resolved("paired_hl", ph_ann, ph_rej, pl_ann, pl_rej)
    _screen_resolved("vhh", vh_ann, vh_rej)

    print(
        f"  Intact (0 internal Fv gaps): paired={len(intact_by_mod['paired_hl'])}, vhh={len(intact_by_mod['vhh'])}; "
        f"Repair queue (PDBFixer+OpenMM): {len(repair_queue)}",
        flush=True,
    )

    if repair_queue:
        relax_workers = int(cfg.get("relax_workers", 16))
        relax_timeout = int(cfg.get("relax_timeout_sec", 60))
        rec_by_sid = {(r["modality"], r["sample_id"]): r for r in repair_queue}
        tasks_rep = [
            (
                (r["modality"], r["sample_id"]),
                r["cif_path"],
                r["h_label_id"],
                r["h_fv_residues"],
                r["l_label_id"] if r["has_light_chain"] else None,
                r["l_fv_residues"] if r["has_light_chain"] else None,
            )
            for r in repair_queue
        ]
        repaired_ok = 0
        repaired_fail = 0
        done_rep = 0
        with ProcessPoolExecutor(max_workers=relax_workers) as pool:
            fut_to_key = {pool.submit(_worker_repair_task, t): t[0] for t in tasks_rep}
            for fut in as_completed(fut_to_key):
                done_rep += 1
                key = fut_to_key[fut]
                mod, sid = key
                rec = rec_by_sid[key]
                try:
                    _, h_out, l_out, err = fut.result(timeout=relax_timeout)
                except Exception as exc:
                    h_out, l_out, err = None, None, f"worker_timeout_or_err:{exc}"

                if h_out is None or (rec["has_light_chain"] and l_out is None) or err is not None:
                    repaired_fail += 1
                    qc_dropped_by_mod[mod].append({
                        "sample_id": sid,
                        "pdb_id": rec["pdb_id"],
                        "stage": "local_repair",
                        "reason": err or "repair_failed",
                    })
                else:
                    rec["h_fv_residues"] = h_out
                    if rec["has_light_chain"]:
                        assert l_out is not None
                        rec["l_fv_residues"] = l_out
                    rec["is_locally_repaired"] = True
                    ag_all_res = [res for cid in rec["ag_label_ids"] for res in rec["ag_chains_residues"][cid]]
                    total_res = len(rec["h_fv_residues"]) + len(rec["l_fv_residues"]) + len(ag_all_res)
                    valid_res = (
                        sum(r["valid"] for r in rec["h_fv_residues"])
                        + sum(r["valid"] for r in rec["l_fv_residues"])
                        + sum(r["valid"] for r in ag_all_res)
                    )
                    rec["valid_bb_frac"] = valid_res / total_res
                    intact_by_mod[mod].append(rec)
                    repaired_ok += 1

                if done_rep % 100 == 0 or done_rep == len(tasks_rep):
                    print(
                        f"    ... repaired {done_rep}/{len(tasks_rep)} (ok={repaired_ok}, fail={repaired_fail})",
                        flush=True,
                    )

        print(f"  Local PDBFixer+OpenMM repair finished: ok={repaired_ok}, failed={repaired_fail}", flush=True)

    print("[6/7] Deduplicating, MMseqs2 clustering, splitting, and serializing ...", flush=True)
    abmpnn_pdbids = load_abmpnn_pdbids(cfg["abmpnn_splits_csv"])
    tokenizer = BertTokenizer(vocab_file=str(cfg["vocab_file"]), do_lower_case=False)

    summary_dropped_paired = [d for d in summary_dropped if d["stage"] == "summary_paired"]
    summary_dropped_vhh = [d for d in summary_dropped if d["stage"] == "summary_vhh"]

    paired_result = _finalize_modality_dataset(
        modality="paired_hl",
        qc_passed=intact_by_mod["paired_hl"],
        summary_dropped=summary_dropped_paired,
        parse_dropped=parse_dropped_by_mod["paired_hl"],
        qc_dropped=qc_dropped_by_mod["paired_hl"],
        abalign_stats={"abalign_annotated_h": len(ph_ann), "abalign_annotated_l": len(pl_ann)},
        out_dir=paired_dir,
        results_dir=results_dir,
        tmp_dir=tmp_dir,
        cfg=cfg,
        abmpnn_pdbids=abmpnn_pdbids,
        tokenizer=tokenizer,
    )

    vhh_result = _finalize_modality_dataset(
        modality="vhh",
        qc_passed=intact_by_mod["vhh"],
        summary_dropped=summary_dropped_vhh,
        parse_dropped=parse_dropped_by_mod["vhh"],
        qc_dropped=qc_dropped_by_mod["vhh"],
        abalign_stats={"abalign_annotated_h": len(vh_ann), "abalign_annotated_l": 0},
        out_dir=vhh_dir,
        results_dir=results_dir,
        tmp_dir=tmp_dir,
        cfg=cfg,
        abmpnn_pdbids=abmpnn_pdbids,
        tokenizer=tokenizer,
    )

    print("[7/7] Cleaning build temp directory ...", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"paired_hl_6cdr": paired_result, "vhh_3cdr": vhh_result}

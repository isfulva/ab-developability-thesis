"""Exact deduplication, MMseqs2 sequence clustering, and benchmark-aligned splitting."""

from __future__ import annotations

import csv
import hashlib
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2, "none": 3}


def load_abmpnn_splits(csv_path: Path | str) -> dict[tuple[str, str], str]:
    """Load AbMPNN SAbDab official splits keyed by (pdbid_lower, fabid)."""
    mapping: dict[tuple[str, str], str] = {}
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pdbid = row["pdbid"].strip().lower()
            fabid = row["fabid"].strip()
            split = row["split"].strip().lower()
            if split in ("train", "valid", "test"):
                mapping[(pdbid, fabid)] = split
    return mapping


def deduplicate_exact(
    records: list[dict],
    abmpnn_map: dict[tuple[str, str], str],
) -> tuple[list[dict], list[dict]]:
    """Deduplicate identical (H_Fv, L_Fv, sorted AG) complexes deterministically."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        abmpnn_sp = abmpnn_map.get((rec["pdb_id"].lower(), rec["fab_id"]), "none")
        enriched = dict(rec)
        enriched["abmpnn_split"] = abmpnn_sp
        ag_key = "/".join(sorted(enriched["ag_seqs"]))
        raw_key = f"{enriched['h_seq']}|{enriched['l_seq']}|{ag_key}"
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        groups[digest].append(enriched)

    kept: list[dict] = []
    removed: list[dict] = []

    def _rank_key(item: dict) -> tuple[int, float, str]:
        prio = _SPLIT_PRIORITY.get(item["abmpnn_split"], 3)
        valid_frac = float(item.get("valid_bb_frac", 0.0))
        return (prio, -valid_frac, item["sample_id"])

    for digest in sorted(groups.keys()):
        members = sorted(groups[digest], key=_rank_key)
        winner = members[0]
        kept.append(winner)
        for loser in members[1:]:
            removed.append({
                "sample_id": loser["sample_id"],
                "pdb_id": loser["pdb_id"],
                "stage": "exact_dedup",
                "reason": f"duplicate_of:{winner['sample_id']}",
            })

    kept.sort(key=lambda r: r["sample_id"])
    return kept, removed


def run_mmseqs_cluster(
    seq_items: list[tuple[str, str]],
    min_seq_id: float,
    cov: float,
    mmseqs_bin: Path | str,
    out_prefix: Path | str,
    tmp_dir: Path | str,
    threads: int = 16,
) -> dict[str, int]:
    """Run MMseqs2 easy-cluster and return {item_id: canonical_cluster_id}."""
    if not seq_items:
        return {}

    prefix_path = Path(out_prefix).resolve()
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(tmp_dir).resolve()
    tmp_path.mkdir(parents=True, exist_ok=True)

    fasta_path = prefix_path.with_suffix(".fasta")
    with open(fasta_path, "w", encoding="utf-8") as fh:
        for item_id, seq in seq_items:
            if not seq:
                raise ValueError(f"Empty sequence for MMseqs item {item_id}")
            fh.write(f">{item_id}\n{seq}\n")

    cmd = [
        str(mmseqs_bin),
        "easy-cluster",
        str(fasta_path),
        str(prefix_path),
        str(tmp_path),
        "--min-seq-id", str(min_seq_id),
        "--cov-mode", "0",
        "-c", str(cov),
        "--threads", str(threads),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    cluster_tsv = Path(f"{prefix_path}_cluster.tsv")
    rep_to_cid: dict[str, int] = {}
    cluster_map: dict[str, int] = {}
    with open(cluster_tsv, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rep, member = line.split("\t")
            if rep not in rep_to_cid:
                rep_to_cid[rep] = len(rep_to_cid)
            cluster_map[member] = rep_to_cid[rep]

    expected_ids = {item_id for item_id, _ in seq_items}
    if set(cluster_map.keys()) != expected_ids:
        missing = expected_ids - set(cluster_map.keys())
        raise RuntimeError(
            f"MMseqs cluster TSV missing {len(missing)} items (first 5: {sorted(missing)[:5]})"
        )
    return cluster_map


def _validate_splits(
    records: list[dict],
    split_map: dict[str, str],
    ab_cluster_map: dict[str, int],
) -> None:
    """Assert zero cluster leakage, zero exact Ab leakage, and AbMPNN alignment."""
    split_clusters: dict[str, set[int]] = defaultdict(set)
    split_fv_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for rec in records:
        sid = rec["sample_id"]
        sp = split_map[sid]
        cid = ab_cluster_map[sid]
        split_clusters[sp].add(cid)
        split_fv_pairs[sp].add((rec["h_seq"], rec["l_seq"]))

        abmpnn_sp = rec["abmpnn_split"]
        if abmpnn_sp == "test" and sp != "test":
            raise AssertionError(f"AbMPNN test sample {sid} placed in {sp}")
        if abmpnn_sp == "train" and sp == "val":
            raise AssertionError(f"AbMPNN train sample {sid} leaked into val")

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        c_overlap = split_clusters[a] & split_clusters[b]
        if c_overlap:
            raise AssertionError(f"Cluster overlap between {a} and {b}: {len(c_overlap)}")
        s_overlap = split_fv_pairs[a] & split_fv_pairs[b]
        if s_overlap:
            raise AssertionError(f"Exact (H,L) sequence overlap between {a} and {b}: {len(s_overlap)}")


def assign_benchmark_aligned_splits(
    records: list[dict],
    ab_cluster_map: dict[str, int],
    abmpnn_map: dict[tuple[str, str], str],
    target_ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 42,
) -> tuple[dict[str, str], dict]:
    """Assign cluster-disjoint train/val/test splits aligned with AbMPNN."""
    clusters: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if "abmpnn_split" not in rec:
            rec["abmpnn_split"] = abmpnn_map.get((rec["pdb_id"].lower(), rec["fab_id"]), "none")
        cid = ab_cluster_map[rec["sample_id"]]
        clusters[cid].append(rec)

    cluster_split: dict[int, str] = {}
    cluster_has_abmpnn_train: dict[int, bool] = {}
    unpinned_cids: list[int] = []
    mixed_test_train_cids: list[int] = []

    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        abmpnn_set = {m["abmpnn_split"] for m in members}
        has_test = "test" in abmpnn_set
        has_valid = "valid" in abmpnn_set
        has_train = "train" in abmpnn_set
        cluster_has_abmpnn_train[cid] = has_train

        if has_test:
            cluster_split[cid] = "test"
            if has_train:
                mixed_test_train_cids.append(cid)
        elif has_valid and not has_train:
            cluster_split[cid] = "val"
        elif has_train:
            cluster_split[cid] = "train"
        else:
            unpinned_cids.append(cid)

    split_counts = Counter()
    for cid, sp in cluster_split.items():
        split_counts[sp] += len(clusters[cid])

    total_n = len(records)
    target_test = int(round(total_n * target_ratios[2]))
    target_val = int(round(total_n * target_ratios[1]))

    rng = np.random.RandomState(seed)
    shuffled_unpinned = list(unpinned_cids)
    rng.shuffle(shuffled_unpinned)

    for cid in shuffled_unpinned:
        sz = len(clusters[cid])
        if split_counts["test"] < target_test:
            sp = "test"
        elif split_counts["val"] < target_val:
            sp = "val"
        else:
            sp = "train"
        cluster_split[cid] = sp
        split_counts[sp] += sz

    split_map: dict[str, str] = {}
    for rec in records:
        sid = rec["sample_id"]
        cid = ab_cluster_map[sid]
        split_map[sid] = cluster_split[cid]

    _validate_splits(records, split_map, ab_cluster_map)

    train_ag_clusters = {
        ag_cid
        for rec in records
        if split_map[rec["sample_id"]] == "train"
        for ag_cid in rec["ag_cluster_ids"]
    }

    for rec in records:
        sid = rec["sample_id"]
        cid = ab_cluster_map[sid]
        sp = split_map[sid]
        rec["split"] = sp
        rec["ab_cluster_id"] = cid
        rec["is_unseen_antigen"] = all(
            ag_cid not in train_ag_clusters for ag_cid in rec["ag_cluster_ids"]
        )
        rec["is_abmpnn_official_test"] = rec["abmpnn_split"] == "test"
        rec["is_abmpnn_clean_test"] = (sp == "test") and (
            not cluster_has_abmpnn_train.get(cid, False)
        )

    cluster_sizes = [len(v) for v in clusters.values()]
    split_cluster_counts = Counter(cluster_split.values())
    unseen_ag_counts = Counter(
        rec["split"] for rec in records if rec["is_unseen_antigen"]
    )
    abmpnn_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        abmpnn_by_split[rec["split"]][rec["abmpnn_split"]] += 1

    report = {
        "total_samples": total_n,
        "num_ab_clusters": len(clusters),
        "max_ab_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
        "median_ab_cluster_size": float(np.median(cluster_sizes)) if cluster_sizes else 0.0,
        "num_singleton_clusters": sum(1 for s in cluster_sizes if s == 1),
        "mixed_abmpnn_test_train_clusters": len(mixed_test_train_cids),
        "split_sample_counts": {sp: int(split_counts[sp]) for sp in ("train", "val", "test")},
        "split_cluster_counts": {sp: int(split_cluster_counts[sp]) for sp in ("train", "val", "test")},
        "abmpnn_official_test_count": sum(1 for r in records if r["is_abmpnn_official_test"]),
        "abmpnn_clean_test_count": sum(1 for r in records if r["is_abmpnn_clean_test"]),
        "unseen_antigen_counts": {sp: int(unseen_ag_counts[sp]) for sp in ("val", "test")},
        "abmpnn_split_breakdown": {sp: dict(abmpnn_by_split[sp]) for sp in ("train", "val", "test")},
    }
    return split_map, report

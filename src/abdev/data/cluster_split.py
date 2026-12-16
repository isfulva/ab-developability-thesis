"""Exact deduplication, MMseqs2 sequence clustering, and zero-leakage post-2024 splitting."""

from __future__ import annotations

import csv
import hashlib
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_abmpnn_pdbids(csv_path: Path | str) -> set[str]:
    """Load all lowercase 4-char PDB IDs referenced by AbMPNN sabdab_splits.csv."""
    pdbids: set[str] = set()
    with open(csv_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("pdbid") or "").strip().lower()
            if pid:
                pdbids.add(pid)
    return pdbids


def deduplicate_exact(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deduplicate identical (H_Fv, L_Fv, sorted AG) complexes, preserving all mutants."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        ag_key = "/".join(sorted(rec["ag_seqs"]))
        raw_key = f"{rec['h_seq']}|{rec['l_seq']}|{ag_key}"
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        groups[digest].append(rec)

    kept: list[dict] = []
    removed: list[dict] = []

    def _rank_key(item: dict) -> tuple[float, int, float, str]:
        return (
            float(item.get("resolution", 99.0)),
            1 if item.get("is_locally_repaired", False) else 0,
            -float(item.get("valid_bb_frac", 0.0)),
            item["sample_id"],
        )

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
    abmpnn_pdbids: set[str],
    post2024_cutoff: str,
) -> None:
    """Assert zero cluster leakage, zero exact Ab leakage, and strict post-2024 test purity."""
    split_clusters: dict[str, set[int]] = defaultdict(set)
    split_ab_seqs: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for rec in records:
        sid = rec["sample_id"]
        sp = split_map[sid]
        cid = ab_cluster_map[sid]
        split_clusters[sp].add(cid)
        split_ab_seqs[sp].add((rec["h_seq"], rec["l_seq"]))

        if sp == "test":
            pdate = rec.get("pdb_date", "")
            if not pdate or pdate < post2024_cutoff:
                raise AssertionError(
                    f"Pre-cutoff sample {sid} (date={pdate}) placed in test"
                )
            if rec["pdb_id"].lower() in abmpnn_pdbids:
                raise AssertionError(
                    f"AbMPNN PDB {rec['pdb_id']} ({sid}) placed in test"
                )

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        c_overlap = split_clusters[a] & split_clusters[b]
        if c_overlap:
            raise AssertionError(f"Cluster overlap between {a} and {b}: {len(c_overlap)}")
        s_overlap = split_ab_seqs[a] & split_ab_seqs[b]
        if s_overlap:
            raise AssertionError(f"Exact antibody sequence overlap between {a} and {b}: {len(s_overlap)}")


def assign_post2024_cluster_splits(
    records: list[dict],
    ab_cluster_map: dict[str, int],
    abmpnn_pdbids: set[str],
    post2024_cutoff: str = "2024/01/01",
    target_ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 42,
) -> tuple[dict[str, str], dict]:
    """Assign cluster-disjoint 80/10/10 splits with pure post-2024 zero-leakage test set."""
    clusters: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        clusters[ab_cluster_map[rec["sample_id"]]].append(rec)

    eligible_test_cids: list[int] = []
    other_cids: list[int] = []
    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        all_post = all(
            bool(m.get("pdb_date"))
            and m["pdb_date"] >= post2024_cutoff
            and m["pdb_id"].lower() not in abmpnn_pdbids
            for m in members
        )
        if all_post:
            eligible_test_cids.append(cid)
        else:
            other_cids.append(cid)

    total_n = len(records)
    target_test = int(round(total_n * target_ratios[2]))
    target_val = int(round(total_n * target_ratios[1]))

    rng = np.random.RandomState(seed)
    shuffled_test_pool = list(eligible_test_cids)
    rng.shuffle(shuffled_test_pool)

    cluster_split: dict[int, str] = {}
    split_counts = Counter()
    remaining_for_train_val: list[int] = []

    for cid in shuffled_test_pool:
        sz = len(clusters[cid])
        if split_counts["test"] < target_test:
            cluster_split[cid] = "test"
            split_counts["test"] += sz
        else:
            remaining_for_train_val.append(cid)

    remaining_pool = sorted(other_cids + remaining_for_train_val)
    rng.shuffle(remaining_pool)

    for cid in remaining_pool:
        sz = len(clusters[cid])
        if split_counts["val"] < target_val:
            sp = "val"
        else:
            sp = "train"
        cluster_split[cid] = sp
        split_counts[sp] += sz

    split_map = {rec["sample_id"]: cluster_split[ab_cluster_map[rec["sample_id"]]] for rec in records}
    _validate_splits(records, split_map, ab_cluster_map, abmpnn_pdbids, post2024_cutoff)

    train_ag_clusters = {
        ag_cid
        for rec in records
        if split_map[rec["sample_id"]] == "train"
        for ag_cid in rec["ag_cluster_ids"]
    }

    for rec in records:
        sid = rec["sample_id"]
        sp = split_map[sid]
        rec["split"] = sp
        rec["ab_cluster_id"] = ab_cluster_map[sid]
        rec["is_unseen_antigen"] = all(
            ag_cid not in train_ag_clusters for ag_cid in rec["ag_cluster_ids"]
        )
        rec["is_post2024_strict"] = sp == "test"

    cluster_sizes = [len(v) for v in clusters.values()]
    split_cluster_counts = Counter(cluster_split.values())
    unseen_ag_counts = Counter(rec["split"] for rec in records if rec["is_unseen_antigen"])

    report = {
        "total_samples": total_n,
        "num_ab_clusters": len(clusters),
        "eligible_post2024_test_clusters": len(eligible_test_cids),
        "eligible_post2024_test_samples": sum(len(clusters[c]) for c in eligible_test_cids),
        "max_ab_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
        "median_ab_cluster_size": float(np.median(cluster_sizes)) if cluster_sizes else 0.0,
        "num_singleton_clusters": sum(1 for s in cluster_sizes if s == 1),
        "split_sample_counts": {sp: int(split_counts[sp]) for sp in ("train", "val", "test")},
        "split_cluster_counts": {sp: int(split_cluster_counts[sp]) for sp in ("train", "val", "test")},
        "post2024_strict_test_count": int(split_counts["test"]),
        "unseen_antigen_counts": {sp: int(unseen_ag_counts[sp]) for sp in ("val", "test")},
    }
    return split_map, report

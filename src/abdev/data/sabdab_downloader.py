"""SAbDab2 summary fetcher, row filter, and concurrent RCSB mmCIF downloader."""

from __future__ import annotations

import csv
import gzip
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

PAIRED_TYPES = {"FAB", "FV", "FAB+FC"}


def _normalize_pdb_id(raw_pdb: str) -> str:
    val = (raw_pdb or "").strip().lower()
    if val.startswith("pdb_0000") and len(val) == 12:
        return val[8:]
    if "_" in val:
        val = val.split("_")[-1]
    return val[:4]


def _normalize_date(raw_date: str) -> str:
    """Normalize SAbDab2 dates into YYYY/MM/DD when parseable, else empty."""
    s = (raw_date or "").strip()
    if not s:
        return ""
    if re.match(r"^\d{4}/\d{2}/\d{2}$", s):
        return s
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s.replace("-", "/")
    if re.match(r"^\d{2}/\d{2}/\d{2}$", s):
        mm, dd, yy = s.split("/")
        yr = int(yy)
        full_yr = (2000 + yr) if yr < 50 else (1900 + yr)
        return f"{full_yr:04d}/{mm}/{dd}"
    return s


def _parse_resolution(raw_res: str) -> float | None:
    s = (raw_res or "").strip()
    if not s or s.upper() == "NA":
        return None
    try:
        val = float(s)
        return val if val > 0 else None
    except ValueError:
        return None


def _antigen_type_passes(
    raw_ag_type: str,
    allowed_ag_types: Iterable[str],
    disallowed_ag_types: Iterable[str],
) -> bool:
    allowed = {t.strip().upper() for t in allowed_ag_types}
    disallowed = {t.strip().upper() for t in disallowed_ag_types}
    tokens = [t.strip().upper() for t in (raw_ag_type or "").split("|") if t.strip()]
    if not tokens:
        return False
    if any(t in disallowed for t in tokens):
        return False
    return any(t in allowed for t in tokens)


def sanitize_sample_id(raw_instance: str) -> str:
    val = (raw_instance or "").strip()
    if val.startswith("pdb_0000") and len(val) > 8:
        val = val[8:]
    return re.sub(r"[^A-Za-z0-9._-]", "_", val)


def filter_sabdab2_rows(
    all_rows: list[dict],
    sdh_rows: list[dict],
    max_resolution: float = 5.0,
    allowed_ag_types: Iterable[str] = ("PROTEIN", "PEPTIDE"),
    disallowed_ag_types: Iterable[str] = ("NUCLEIC-ACID", "NUCLEIC", "DNA", "RNA", "HAPTEN"),
) -> tuple[dict[str, list[dict]], list[dict]]:
    """Filter SAbDab2 all-summary and all-sd-h-summary into paired_hl and vhh tables."""
    paired: list[dict] = []
    vhh: list[dict] = []
    dropped: list[dict] = []
    seen_ids_paired: set[str] = set()
    seen_ids_vhh: set[str] = set()

    def _base_parse(row: dict, modality: str) -> tuple[dict | None, str | None]:
        sample_id = sanitize_sample_id(row.get("INSTANCE", ""))
        pdb_id = _normalize_pdb_id(row.get("PDB", ""))
        if not sample_id or len(pdb_id) != 4:
            return None, "invalid_id"

        method = (row.get("method") or "").strip().upper()
        if "NMR" in method:
            return None, "nmr_excluded"

        res = _parse_resolution(row.get("resolution", ""))
        if res is None or res > max_resolution:
            return None, f"resolution_out_of_range:{row.get('resolution', '')}"

        ag_raw = (row.get("antigen_chain") or "").strip()
        if not ag_raw or ag_raw.upper() == "NA":
            return None, "missing_antigen_chain"

        if not _antigen_type_passes(
            row.get("antigen_type", ""), allowed_ag_types, disallowed_ag_types
        ):
            return None, f"antigen_type_filtered:{row.get('antigen_type', '')}"

        h_chain = (row.get("Hchain") or "").strip()
        l_chain = (row.get("Lchain") or "").strip()
        if not h_chain or h_chain.upper() == "NA":
            return None, "missing_h_chain"

        ag_chains = [x.strip() for x in ag_raw.split("|") if x.strip() and x.strip().upper() != "NA"]
        if not ag_chains:
            return None, "empty_antigen_chains"

        ab_type = (row.get("type") or "").strip().upper()
        is_scfv = (row.get("chainsharing_construct") or "").strip().upper() == "SCFV"
        pdb_date = _normalize_date(row.get("date", ""))

        return {
            "sample_id": sample_id,
            "pdb_id": pdb_id,
            "modality": modality,
            "ab_type": ab_type,
            "is_scfv": is_scfv,
            "h_chain_raw": h_chain,
            "l_chain_raw": "" if l_chain.upper() == "NA" else l_chain,
            "ag_chains_raw": ag_chains,
            "antigen_type": (row.get("antigen_type") or "").strip(),
            "vh_seq_meta": (row.get("VH") or "").strip(),
            "vl_seq_meta": (row.get("VL") or "").strip(),
            "resolution": res,
            "pdb_date": pdb_date,
            "method": method,
        }, None

    for row in all_rows:
        ab_type = (row.get("type") or "").strip().upper()
        if ab_type not in PAIRED_TYPES:
            continue
        parsed, err = _base_parse(row, modality="paired_hl")
        if parsed is None:
            dropped.append({
                "sample_id": sanitize_sample_id(row.get("INSTANCE", "")),
                "pdb_id": _normalize_pdb_id(row.get("PDB", "")),
                "stage": "summary_paired",
                "reason": err or "filtered",
            })
            continue
        if not parsed["l_chain_raw"]:
            dropped.append({
                "sample_id": parsed["sample_id"],
                "pdb_id": parsed["pdb_id"],
                "stage": "summary_paired",
                "reason": "missing_l_chain",
            })
            continue
        if parsed["h_chain_raw"] == parsed["l_chain_raw"]:
            dropped.append({
                "sample_id": parsed["sample_id"],
                "pdb_id": parsed["pdb_id"],
                "stage": "summary_paired",
                "reason": "h_equals_l_chain",
            })
            continue
        if parsed["sample_id"] in seen_ids_paired:
            continue
        seen_ids_paired.add(parsed["sample_id"])
        paired.append(parsed)

    for row in sdh_rows:
        ab_type = (row.get("type") or "").strip().upper()
        if ab_type != "SD-H":
            continue
        parsed, err = _base_parse(row, modality="vhh")
        if parsed is None:
            dropped.append({
                "sample_id": sanitize_sample_id(row.get("INSTANCE", "")),
                "pdb_id": _normalize_pdb_id(row.get("PDB", "")),
                "stage": "summary_vhh",
                "reason": err or "filtered",
            })
            continue
        parsed["l_chain_raw"] = ""
        parsed["vl_seq_meta"] = ""
        if parsed["sample_id"] in seen_ids_vhh:
            continue
        seen_ids_vhh.add(parsed["sample_id"])
        vhh.append(parsed)

    return {"paired_hl": paired, "vhh": vhh}, dropped


def download_file_with_retries(
    url: str,
    dest_path: Path,
    max_retries: int = 5,
    timeout: int = 240,
) -> Path:
    """Download a file atomically with retries."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "abdev-pipeline/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(part_path, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if part_path.stat().st_size == 0:
                raise RuntimeError(f"Empty response from {url}")
            os.replace(part_path, dest_path)
            return dest_path
        except Exception as exc:
            last_err = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(15, 2 * attempt))

    raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {last_err}")


def _is_valid_gzip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with gzip.open(path, "rb") as gz:
            data = gz.read(512)
        return len(data) > 0
    except Exception:
        return False


def download_cif_gz_batch(
    pdb_ids: Iterable[str],
    cif_dir: Path,
    url_template: str = "https://files.rcsb.org/download/{pdb_id}.cif.gz",
    max_workers: int = 24,
    max_retries: int = 4,
    timeout: int = 45,
) -> dict[str, Path]:
    """Download missing or corrupt .cif.gz structures concurrently from RCSB."""
    cif_dir.mkdir(parents=True, exist_ok=True)
    unique_pids = sorted({pid.lower() for pid in pdb_ids})
    ready: dict[str, Path] = {}
    todo: list[str] = []

    for pid in unique_pids:
        target = cif_dir / f"{pid}.cif.gz"
        if _is_valid_gzip(target):
            ready[pid] = target
        else:
            if target.exists():
                target.unlink(missing_ok=True)
            todo.append(pid)

    print(f"  mmCIF cache hit: {len(ready)}/{len(unique_pids)}, downloading {len(todo)} ...")
    if not todo:
        return ready

    failed: list[tuple[str, str]] = []

    def _fetch_one(pid: str) -> tuple[str, Path | None, str | None]:
        url = url_template.format(pdb_id=pid.lower())
        target = cif_dir / f"{pid}.cif.gz"
        part = cif_dir / f"{pid}.cif.gz.part"
        err_msg = None
        for attempt in range(1, max_retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "abdev-pipeline/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
                    out.write(resp.read())
                if not _is_valid_gzip(part):
                    raise RuntimeError("Corrupt gzip payload")
                os.replace(part, target)
                return pid, target, None
            except Exception as exc:
                err_msg = str(exc)
                part.unlink(missing_ok=True)
                if attempt < max_retries:
                    time.sleep(min(8, attempt * 1.5))
        return pid, None, err_msg

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, pid) for pid in todo]
        for fut in as_completed(futures):
            pid, path, err = fut.result()
            done += 1
            if path is not None:
                ready[pid] = path
            else:
                failed.append((pid, err or "unknown"))
            if done % 500 == 0 or done == len(todo):
                print(f"    ... downloaded {done}/{len(todo)} (failed={len(failed)})")

    if failed:
        print(f"  WARNING: {len(failed)} PDB downloads failed (first 5: {failed[:5]})")
    return ready


def load_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))

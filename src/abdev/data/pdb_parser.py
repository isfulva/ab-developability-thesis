"""PDB parsing and complex candidate extraction for paired H+L antibodies."""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
UNK_AA_IDX = 20

AA_3TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

BACKBONE_ATOMS = ("N", "CA", "C", "O")
ATOM_INDEX = {name: idx for idx, name in enumerate(BACKBONE_ATOMS)}
_PAIRED_HL_RE = re.compile(
    r"HCHAIN=([^\s]*)\s+LCHAIN=([^\s]*)\s+AGCHAIN=([^\s]*)\s+AGTYPE=(.*)$"
)


def parse_paired_hl_header(
    pdb_path: Path | str,
    allowed_ag_types: Iterable[str] = ("PROTEIN", "PEPTIDE"),
) -> tuple[dict | None, str | None]:
    """Parse SAbDab PAIRED_HL REMARK metadata from a PDB header."""
    allowed = {t.upper() for t in allowed_ag_types}
    paired_line = None

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("REMARK") and "PAIRED_HL" in line:
                paired_line = line.strip()
                break
            if line.startswith(("ATOM", "HETATM", "MODEL")):
                break

    if paired_line is None:
        return None, "no_paired_hl_header"

    match = _PAIRED_HL_RE.search(paired_line)
    if match is None:
        return None, "malformed_paired_hl_header"

    h_chain, l_chain, ag_raw, agtype_raw = (g.strip() for g in match.groups())
    if not h_chain or h_chain == "NA" or not l_chain or l_chain == "NA":
        return None, "missing_h_or_l_chain"

    if h_chain == l_chain:
        return None, "h_equals_l_chain"

    ag_tokens = [x.strip() for x in ag_raw.split(";")]
    agtype_tokens = [x.strip().upper() for x in agtype_raw.split(";") if x.strip()]

    if not agtype_tokens or any(t not in allowed for t in agtype_tokens):
        return None, "non_protein_antigen"

    ag_chains: list[str] = []
    seen_ag: set[str] = set()
    for cid in ag_tokens:
        if not cid or cid == "NA" or cid in (h_chain, l_chain) or cid in seen_ag:
            continue
        seen_ag.add(cid)
        ag_chains.append(cid)

    if not ag_chains:
        return None, "no_valid_ag_chain"

    return {
        "h_chain": h_chain,
        "l_chain": l_chain,
        "ag_chains": ag_chains,
        "ag_types": agtype_tokens,
    }, None


def read_pdb_chains(
    pdb_path: Path | str,
    target_chains: Iterable[str],
) -> dict[str, list[dict]]:
    """Read backbone N/CA/C/O coordinates from ATOM records of model 1."""
    target_set = set(target_chains)
    raw_chains: dict[str, OrderedDict[tuple[str, str], dict]] = {
        cid: OrderedDict() for cid in target_set
    }
    saw_atom_or_model = False

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                if saw_atom_or_model:
                    break
                saw_atom_or_model = True
                continue
            if line.startswith("ENDMDL"):
                if saw_atom_or_model:
                    break
                continue
            if not line.startswith("ATOM"):
                continue

            saw_atom_or_model = True
            chain_id = line[21]
            if chain_id not in target_set:
                continue

            altloc = line[16]
            if altloc not in (" ", "A"):
                continue

            res_name = line[17:20].strip()
            aa = AA_3TO1.get(res_name)
            if aa is None:
                continue

            atom_name = line[12:16].strip()
            atom_idx = ATOM_INDEX.get(atom_name)
            if atom_idx is None:
                continue

            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            res_key = (line[22:26].strip(), line[26])
            chain_map = raw_chains[chain_id]
            if res_key not in chain_map:
                coords = np.full((4, 3), np.nan, dtype=np.float32)
                chain_map[res_key] = {
                    "aa": aa,
                    "res_id": res_key,
                    "coords": coords,
                }
            entry = chain_map[res_key]
            if np.isnan(entry["coords"][atom_idx, 0]):
                entry["coords"][atom_idx] = (x, y, z)

    out: dict[str, list[dict]] = {}
    for cid, res_map in raw_chains.items():
        residues = []
        for entry in res_map.values():
            valid = bool(np.isfinite(entry["coords"]).all())
            residues.append({
                "aa": entry["aa"],
                "res_id": entry["res_id"],
                "coords": entry["coords"],
                "valid": valid,
            })
        out[cid] = residues
    return out


def extract_complex_candidates(
    source_pdb_dir: Path | str,
    allowed_ag_types: Iterable[str] = ("PROTEIN", "PEPTIDE"),
) -> tuple[list[dict], list[dict]]:
    """Scan a PDB directory and extract paired H+L+AG complex candidates."""
    pdb_files = sorted(Path(source_pdb_dir).glob("*.pdb"))
    candidates: list[dict] = []
    dropped: list[dict] = []

    for pdb_path in pdb_files:
        sample_id = pdb_path.stem
        pdb_id = sample_id[:4].lower()

        header, err = parse_paired_hl_header(pdb_path, allowed_ag_types)
        if header is None:
            dropped.append({
                "sample_id": sample_id,
                "pdb_id": pdb_id,
                "stage": "header_filter",
                "reason": err,
            })
            continue

        h_cid = header["h_chain"]
        l_cid = header["l_chain"]
        ag_cids = header["ag_chains"]
        chains = read_pdb_chains(pdb_path, [h_cid, l_cid, *ag_cids])

        h_res = chains.get(h_cid, [])
        l_res = chains.get(l_cid, [])
        if not any(r["valid"] for r in h_res):
            dropped.append({
                "sample_id": sample_id,
                "pdb_id": pdb_id,
                "stage": "atom_parse",
                "reason": "h_missing_in_atom",
            })
            continue

        if not any(r["valid"] for r in l_res):
            dropped.append({
                "sample_id": sample_id,
                "pdb_id": pdb_id,
                "stage": "atom_parse",
                "reason": "l_missing_in_atom",
            })
            continue

        kept_ag_cids = []
        ag_chains_res = {}
        for ag_cid in ag_cids:
            ag_res = chains.get(ag_cid, [])
            if any(r["valid"] for r in ag_res):
                kept_ag_cids.append(ag_cid)
                ag_chains_res[ag_cid] = ag_res

        if not kept_ag_cids:
            dropped.append({
                "sample_id": sample_id,
                "pdb_id": pdb_id,
                "stage": "atom_parse",
                "reason": "ag_missing_in_atom",
            })
            continue

        candidates.append({
            "sample_id": sample_id,
            "pdb_id": pdb_id,
            "pdb_path": str(pdb_path),
            "h_chain_id": h_cid,
            "l_chain_id": l_cid,
            "ag_chain_ids": kept_ag_cids,
            "ag_types": header["ag_types"],
            "h_residues": h_res,
            "l_residues": l_res,
            "ag_chains_residues": ag_chains_res,
        })

    return candidates, dropped

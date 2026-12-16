"""mmCIF parser aligning _pdbx_poly_seq_scheme with Model-1 backbone coordinates."""

from __future__ import annotations

import gzip
import io
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
UNK_AA_IDX = 20

AA_3TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M",
}

AA_1TO3 = {v: k for k, v in AA_3TO1.items() if k != "MSE"}
BACKBONE_ATOMS = ("N", "CA", "C", "O")
ATOM_INDEX = {name: idx for idx, name in enumerate(BACKBONE_ATOMS)}
_ALLOWED_ALTLOCS = {".", "?", "A", " "}


def _as_list(val) -> list:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def _open_mmcif_text(path: Path | str) -> str:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def parse_mmcif_chains(cif_path: Path | str) -> dict:
    """Parse polymer chains from an mmCIF (.cif or .cif.gz) file."""
    text = _open_mmcif_text(cif_path)
    d = MMCIF2Dict(io.StringIO(text))

    poly_chains: dict[str, dict[int, dict]] = defaultdict(dict)
    label_to_auth: dict[str, str] = {}

    scheme_asym = _as_list(d.get("_pdbx_poly_seq_scheme.asym_id"))
    scheme_seq_id = _as_list(d.get("_pdbx_poly_seq_scheme.seq_id"))
    scheme_mon_id = _as_list(d.get("_pdbx_poly_seq_scheme.mon_id"))
    scheme_strand = _as_list(d.get("_pdbx_poly_seq_scheme.pdb_strand_id"))

    if scheme_asym and len(scheme_asym) == len(scheme_seq_id):
        for asym, sq_s, mon, auth in zip(scheme_asym, scheme_seq_id, scheme_mon_id, scheme_strand):
            try:
                sq = int(sq_s)
            except ValueError:
                continue
            if asym not in label_to_auth and auth not in (".", "?", ""):
                label_to_auth[asym] = auth
            if sq not in poly_chains[asym]:
                mon_up = mon.strip().upper()
                poly_chains[asym][sq] = {
                    "seq_id": sq,
                    "mon_id": "MET" if mon_up == "MSE" else mon_up,
                    "aa": AA_3TO1.get(mon_up, "X"),
                    "coords": np.full((4, 3), np.nan, dtype=np.float32),
                }

    grp_list = _as_list(d.get("_atom_site.group_PDB"))
    atom_list = _as_list(d.get("_atom_site.label_atom_id"))
    comp_list = _as_list(d.get("_atom_site.label_comp_id"))
    lbl_asym_list = _as_list(d.get("_atom_site.label_asym_id"))
    lbl_seq_list = _as_list(d.get("_atom_site.label_seq_id"))
    auth_asym_list = _as_list(d.get("_atom_site.auth_asym_id"))
    alt_list = _as_list(d.get("_atom_site.label_alt_id")) or ["."] * len(grp_list)
    mdl_list = _as_list(d.get("_atom_site.pdbx_PDB_model_num")) or ["1"] * len(grp_list)
    x_list = _as_list(d.get("_atom_site.Cartn_x"))
    y_list = _as_list(d.get("_atom_site.Cartn_y"))
    z_list = _as_list(d.get("_atom_site.Cartn_z"))

    first_model = mdl_list[0] if mdl_list else "1"
    use_fallback_poly = not bool(poly_chains)

    for grp, aname, comp, lasym, lseq, aasym, alt, mdl, xs, ys, zs in zip(
        grp_list, atom_list, comp_list, lbl_asym_list, lbl_seq_list,
        auth_asym_list, alt_list, mdl_list, x_list, y_list, z_list
    ):
        if mdl != first_model or alt not in _ALLOWED_ALTLOCS:
            continue
        comp_up = comp.strip().upper()
        if grp != "ATOM" and not (grp == "HETATM" and comp_up == "MSE"):
            continue
        atom_idx = ATOM_INDEX.get(aname.strip())
        if atom_idx is None:
            continue
        if lasym not in label_to_auth and aasym not in (".", "?", ""):
            label_to_auth[lasym] = aasym
        try:
            sq = int(lseq)
            x, y, z = float(xs), float(ys), float(zs)
        except ValueError:
            continue

        if use_fallback_poly:
            if sq not in poly_chains[lasym]:
                poly_chains[lasym][sq] = {
                    "seq_id": sq,
                    "mon_id": "MET" if comp_up == "MSE" else comp_up,
                    "aa": AA_3TO1.get(comp_up, "X"),
                    "coords": np.full((4, 3), np.nan, dtype=np.float32),
                }

        chain_dict = poly_chains.get(lasym)
        if chain_dict is None or sq not in chain_dict:
            continue
        entry = chain_dict[sq]
        if np.isnan(entry["coords"][atom_idx, 0]):
            entry["coords"][atom_idx] = (x, y, z)

    chains_by_label: dict[str, dict] = {}
    auth_to_labels: dict[str, list[str]] = defaultdict(list)

    for lasym, sq_map in poly_chains.items():
        residues = []
        for sq in sorted(sq_map.keys()):
            item = sq_map[sq]
            valid = bool(np.isfinite(item["coords"]).all())
            residues.append({
                "seq_id": item["seq_id"],
                "mon_id": item["mon_id"],
                "aa": item["aa"],
                "coords": item["coords"],
                "valid": valid,
            })
        seq = "".join(r["aa"] for r in residues)
        n_std = sum(1 for r in residues if r["aa"] != "X")
        n_valid = sum(1 for r in residues if r["valid"])
        auth_id = label_to_auth.get(lasym, lasym)
        is_poly = len(residues) >= 5 and n_std >= 5 and n_valid >= 1
        chains_by_label[lasym] = {
            "label_asym_id": lasym,
            "auth_asym_id": auth_id,
            "residues": residues,
            "seq": seq,
            "is_polypeptide": is_poly,
        }
        auth_to_labels[auth_id].append(lasym)

    return {
        "chains_by_label": chains_by_label,
        "auth_to_labels": dict(auth_to_labels),
    }


def _kmer_score(domain_seq: str, full_seq: str, k: int = 5) -> float:
    if not domain_seq or len(domain_seq) < k or len(full_seq) < k:
        return 0.0
    kmers = {domain_seq[i:i + k] for i in range(len(domain_seq) - k + 1)}
    hits = sum(1 for km in kmers if km in full_seq)
    return hits / max(1, len(kmers))


def _resolve_antibody_chain(
    parsed_cif: dict,
    raw_cid: str,
    domain_seq: str,
    is_scfv: bool,
) -> str | None:
    """Resolve SAbDab2 antibody chain ID to mmCIF label_asym_id."""
    by_label = parsed_cif["chains_by_label"]
    auth_map = parsed_cif["auth_to_labels"]

    auth_ci: dict[str, list[str]] = defaultdict(list)
    for k, vals in auth_map.items():
        auth_ci[k.upper()].extend(vals)
    label_ci = {k.upper(): k for k in by_label}

    candidates: list[str] = []
    search_ids = [raw_cid]
    if is_scfv:
        stripped = re.sub(r"\d+$", "", raw_cid)
        if stripped and stripped != raw_cid:
            search_ids.append(stripped)

    for sid in search_ids:
        for lbl in auth_map.get(sid, []):
            if lbl not in candidates:
                candidates.append(lbl)
        if sid in by_label and sid not in candidates:
            candidates.append(sid)
    for sid in search_ids:
        for lbl in auth_ci.get(sid.upper(), []):
            if lbl not in candidates:
                candidates.append(lbl)
        lbl_match = label_ci.get(sid.upper())
        if lbl_match and lbl_match not in candidates:
            candidates.append(lbl_match)

    poly_candidates = [c for c in candidates if by_label[c]["is_polypeptide"]]
    if domain_seq:
        for c in poly_candidates:
            if domain_seq in by_label[c]["seq"]:
                return c
        if poly_candidates:
            best = max(poly_candidates, key=lambda c: _kmer_score(domain_seq, by_label[c]["seq"]))
            if _kmer_score(domain_seq, by_label[best]["seq"]) >= 0.4:
                return best
        # Global sequence fallback across all polypeptide chains
        for c, info in by_label.items():
            if info["is_polypeptide"] and domain_seq in info["seq"]:
                return c

    return poly_candidates[0] if poly_candidates else None


def _resolve_antigen_chains(
    parsed_cif: dict,
    raw_ag_cids: Iterable[str],
    forbidden_labels: set[str],
) -> list[str]:
    """Resolve polypeptide antigen chains, skipping sugar/ion non-polymer chains."""
    by_label = parsed_cif["chains_by_label"]
    auth_map = parsed_cif["auth_to_labels"]
    auth_ci: dict[str, list[str]] = defaultdict(list)
    for k, vals in auth_map.items():
        auth_ci[k.upper()].extend(vals)
    label_ci = {k.upper(): k for k in by_label}

    kept: list[str] = []
    seen: set[str] = set()
    for cid in raw_ag_cids:
        matched: list[str] = []
        if cid in auth_map:
            matched.extend(auth_map[cid])
        elif cid in by_label:
            matched.append(cid)
        elif cid.upper() in auth_ci:
            matched.extend(auth_ci[cid.upper()])
        elif cid.upper() in label_ci:
            matched.append(label_ci[cid.upper()])

        for lbl in matched:
            if lbl in forbidden_labels or lbl in seen:
                continue
            if by_label[lbl]["is_polypeptide"]:
                seen.add(lbl)
                kept.append(lbl)
    return kept


def resolve_complex_from_mmcif(
    parsed_cif: dict,
    entry: dict,
) -> tuple[dict | None, str | None]:
    """Extract H, optional L, and polypeptide AG chains for one SAbDab2 instance."""
    by_label = parsed_cif["chains_by_label"]
    h_lbl = _resolve_antibody_chain(
        parsed_cif,
        entry["h_chain_raw"],
        entry.get("vh_seq_meta", ""),
        entry["is_scfv"],
    )
    if h_lbl is None:
        return None, "h_chain_not_found_in_cif"

    l_lbl: str | None = None
    if entry["modality"] == "paired_hl":
        l_lbl = _resolve_antibody_chain(
            parsed_cif,
            entry["l_chain_raw"],
            entry.get("vl_seq_meta", ""),
            entry["is_scfv"],
        )
        if l_lbl is None:
            return None, "l_chain_not_found_in_cif"
        if l_lbl == h_lbl and not entry["is_scfv"]:
            return None, "h_equals_l_label_chain"

    forbidden = {h_lbl} | ({l_lbl} if l_lbl is not None else set())
    ag_lbls = _resolve_antigen_chains(parsed_cif, entry["ag_chains_raw"], forbidden)
    if not ag_lbls:
        return None, "ag_chain_not_found_in_cif"

    h_info = by_label[h_lbl]
    l_info = by_label[l_lbl] if l_lbl is not None else None
    ag_chains_res = {lbl: by_label[lbl]["residues"] for lbl in ag_lbls}

    return {
        "h_label_id": h_lbl,
        "l_label_id": l_lbl,
        "ag_label_ids": ag_lbls,
        "h_auth_id": h_info["auth_asym_id"],
        "l_auth_id": l_info["auth_asym_id"] if l_info is not None else "",
        "ag_auth_ids": [by_label[lbl]["auth_asym_id"] for lbl in ag_lbls],
        "h_residues": h_info["residues"],
        "l_residues": l_info["residues"] if l_info is not None else [],
        "ag_chains_residues": ag_chains_res,
    }, None


def extract_heavy_atoms_for_repair(
    cif_path: Path | str,
    targets: dict[str, set[int]],
) -> dict[tuple[str, int], dict[str, tuple[float, float, float]]]:
    """Read heavy atom coordinates for specific (label_asym_id, seq_id) residues."""
    text = _open_mmcif_text(cif_path)
    d = MMCIF2Dict(io.StringIO(text))

    grp_list = _as_list(d.get("_atom_site.group_PDB"))
    atom_list = _as_list(d.get("_atom_site.label_atom_id"))
    comp_list = _as_list(d.get("_atom_site.label_comp_id"))
    elem_list = _as_list(d.get("_atom_site.type_symbol")) or [""] * len(grp_list)
    lbl_asym_list = _as_list(d.get("_atom_site.label_asym_id"))
    lbl_seq_list = _as_list(d.get("_atom_site.label_seq_id"))
    alt_list = _as_list(d.get("_atom_site.label_alt_id")) or ["."] * len(grp_list)
    mdl_list = _as_list(d.get("_atom_site.pdbx_PDB_model_num")) or ["1"] * len(grp_list)
    x_list = _as_list(d.get("_atom_site.Cartn_x"))
    y_list = _as_list(d.get("_atom_site.Cartn_y"))
    z_list = _as_list(d.get("_atom_site.Cartn_z"))

    first_model = mdl_list[0] if mdl_list else "1"
    out: dict[tuple[str, int], dict[str, tuple[float, float, float]]] = defaultdict(dict)

    for grp, aname, comp, elem, lasym, lseq, alt, mdl, xs, ys, zs in zip(
        grp_list, atom_list, comp_list, elem_list, lbl_asym_list,
        lbl_seq_list, alt_list, mdl_list, x_list, y_list, z_list
    ):
        if mdl != first_model or alt not in _ALLOWED_ALTLOCS:
            continue
        if lasym not in targets:
            continue
        comp_up = comp.strip().upper()
        if grp != "ATOM" and not (grp == "HETATM" and comp_up == "MSE"):
            continue
        aname_s = aname.strip()
        if elem.strip().upper() == "H" or aname_s.startswith("H") or aname_s == "OXT":
            continue
        if comp_up == "MSE" and aname_s == "SE":
            continue
        try:
            sq = int(lseq)
            if sq not in targets[lasym]:
                continue
            xyz = (float(xs), float(ys), float(zs))
        except ValueError:
            continue

        key = (lasym, sq)
        if aname_s not in out[key]:
            out[key][aname_s] = xyz

    return dict(out)

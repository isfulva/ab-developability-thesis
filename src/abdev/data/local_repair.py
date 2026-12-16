"""Hybrid missing-residue classifier and position-restrained PDBFixer+OpenMM repair."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from abdev.data.mmcif_parser import AA_1TO3, BACKBONE_ATOMS, extract_heavy_atoms_for_repair


def _max_consecutive_false(flags: list[bool]) -> int:
    best = 0
    cur = 0
    for ok in flags:
        if not ok:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def classify_fv_gaps(
    fv_residues: list[dict],
    cdr_positions: dict[str, list[int]],
    max_cdr_consecutive_missing: int = 2,
    max_fv_missing_frac: float = 0.15,
) -> tuple[str, dict]:
    """Classify an Fv domain as intact, repairable, cdr_large_gap, excess_missing, or broken_peptide_bond."""
    n = len(fv_residues)
    valid_flags = [bool(r["valid"]) for r in fv_residues]
    valid_indices = [i for i, v in enumerate(valid_flags) if v]
    if n == 0 or not valid_indices:
        return "excess_missing", {"missing_count": n, "missing_frac": 1.0}

    first_valid, last_valid = valid_indices[0], valid_indices[-1]
    missing_count = n - len(valid_indices)
    missing_frac = missing_count / n

    max_cdr_gap = 0
    for start, end in cdr_positions.values():
        seg = valid_flags[start:end]
        if not seg or not any(seg):
            return "cdr_large_gap", {"missing_count": missing_count, "max_cdr_gap": len(seg)}
        if any((not valid_flags[i]) and (i < first_valid or i > last_valid) for i in range(start, end)):
            return "cdr_large_gap", {"missing_count": missing_count, "reason": "cdr_unanchored_terminal_gap"}
        gap = _max_consecutive_false(seg)
        if gap > max_cdr_gap:
            max_cdr_gap = gap

    if max_cdr_gap > max_cdr_consecutive_missing:
        return "cdr_large_gap", {"missing_count": missing_count, "max_cdr_gap": max_cdr_gap}

    if missing_frac > max_fv_missing_frac:
        return "excess_missing", {"missing_count": missing_count, "missing_frac": missing_frac}

    for idx in range(first_valid, last_valid):
        if valid_flags[idx] and valid_flags[idx + 1]:
            ca_dist = float(np.linalg.norm(fv_residues[idx]["coords"][1] - fv_residues[idx + 1]["coords"][1]))
            if not np.isfinite(ca_dist) or ca_dist > 4.5:
                return "broken_peptide_bond", {
                    "missing_count": missing_count,
                    "pos": idx,
                    "ca_dist": round(ca_dist, 3) if np.isfinite(ca_dist) else None,
                }

    internal_missing = sum(1 for i in range(first_valid, last_valid + 1) if not valid_flags[i])
    terminal_missing = missing_count - internal_missing
    if internal_missing == 0:
        return "intact", {
            "missing_count": missing_count,
            "terminal_missing_count": terminal_missing,
            "internal_missing_count": 0,
            "missing_frac": missing_frac,
            "max_cdr_gap": 0,
        }

    if any(r["aa"] == "X" for r in fv_residues[first_valid:last_valid + 1]):
        return "excess_missing", {"missing_count": missing_count, "reason": "noncanonical_aa"}

    return "repairable", {
        "missing_count": missing_count,
        "terminal_missing_count": terminal_missing,
        "internal_missing_count": internal_missing,
        "missing_frac": missing_frac,
        "max_cdr_gap": max_cdr_gap,
    }


def _write_seqres_and_atoms_pdb(
    pdb_path: Path,
    chain_specs: list[tuple[str, str, list[dict]]],
    heavy_atoms: dict[tuple[str, int], dict[str, tuple[float, float, float]]],
) -> set[tuple[str, int]]:
    """Write contiguous SEQRES + observed ATOM PDB lines (1-based Fv numbering)."""
    lines: list[str] = []
    observed_res: set[tuple[str, int]] = set()

    for cid, _, residues in chain_specs:
        resnames = [AA_1TO3.get(r["aa"], "ALA") for r in residues]
        seq_len = len(resnames)
        for idx in range(0, seq_len, 13):
            ser = idx // 13 + 1
            chunk = " ".join(resnames[idx:idx + 13])
            lines.append(f"SEQRES {ser:>3} {cid} {seq_len:>4}  {chunk}\n")

    serial = 1
    for cid, label_id, residues in chain_specs:
        for res_num, r in enumerate(residues, start=1):
            atoms = heavy_atoms.get((label_id, r["seq_id"]), {})
            if not atoms:
                continue
            if not all(bb in atoms for bb in BACKBONE_ATOMS):
                # Keep backbone+sidechain if N,CA,C exist; skip residue completely if C or CA missing
                if not ("N" in atoms and "CA" in atoms and "C" in atoms):
                    continue
            observed_res.add((cid, res_num))
            resname = AA_1TO3.get(r["aa"], "ALA")
            for aname, (x, y, z) in atoms.items():
                elem = aname[0] if aname else "C"
                atom_field = f" {aname:<3}" if len(aname) <= 3 else f"{aname:<4}"
                lines.append(
                    f"ATOM  {serial:>5} {atom_field} {resname:>3} {cid}{res_num:>4}    "
                    f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 20.00           {elem:>2}\n"
                )
                serial += 1
        lines.append(f"TER   {serial:>5}      {AA_1TO3.get(residues[-1]['aa'], 'ALA'):>3} {cid}{len(residues):>4}\n")
        serial += 1

    lines.append("END\n")
    pdb_path.write_text("".join(lines), encoding="utf-8")
    return observed_res


def repair_fv_with_pdbfixer_relax(
    cif_path: Path | str,
    h_label_id: str,
    h_fv_residues: list[dict],
    l_label_id: str | None = None,
    l_fv_residues: list[dict] | None = None,
    preloaded_heavy_atoms: dict[tuple[str, int], dict[str, tuple[float, float, float]]] | None = None,
    restraint_k: float = 50000.0,
    max_iterations: int = 100,
) -> tuple[list[dict] | None, list[dict] | None, str | None]:
    """Repair internal Fv gaps with PDBFixer + CPU vacuum restrained OpenMM minimization."""
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    from pdbfixer import PDBFixer

    raw_chains: list[tuple[str, str, list[dict]]] = [("H", h_label_id, h_fv_residues)]
    if l_label_id is not None and l_fv_residues:
        raw_chains.append(("L", l_label_id, l_fv_residues))

    trimmed_meta: list[tuple[str, str, list[dict], int, int, list[dict], bool]] = []
    core_specs: list[tuple[str, str, list[dict]]] = []
    targets: dict[str, set[int]] = {}

    for cid, label_id, orig_res in raw_chains:
        valid_idx = [i for i, r in enumerate(orig_res) if r["valid"]]
        if len(valid_idx) < 2:
            return None, None, "insufficient_valid_residues"
        first_v, last_v = valid_idx[0], valid_idx[-1]
        core_res = orig_res[first_v:last_v + 1]
        needs_repair = any(not r["valid"] for r in core_res)
        trimmed_meta.append((cid, label_id, orig_res, first_v, last_v, core_res, needs_repair))
        core_specs.append((cid, label_id, core_res))
        targets.setdefault(label_id, set()).update(r["seq_id"] for r in core_res)

    if preloaded_heavy_atoms is not None:
        heavy_atoms = preloaded_heavy_atoms
    else:
        heavy_atoms = extract_heavy_atoms_for_repair(cif_path, targets)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pdb = Path(tmpdir) / "fv_input.pdb"
        observed_res = _write_seqres_and_atoms_pdb(tmp_pdb, core_specs, heavy_atoms)

        fixer = PDBFixer(filename=str(tmp_pdb))
        fixer.findMissingResidues()
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)

        # CPU vacuum ff14SB + harmonic restraints is ~58x faster than CPU gbn2 and avoids OpenMM CUDA PTX errors
        forcefield = app.ForceField("amber14/protein.ff14SB.xml")
        system = forcefield.createSystem(
            fixer.topology,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=None,
        )

        restraint = openmm.CustomExternalForce(
            "0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)"
        )
        restraint.addGlobalParameter("k", restraint_k)
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")

        pos_nm = fixer.positions.value_in_unit(unit.nanometer)
        for chain in fixer.topology.chains():
            cid = chain.id
            for res in chain.residues():
                try:
                    rnum = int(res.id)
                except ValueError:
                    continue
                if (cid, rnum) not in observed_res:
                    continue
                for atom in res.atoms():
                    if atom.element is not None and atom.element.symbol == "H":
                        continue
                    xyz = pos_nm[atom.index]
                    restraint.addParticle(atom.index, [xyz[0], xyz[1], xyz[2]])

        system.addForce(restraint)
        integrator = openmm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
        )
        platform = openmm.Platform.getPlatformByName("CPU")
        simulation = app.Simulation(fixer.topology, system, integrator, platform, {"Threads": "1"})
        simulation.context.setPositions(fixer.positions)
        simulation.minimizeEnergy(maxIterations=max_iterations)

        state = simulation.context.getState(getPositions=True)
        final_ang = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)

        chains_out = list(fixer.topology.chains())
        if len(chains_out) != len(trimmed_meta):
            return None, None, f"chain_count_mismatch:{len(chains_out)}!={len(trimmed_meta)}"

        repaired_lists: list[list[dict]] = []
        for chain_obj, (_, _, orig_res, first_v, last_v, core_res, needs_repair) in zip(chains_out, trimmed_meta):
            if not needs_repair:
                for i in range(len(core_res) - 1):
                    if core_res[i]["valid"] and core_res[i + 1]["valid"]:
                        ca_dist = float(
                            np.linalg.norm(core_res[i]["coords"][1] - core_res[i + 1]["coords"][1])
                        )
                        if not np.isfinite(ca_dist) or ca_dist > 4.5:
                            return None, None, f"broken_peptide_bond_ca:{ca_dist:.2f}"
                repaired_lists.append([dict(r) for r in orig_res])
                continue

            res_list = list(chain_obj.residues())
            if len(res_list) != len(core_res):
                return None, None, f"res_len_mismatch:{len(res_list)}!={len(core_res)}"

            repaired_core: list[dict] = []
            for res_obj, orig in zip(res_list, core_res):
                bb_coords = np.full((4, 3), np.nan, dtype=np.float32)
                for atom in res_obj.atoms():
                    if atom.name in BACKBONE_ATOMS:
                        idx = BACKBONE_ATOMS.index(atom.name)
                        bb_coords[idx] = final_ang[atom.index]

                if not np.isfinite(bb_coords).all():
                    return None, None, "non_finite_repaired_backbone"

                if orig["valid"]:
                    ca_drift = float(np.linalg.norm(bb_coords[1] - orig["coords"][1]))
                    if ca_drift > 0.5:
                        return None, None, f"excessive_ca_drift:{ca_drift:.3f}"

                repaired_core.append({
                    "seq_id": orig["seq_id"],
                    "mon_id": orig["mon_id"],
                    "aa": orig["aa"],
                    "coords": bb_coords,
                    "valid": True,
                })

            for i in range(len(repaired_core) - 1):
                ca_dist = float(
                    np.linalg.norm(repaired_core[i]["coords"][1] - repaired_core[i + 1]["coords"][1])
                )
                if ca_dist > 4.5:
                    return None, None, f"broken_peptide_bond_ca:{ca_dist:.2f}"

            full_out = (
                [dict(r) for r in orig_res[:first_v]]
                + repaired_core
                + [dict(r) for r in orig_res[last_v + 1:]]
            )
            repaired_lists.append(full_out)

        h_out = repaired_lists[0]
        l_out = repaired_lists[1] if len(repaired_lists) > 1 else None
        return h_out, l_out, None


def _worker_repair_task(args: tuple) -> tuple[str, list[dict] | None, list[dict] | None, str | None]:
    """Process-pool entrypoint with single-thread OpenMM CPU guard."""
    os.environ.setdefault("OPENMM_CPU_THREADS", "1")
    sample_id, cif_path, h_lbl, h_fv, l_lbl, l_fv = args
    try:
        h_out, l_out, err = repair_fv_with_pdbfixer_relax(
            cif_path=cif_path,
            h_label_id=h_lbl,
            h_fv_residues=h_fv,
            l_label_id=l_lbl,
            l_fv_residues=l_fv,
        )
        return sample_id, h_out, l_out, err
    except Exception as exc:
        return sample_id, None, None, f"{type(exc).__name__}:{exc}"

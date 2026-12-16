"""Unit tests for the SAbDab2 mmCIF dual-dataset build pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizer

from abdev.data.build_sabdab2_dataset import assemble_pt_sample, space_sequence
from abdev.data.cluster_split import (
    _validate_splits,
    assign_post2024_cluster_splits,
    deduplicate_exact,
)
from abdev.data.local_repair import classify_fv_gaps, repair_fv_with_pdbfixer_relax
from abdev.data.mmcif_parser import parse_mmcif_chains, resolve_complex_from_mmcif
from abdev.data.sabdab_downloader import filter_sabdab2_rows

VOCAB_FILE = "/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/vocab.txt"


def _make_extended_backbone(i: int) -> dict[str, np.ndarray]:
    """Generate realistic trans-peptide N/CA/C/O geometry (~3.6 A CA-CA, 1.34 A C-N)."""
    x0 = i * 3.6
    sign = 1.0 if i % 2 == 0 else -1.0
    return {
        "N": np.array([x0 - 1.20, -0.50 * sign, 0.30 * sign], dtype=np.float32),
        "CA": np.array([x0, 0.0, 0.0], dtype=np.float32),
        "C": np.array([x0 + 1.20, 0.50 * sign, 0.30 * sign], dtype=np.float32),
        "O": np.array([x0 + 1.30, 1.72 * sign, 0.35 * sign], dtype=np.float32),
    }


class TestSAbDab2Pipeline(unittest.TestCase):
    def test_filter_sabdab2_rows(self) -> None:
        all_rows = [
            {
                "INSTANCE": "pdb_000010bh-H-L",
                "PDB": "pdb_000010bh",
                "type": "FV",
                "Hchain": "H",
                "Lchain": "L",
                "antigen_chain": "A|B",
                "antigen_type": "PROTEIN|SUGAR",
                "resolution": "3.28",
                "date": "2026/01/09",
                "method": "ELECTRON_MICROSCOPY",
                "chainsharing_construct": "",
                "VH": "EVQL",
                "VL": "DIQM",
            },
            {
                "INSTANCE": "pdb_00001dzb-A1-A2",
                "PDB": "pdb_00001dzb",
                "type": "FV",
                "Hchain": "A1",
                "Lchain": "A2",
                "antigen_chain": "X",
                "antigen_type": "PROTEIN",
                "resolution": "2.0",
                "date": "2000/02/23",
                "method": "X-RAY_DIFFRACTION",
                "chainsharing_construct": "SCFV",
                "VH": "EVQL",
                "VL": "DIQM",
            },
            {
                "INSTANCE": "pdb_00007lu9-h-g",
                "PDB": "pdb_00007lu9",
                "type": "FAB",
                "Hchain": "h",
                "Lchain": "g",
                "antigen_chain": "e",
                "antigen_type": "PROTEIN",
                "resolution": "5.6",
                "date": "2022/01/01",
                "method": "ELECTRON_MICROSCOPY",
                "chainsharing_construct": "",
                "VH": "EVQL",
                "VL": "DIQM",
            },
            {
                "INSTANCE": "pdb_00009cb5-D-H",
                "PDB": "pdb_00009cb5",
                "type": "FAB",
                "Hchain": "D",
                "Lchain": "H",
                "antigen_chain": "B|C",
                "antigen_type": "PROTEIN|NUCLEIC-ACID",
                "resolution": "2.5",
                "date": "2024/05/01",
                "method": "X-RAY_DIFFRACTION",
                "chainsharing_construct": "",
                "VH": "EVQL",
                "VL": "DIQM",
            },
            {
                "INSTANCE": "pdb_00001oar-H-L",
                "PDB": "pdb_00001oar",
                "type": "FAB",
                "Hchain": "H",
                "Lchain": "L",
                "antigen_chain": "H",
                "antigen_type": "HAPTEN",
                "resolution": "2.1",
                "date": "2003/01/01",
                "method": "X-RAY_DIFFRACTION",
                "chainsharing_construct": "",
                "VH": "EVQL",
                "VL": "DIQM",
            },
        ]
        sdh_rows = [
            {
                "INSTANCE": "pdb_00008vhh-B",
                "PDB": "pdb_00008vhh",
                "type": "SD-H",
                "Hchain": "B",
                "Lchain": "",
                "antigen_chain": "A|S",
                "antigen_type": "PROTEIN|SUGAR",
                "resolution": "2.4",
                "date": "2025/03/15",
                "method": "X-RAY_DIFFRACTION",
                "chainsharing_construct": "",
                "VH": "QVQL",
                "VL": "",
            },
        ]

        filtered, dropped = filter_sabdab2_rows(all_rows, sdh_rows, max_resolution=5.0)
        self.assertEqual([r["sample_id"] for r in filtered["paired_hl"]], ["10bh-H-L", "1dzb-A1-A2"])
        self.assertTrue(filtered["paired_hl"][1]["is_scfv"])
        self.assertEqual([r["sample_id"] for r in filtered["vhh"]], ["8vhh-B"])
        self.assertEqual(len(dropped), 3)

    def test_mmcif_parser_mse_nag_and_scfv(self) -> None:
        cif_text = """data_test
loop_
_pdbx_poly_seq_scheme.asym_id
_pdbx_poly_seq_scheme.seq_id
_pdbx_poly_seq_scheme.mon_id
_pdbx_poly_seq_scheme.pdb_strand_id
A 1 GLU A
A 2 VAL A
A 3 GLN A
A 4 MSE A
A 5 SER A
A 6 GLY A
A 7 ASP A
A 8 ILE A
A 9 GLN A
A 10 MET A
B 1 ALA C
B 2 GLY C
B 3 SER C
B 4 VAL C
B 5 THR C
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
"""
        atom_rows = []
        aas_a = ["GLU", "VAL", "GLN", "MSE", "SER", "GLY", "ASP", "ILE", "GLN", "MET"]
        for sq, mon in enumerate(aas_a, start=1):
            grp = "HETATM" if mon == "MSE" else "ATOM"
            bb = _make_extended_backbone(sq - 1)
            for aname, xyz in bb.items():
                atom_rows.append(
                    f"{grp} {aname} {mon} A {sq} A . 1 {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f}"
                )
        aas_b = ["ALA", "GLY", "SER", "VAL", "THR"]
        for sq, mon in enumerate(aas_b, start=1):
            bb = _make_extended_backbone(sq - 1)
            for aname, xyz in bb.items():
                atom_rows.append(
                    f"ATOM {aname} {mon} B {sq} C . 1 {xyz[0]:.3f} {xyz[1] + 8.0:.3f} {xyz[2]:.3f}"
                )
        # Non-polymer sugar chain S should be ignored
        atom_rows.append("HETATM C1 NAG S . S . 1 0.000 0.000 0.000")

        with tempfile.TemporaryDirectory() as tmp:
            cif_path = Path(tmp) / "test.cif"
            cif_path.write_text(cif_text + "\n".join(atom_rows) + "\n", encoding="utf-8")
            parsed = parse_mmcif_chains(cif_path)
            self.assertEqual(parsed["chains_by_label"]["A"]["seq"], "EVQMSGD" + "IQM")
            self.assertEqual(parsed["chains_by_label"]["B"]["seq"], "AGSVT")
            self.assertNotIn("S", parsed["chains_by_label"])

            entry = {
                "sample_id": "1tst-A1-A2",
                "pdb_id": "1tst",
                "modality": "paired_hl",
                "is_scfv": True,
                "h_chain_raw": "A1",
                "l_chain_raw": "A2",
                "ag_chains_raw": ["C", "S"],
                "vh_seq_meta": "EVQMS",
                "vl_seq_meta": "DIQM",
            }
            resolved, err = resolve_complex_from_mmcif(parsed, entry)
            self.assertIsNone(err)
            self.assertEqual(resolved["h_label_id"], "A")
            self.assertEqual(resolved["l_label_id"], "A")
            self.assertEqual(resolved["ag_label_ids"], ["B"])

    def test_gap_classifier_and_real_pdbfixer_relax(self) -> None:
        # 1. Verify >= 3 consecutive missing in CDR -> cdr_large_gap
        bad_res = [{"seq_id": i + 1, "mon_id": "ALA", "aa": "A", "coords": np.zeros((4, 3), np.float32), "valid": True} for i in range(12)]
        for i in (3, 4, 5):
            bad_res[i]["valid"] = False
            bad_res[i]["coords"] = np.full((4, 3), np.nan, np.float32)
        status, _ = classify_fv_gaps(bad_res, {"H1": [2, 7], "H2": [8, 9], "H3": [10, 11]})
        self.assertEqual(status, "cdr_large_gap")

        # 1b. Verify intact-valid chain with CA-CA > 4.5 A jump -> broken_peptide_bond
        broken_res = [{"seq_id": i + 1, "mon_id": "ALA", "aa": "A", "coords": np.zeros((4, 3), np.float32), "valid": True} for i in range(12)]
        for i in range(6, 12):
            broken_res[i]["coords"] = np.full((4, 3), 10.0, np.float32)
        broken_status, broken_info = classify_fv_gaps(broken_res, {"H1": [2, 5], "H2": [7, 9], "H3": [10, 11]})
        self.assertEqual(broken_status, "broken_peptide_bond")
        self.assertEqual(broken_info["pos"], 5)

        # 2. Verify extreme N/C FR1/FR4 missing overhang (outside CDRs) -> intact (no PDBFixer)
        term_res = [{"seq_id": i + 1, "mon_id": "ALA", "aa": "A", "coords": np.zeros((4, 3), np.float32), "valid": True} for i in range(14)]
        for i in (0, 13):
            term_res[i]["valid"] = False
            term_res[i]["coords"] = np.full((4, 3), np.nan, np.float32)
        term_status, term_info = classify_fv_gaps(term_res, {"H1": [2, 5], "H2": [6, 9], "H3": [10, 12]})
        self.assertEqual(term_status, "intact")
        self.assertEqual(term_info["internal_missing_count"], 0)
        self.assertEqual(term_info["terminal_missing_count"], 2)

        # 3. Verify missing terminal residue overlapping a CDR -> cdr_large_gap
        cdr_term_status, _ = classify_fv_gaps(term_res, {"H1": [0, 4], "H2": [6, 9], "H3": [10, 12]})
        self.assertEqual(cdr_term_status, "cdr_large_gap")

        # 4. Verify N-terminal missing FR1 + internal 1-aa CDR gap -> repairable & CPU vacuum relax preserves terminal mask
        seq = "EVQLVESGGGLVQ"
        aa1_3 = {"E": "GLU", "V": "VAL", "Q": "GLN", "L": "LEU", "S": "SER", "G": "GLY"}
        fv_res = []
        heavy_atoms = {}
        for idx, aa in enumerate(seq):
            sq = idx + 1
            bb = _make_extended_backbone(idx)
            if idx in (0, 5):
                fv_res.append({
                    "seq_id": sq, "mon_id": aa1_3[aa], "aa": aa,
                    "coords": np.full((4, 3), np.nan, np.float32), "valid": False,
                })
            else:
                coords = np.stack([bb["N"], bb["CA"], bb["C"], bb["O"]], axis=0)
                fv_res.append({
                    "seq_id": sq, "mon_id": aa1_3[aa], "aa": aa,
                    "coords": coords, "valid": True,
                })
                heavy_atoms[("A", sq)] = {k: tuple(float(v) for v in bb[k]) for k in ("N", "CA", "C", "O")}

        status2, info2 = classify_fv_gaps(
            fv_res,
            {"H1": [4, 7], "H2": [8, 10], "H3": [11, 12]},
            max_fv_missing_frac=0.20,
        )
        self.assertEqual(status2, "repairable")
        self.assertEqual(info2["terminal_missing_count"], 1)
        self.assertEqual(info2["internal_missing_count"], 1)

        h_out, l_out, err = repair_fv_with_pdbfixer_relax(
            cif_path="",
            h_label_id="A",
            h_fv_residues=fv_res,
            preloaded_heavy_atoms=heavy_atoms,
            restraint_k=50000.0,
            max_iterations=100,
        )
        self.assertIsNone(err)
        self.assertIsNone(l_out)
        self.assertEqual(len(h_out), len(seq))
        self.assertFalse(h_out[0]["valid"])
        self.assertTrue(np.isnan(h_out[0]["coords"]).all())
        self.assertTrue(all(r["valid"] and np.isfinite(r["coords"]).all() for r in h_out[1:]))
        for i in range(1, len(h_out) - 1):
            ca_dist = float(np.linalg.norm(h_out[i]["coords"][1] - h_out[i + 1]["coords"][1]))
            self.assertLess(ca_dist, 4.5)

    def test_unified_pt_assembly_for_paired_and_vhh(self) -> None:
        tokenizer = BertTokenizer(vocab_file=VOCAB_FILE, do_lower_case=False)

        def _make_chain(seq: str) -> list[dict]:
            return [
                {"seq_id": i + 1, "mon_id": "ALA", "aa": aa, "coords": np.ones((4, 3), np.float32) * i, "valid": True}
                for i, aa in enumerate(seq)
            ]

        vhh_rec = {
            "sample_id": "8vhh-B",
            "pdb_id": "8vhh",
            "modality": "vhh",
            "has_light_chain": False,
            "is_scfv": False,
            "is_locally_repaired": False,
            "pdb_date": "2025/03/15",
            "resolution": 2.4,
            "h_auth_id": "B",
            "l_auth_id": "",
            "ag_auth_ids": ["A"],
            "ag_label_ids": ["A"],
            "h_seq": "EVQLVESG",
            "l_seq": "",
            "ag_seqs": ["GGAAA"],
            "h_fv_residues": _make_chain("EVQLVESG"),
            "l_fv_residues": [],
            "ag_chains_residues": {"A": _make_chain("GGAAA")},
            "h_cdr_positions": {"H1": [1, 3], "H2": [4, 5], "H3": [6, 7]},
            "l_cdr_positions": {},
            "v_gene_h": "IGHV3",
            "j_gene_h": "IGHJ4",
            "species_h": "VICUGNA_PACOS",
            "split": "test",
            "ab_cluster_id": 0,
            "ag_cluster_ids": [0],
            "is_unseen_antigen": True,
            "is_post2024_strict": True,
            "min_ab_ag_ca_dist": 5.0,
        }
        pt_vhh = assemble_pt_sample(vhh_rec, tokenizer)
        self.assertFalse(pt_vhh["has_light_chain"])
        self.assertEqual(pt_vhh["chain_labels"].tolist(), [0] * 8 + [2] * 5)
        self.assertEqual(pt_vhh["chain_encoding"].tolist(), [1] * 8 + [2] * 5)
        self.assertEqual(pt_vhh["residue_idx"][7].item(), 7)
        self.assertEqual(pt_vhh["residue_idx"][8].item(), 108)
        self.assertEqual(pt_vhh["l_masked_seq"], "")
        h_toks = tokenizer.encode(space_sequence(pt_vhh["h_masked_seq"]), add_special_tokens=False)
        self.assertEqual(len(h_toks), 8)

        # Terminal missing FR residue gets mask=0.0 cleanly; CDR missing residue raises ValueError
        term_vhh = dict(vhh_rec)
        term_vhh["h_fv_residues"] = _make_chain("EVQLVESG")
        term_vhh["h_fv_residues"][0]["valid"] = False
        term_vhh["h_fv_residues"][0]["coords"] = np.full((4, 3), np.nan, np.float32)
        pt_term = assemble_pt_sample(term_vhh, tokenizer)
        self.assertEqual(pt_term["mask"][0].item(), 0.0)
        self.assertTrue(torch.isfinite(pt_term["coords"]).all())

        bad_cdr_vhh = dict(vhh_rec)
        bad_cdr_vhh["h_fv_residues"] = _make_chain("EVQLVESG")
        bad_cdr_vhh["h_fv_residues"][1]["valid"] = False
        bad_cdr_vhh["h_fv_residues"][1]["coords"] = np.full((4, 3), np.nan, np.float32)
        with self.assertRaises(ValueError):
            assemble_pt_sample(bad_cdr_vhh, tokenizer)

    def test_dedup_and_post2024_split(self) -> None:
        abmpnn_pdbids = {"1old"}
        records = [
            {"sample_id": "1dup-H-L", "pdb_id": "1dup", "h_seq": "AAA", "l_seq": "BBB", "ag_seqs": ["CCC"], "ag_cluster_ids": [0], "resolution": 3.2, "is_locally_repaired": False, "valid_bb_frac": 1.0, "pdb_date": "2020/01/01"},
            {"sample_id": "1bst-H-L", "pdb_id": "1bst", "h_seq": "AAA", "l_seq": "BBB", "ag_seqs": ["CCC"], "ag_cluster_ids": [0], "resolution": 1.8, "is_locally_repaired": False, "valid_bb_frac": 1.0, "pdb_date": "2020/01/01"},
            {"sample_id": "1old-H-L", "pdb_id": "1old", "h_seq": "DDD", "l_seq": "EEE", "ag_seqs": ["FFF"], "ag_cluster_ids": [1], "resolution": 2.0, "is_locally_repaired": False, "valid_bb_frac": 1.0, "pdb_date": "2021/01/01"},
            {"sample_id": "9new-H-L", "pdb_id": "9new", "h_seq": "GGG", "l_seq": "HHH", "ag_seqs": ["III"], "ag_cluster_ids": [2], "resolution": 2.2, "is_locally_repaired": False, "valid_bb_frac": 1.0, "pdb_date": "2025/05/01"},
            {"sample_id": "2pre-H-L", "pdb_id": "2pre", "h_seq": "JJJ", "l_seq": "KKK", "ag_seqs": ["LLL"], "ag_cluster_ids": [3], "resolution": 2.5, "is_locally_repaired": False, "valid_bb_frac": 1.0, "pdb_date": "2022/06/01"},
        ]
        kept, removed = deduplicate_exact(records)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["sample_id"], "1dup-H-L")

        ab_clusters = {"1bst-H-L": 0, "1old-H-L": 1, "9new-H-L": 2, "2pre-H-L": 3}
        split_map, report = assign_post2024_cluster_splits(
            kept, ab_clusters, abmpnn_pdbids, post2024_cutoff="2024/01/01", target_ratios=(0.50, 0.25, 0.25), seed=42
        )
        self.assertEqual(split_map["9new-H-L"], "test")
        self.assertEqual(report["post2024_strict_test_count"], 1)

        with self.assertRaises(AssertionError):
            _validate_splits(kept, {"1bst-H-L": "test", "1old-H-L": "train", "9new-H-L": "val", "2pre-H-L": "train"}, ab_clusters, abmpnn_pdbids, "2024/01/01")
        with self.assertRaises(AssertionError):
            _validate_splits(kept, {"1bst-H-L": "train", "1old-H-L": "train", "9new-H-L": "test", "2pre-H-L": "val"}, {"1bst-H-L": 0, "1old-H-L": 0, "9new-H-L": 2, "2pre-H-L": 0}, abmpnn_pdbids, "2024/01/01")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the Abalign 6-CDR dataset construction pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertTokenizer

from abdev.data.abalign_runner import align_fv_to_pdb_chain, parse_abalign_temp
from abdev.data.build_dataset import assemble_pt_sample, space_sequence
from abdev.data.cluster_split import (
    _validate_splits,
    assign_benchmark_aligned_splits,
    deduplicate_exact,
)
from abdev.data.pdb_parser import parse_paired_hl_header, read_pdb_chains

VOCAB_FILE = "/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/vocab.txt"


def _make_atom_line(
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    x: float,
    y: float,
    z: float,
    altloc: str = " ",
    record: str = "ATOM",
) -> str:
    return (
        f"{record:<6}{serial:>5} {atom_name:^4}{altloc}{res_name:>3} {chain_id}"
        f"{res_seq:>4}    {x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 20.00           {atom_name[0]:>2}\n"
    )


class TestDataPipeline(unittest.TestCase):
    def test_header_parsing_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _write_hdr(name: str, remark: str) -> Path:
                p = root / name
                p.write_text(f"{remark}\nATOM      1  CA  ALA A   1       0.0   0.0   0.0\n", encoding="utf-8")
                return p

            p_missing_l = _write_hdr("a.pdb", "REMARK   5 PAIRED_HL HCHAIN=A LCHAIN= AGCHAIN=B AGTYPE=PROTEIN")
            self.assertEqual(parse_paired_hl_header(p_missing_l), (None, "missing_h_or_l_chain"))

            p_hl_eq = _write_hdr("b.pdb", "REMARK   5 PAIRED_HL HCHAIN=A LCHAIN=A AGCHAIN=B AGTYPE=PROTEIN")
            self.assertEqual(parse_paired_hl_header(p_hl_eq), (None, "h_equals_l_chain"))

            p_hapten = _write_hdr("c.pdb", "REMARK   5 PAIRED_HL HCHAIN=H LCHAIN=L AGCHAIN=H AGTYPE=HAPTEN")
            self.assertEqual(parse_paired_hl_header(p_hapten), (None, "non_protein_antigen"))

            p_mixed_na = _write_hdr("d.pdb", "REMARK   5 PAIRED_HL HCHAIN=A LCHAIN=B AGCHAIN=F;G AGTYPE=PROTEIN;NUCLEIC")
            self.assertEqual(parse_paired_hl_header(p_mixed_na), (None, "non_protein_antigen"))

            p_overlap_ag = _write_hdr("e.pdb", "REMARK   5 PAIRED_HL HCHAIN=A LCHAIN=B AGCHAIN=A AGTYPE=PROTEIN")
            self.assertEqual(parse_paired_hl_header(p_overlap_ag), (None, "no_valid_ag_chain"))

            p_valid = _write_hdr("f.pdb", "REMARK   5 PAIRED_HL HCHAIN=F LCHAIN=E AGCHAIN=C;D AGTYPE=PROTEIN;PEPTIDE")
            hdr, err = parse_paired_hl_header(p_valid)
            self.assertIsNone(err)
            self.assertEqual(hdr["h_chain"], "F")
            self.assertEqual(hdr["l_chain"], "E")
            self.assertEqual(hdr["ag_chains"], ["C", "D"])

    def test_read_pdb_chains_and_sample_assembly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdb_path = Path(tmp) / "1tst_HH.pdb"
            lines = ["MODEL        1\n"]
            serial = 1
            h_seq = "EVQLQQSG"
            aa1_to_3 = {
                "E": "GLU", "V": "VAL", "Q": "GLN", "L": "LEU", "S": "SER",
                "G": "GLY", "D": "ASP", "I": "ILE", "M": "MET", "T": "THR", "A": "ALA",
            }
            for i, aa in enumerate(h_seq, start=1):
                r3 = aa1_to_3[aa]
                for aname, dx in (("N", 0.0), ("CA", 1.0), ("C", 2.0), ("O", 3.0)):
                    if i == 8 and aname == "O":
                        continue
                    lines.append(_make_atom_line(serial, aname, r3, "H", i, float(i), dx, 0.0))
                    serial += 1
                lines.append(_make_atom_line(serial, "CA", r3, "H", i, 999.0, 999.0, 999.0, altloc="B"))
                serial += 1

            lines.append(_make_atom_line(serial, "CA", "ALA", "H", 99, 50.0, 50.0, 50.0, record="HETATM"))
            serial += 1

            l_seq = "DIQMTQ"
            for i, aa in enumerate(l_seq, start=1):
                r3 = aa1_to_3[aa]
                for aname, dx in (("N", 0.0), ("CA", 1.0), ("C", 2.0), ("O", 3.0)):
                    lines.append(_make_atom_line(serial, aname, r3, "L", i, 10.0 + i, dx, 0.0))
                    serial += 1

            for cid, seq, base_y in (("C", "AAA", 20.0), ("D", "GG", 30.0)):
                for i, aa in enumerate(seq, start=1):
                    r3 = aa1_to_3[aa]
                    for aname, dx in (("N", 0.0), ("CA", 1.0), ("C", 2.0), ("O", 3.0)):
                        lines.append(_make_atom_line(serial, aname, r3, cid, i, float(i), base_y + dx, 0.0))
                        serial += 1

            lines.append("ENDMDL\nMODEL        2\n")
            lines.append(_make_atom_line(serial, "CA", "ALA", "H", 200, 1.0, 1.0, 1.0))
            lines.append("ENDMDL\n")
            pdb_path.write_text("".join(lines), encoding="utf-8")

            chains = read_pdb_chains(pdb_path, ["H", "L", "C", "D"])
            self.assertEqual("".join(r["aa"] for r in chains["H"]), h_seq)
            self.assertTrue(chains["H"][0]["valid"])
            self.assertAlmostEqual(float(chains["H"][0]["coords"][1, 0]), 1.0, places=3)
            self.assertFalse(chains["H"][7]["valid"])

            tokenizer = BertTokenizer(vocab_file=VOCAB_FILE, do_lower_case=False)
            rec = {
                "sample_id": "1tst_HH",
                "pdb_id": "1tst",
                "h_chain_id": "H",
                "l_chain_id": "L",
                "ag_chain_ids": ["C", "D"],
                "fab_id": "HL",
                "h_seq": h_seq,
                "l_seq": l_seq,
                "ag_seqs": ["AAA", "GG"],
                "h_fv_residues": chains["H"],
                "l_fv_residues": chains["L"],
                "ag_chains_residues": {"C": chains["C"], "D": chains["D"]},
                "h_cdr_positions": {"H1": [1, 3], "H2": [4, 5], "H3": [6, 7]},
                "l_cdr_positions": {"L1": [1, 2], "L2": [3, 4], "L3": [4, 5]},
                "v_gene_h": "IGHV1",
                "j_gene_h": "IGHJ1",
                "species_h": "HOMO_SAPIENS",
                "v_gene_l": "IGKV1",
                "j_gene_l": "IGKJ1",
                "species_l": "HOMO_SAPIENS",
                "split": "train",
                "ab_cluster_id": 0,
                "ag_cluster_ids": [0, 1],
                "abmpnn_split": "train",
                "is_unseen_antigen": False,
                "is_abmpnn_official_test": False,
                "is_abmpnn_clean_test": False,
                "min_ab_ag_ca_dist": 12.0,
            }
            sample = assemble_pt_sample(rec, tokenizer)
            self.assertTrue(torch.isfinite(sample["coords"]).all())
            self.assertEqual(float(sample["mask"][7]), 0.0)
            self.assertEqual(float(sample["coords"][7].abs().sum()), 0.0)
            self.assertEqual(sample["chain_labels"].tolist(), [0] * 8 + [1] * 6 + [2] * 5)
            self.assertEqual(sample["chain_encoding"].tolist(), [1] * 8 + [2] * 6 + [3] * 3 + [4] * 2)
            ridx = sample["residue_idx"].tolist()
            self.assertEqual(ridx[7], 7)
            self.assertEqual(ridx[8], 108)
            self.assertEqual(ridx[13], 113)
            self.assertEqual(ridx[14], 214)
            self.assertEqual(ridx[16], 216)
            self.assertEqual(ridx[17], 317)
            h_ids = tokenizer.encode(space_sequence(sample["h_masked_seq"]), add_special_tokens=False)
            l_ids = tokenizer.encode(space_sequence(sample["l_masked_seq"]), add_special_tokens=False)
            self.assertEqual(len(h_ids), 8)
            self.assertEqual(len(l_ids), 6)
            self.assertEqual(sample["cdr_positions"]["L1"], [9, 10])

    def test_abalign_parser_and_exact_fv_slice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            temp_file = Path(tmp) / "heavy.temp.txt"
            content = (
                ">10en_HF|VGENE=IGHV1-14*01|MUS_MUSCULUS|JGENE=IGHJ4*01|MUS MUSCULUS\r\n"
                "EVQ--*GYT--*MHW*INP--*NYN*ARLTV*WGQ-\r\n"
                ">bad_entry|VGENE=IGHV1|MUS\r\n"
                "EVQ*GYT*MHW\r\n"
            )
            temp_file.write_bytes(content.encode("utf-8"))
            parsed, rejected = parse_abalign_temp(temp_file)
            self.assertIn("10en_HF", parsed)
            self.assertEqual(len(rejected), 1)
            entry = parsed["10en_HF"]
            self.assertEqual(entry["fv_seq"], "EVQGYTMHWINPNYNARLTVWGQ")
            self.assertEqual(entry["cdr_positions"], {"CDR1": [3, 6], "CDR2": [9, 12], "CDR3": [15, 20]})
            self.assertEqual(entry["v_gene"], "IGHV1-14*01")
            self.assertEqual(entry["j_gene"], "IGHJ4*01")

            pdb_res = [{"aa": aa} for aa in ("XX" + entry["fv_seq"] + "ASTKGPSVF")]
            span, err = align_fv_to_pdb_chain(entry["fv_seq"], pdb_res)
            self.assertIsNone(err)
            self.assertEqual(span, (2, 2 + len(entry["fv_seq"])))

    def test_dedup_and_zero_leakage_split(self) -> None:
        abmpnn_map = {
            ("1abc", "HL"): "test",
            ("2def", "AB"): "train",
            ("3ghi", "CD"): "valid",
        }
        records = [
            {
                "sample_id": "9dup_HL", "pdb_id": "9dup", "fab_id": "HL",
                "h_seq": "AAA", "l_seq": "BBB", "ag_seqs": ["CCC"],
                "ag_cluster_ids": [0], "valid_bb_frac": 1.0,
            },
            {
                "sample_id": "1abc_HH", "pdb_id": "1abc", "fab_id": "HL",
                "h_seq": "AAA", "l_seq": "BBB", "ag_seqs": ["CCC"],
                "ag_cluster_ids": [0], "valid_bb_frac": 0.96,
            },
            {
                "sample_id": "2def_HA", "pdb_id": "2def", "fab_id": "AB",
                "h_seq": "DDD", "l_seq": "EEE", "ag_seqs": ["FFF"],
                "ag_cluster_ids": [1], "valid_bb_frac": 1.0,
            },
            {
                "sample_id": "3ghi_HC", "pdb_id": "3ghi", "fab_id": "CD",
                "h_seq": "GGG", "l_seq": "HHH", "ag_seqs": ["III"],
                "ag_cluster_ids": [2], "valid_bb_frac": 1.0,
            },
            {
                "sample_id": "4jkl_HE", "pdb_id": "4jkl", "fab_id": "EF",
                "h_seq": "JJJ", "l_seq": "KKK", "ag_seqs": ["LLL"],
                "ag_cluster_ids": [3], "valid_bb_frac": 1.0,
            },
        ]
        kept, removed = deduplicate_exact(records, abmpnn_map)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["sample_id"], "9dup_HL")
        kept_ids = [r["sample_id"] for r in kept]
        self.assertIn("1abc_HH", kept_ids)

        ab_cluster_map = {"1abc_HH": 0, "2def_HA": 1, "3ghi_HC": 2, "4jkl_HE": 0}
        split_map, report = assign_benchmark_aligned_splits(kept, ab_cluster_map, abmpnn_map, seed=42)
        self.assertEqual(split_map["1abc_HH"], "test")
        self.assertEqual(split_map["4jkl_HE"], "test")
        self.assertEqual(split_map["2def_HA"], "train")
        self.assertEqual(split_map["3ghi_HC"], "val")
        self.assertEqual(report["abmpnn_official_test_count"], 1)
        self.assertEqual(report["abmpnn_clean_test_count"], 2)

        with self.assertRaises(AssertionError):
            _validate_splits(kept, {"1abc_HH": "test", "4jkl_HE": "train", "2def_HA": "train", "3ghi_HC": "val"}, ab_cluster_map)
        with self.assertRaises(AssertionError):
            _validate_splits(kept, {"1abc_HH": "train", "4jkl_HE": "train", "2def_HA": "train", "3ghi_HC": "val"}, {"1abc_HH": 1, "2def_HA": 1, "3ghi_HC": 2, "4jkl_HE": 0})


if __name__ == "__main__":
    unittest.main()

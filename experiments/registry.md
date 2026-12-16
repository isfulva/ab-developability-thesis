# Experiment Registry

Authoritative provenance ledger. Every run informing figures, tables, or decisions must record:
`Code Commit/Dirty` | `Config` | `Input Data Ref` | `Run Command` | `Execution Location`.

| Exp ID | Phase | Date | Code Commit / Dirty | Config | Input Data Ref | Run Command | Execution Location | Key Metrics | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `D1.2_paired_hl_6cdr` | Step 1.2 (Superseded) | 2026-12-16 | `07ff717` (clean) | `configs/data_6cdr.yaml` (`6-CDR@0.90, c=0.80`; `Ag@0.40, c=0.80`) | `imgt_filtered_fixed_split` (15,431 PDBs) + `AbMPNN/sabdab_splits.csv` | `python scripts/prepare_6cdr_dataset.py --config configs/data_6cdr.yaml` | `TargetMachine_180` -> superseded | `7,237` complexes; `5,789/724/724`; `3,277` Ab clusters | Superseded by fresh SAbDab2 mmCIF dual build (`D1.2v2_sabdab2_6cdr_vhh`) |
| `D1.2v2_sabdab2_6cdr_vhh` | Step 1.2 v2 (Data) | 2026-12-16 | `6b252d1` (clean) | `configs/data_sabdab2.yaml` (`res<=5.0`, `CA-CA<=4.5A`, internal `PDBFixer+OpenMM ff14SB`, `CDR@0.90, c=0.80`, `post2024>=2024/01/01`) | Live SAbDab2 CSVs + `8,686/8,686` RCSB `.cif.gz` + `AbMPNN/sabdab_splits.csv` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -u scripts/prepare_sabdab2_datasets.py --config configs/data_sabdab2.yaml` | `TargetMachine_180` -> `../data/paired_hl_6cdr` & `../data/vhh_3cdr` | `paired_hl_6cdr`: `6,455` unique (`5,146/662/647`, `3,553` clusters, `647` post2024 strict test, `502` scFv, `206` repaired, `2,758` term-masked); `vhh_3cdr`: `1,503` unique (`1,202/151/150`, `884` clusters, `150` post2024 strict test, `85` repaired, `639` term-masked) | 5/5 unit tests PASS without thread env var; all Fv `CA-CA<=4.5A` |

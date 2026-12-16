# Experiment Registry

Authoritative provenance ledger. Every run informing figures, tables, or decisions must record:
`Code Commit/Dirty` | `Config` | `Input Data Ref` | `Run Command` | `Execution Location`.

| Exp ID | Phase | Date | Code Commit / Dirty | Config | Input Data Ref | Run Command | Execution Location | Key Metrics | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `D1.2_paired_hl_6cdr` | Step 1.2 (Superseded) | 2026-12-16 | `07ff717` (clean) | `configs/data_6cdr.yaml` (`6-CDR@0.90, c=0.80`; `Ag@0.40, c=0.80`) | `imgt_filtered_fixed_split` (15,431 PDBs) + `AbMPNN/sabdab_splits.csv` | `python scripts/prepare_6cdr_dataset.py --config configs/data_6cdr.yaml` | `TargetMachine_180` -> superseded | `7,237` complexes; `5,789/724/724`; `3,277` Ab clusters | Superseded by fresh SAbDab2 mmCIF dual build (`D1.2v2_sabdab2_6cdr_vhh`) |
| `D1.2v2_sabdab2_6cdr_vhh` | Step 1.2 v2 (Data) | 2026-12-16 | `56feba7` (clean) | `configs/data_sabdab2.yaml` (`res<=5.0`, internal `PDBFixer+OpenMM ff14SB`, `CDR@0.90, c=0.80`, `post2024>=2024/01/01`) | Live SAbDab2 CSVs + `8,686/8,686` RCSB `.cif.gz` + `AbMPNN/sabdab_splits.csv` | `OPENMM_CPU_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -u scripts/prepare_sabdab2_datasets.py --config configs/data_sabdab2.yaml` | `TargetMachine_180` -> `../data/paired_hl_6cdr` & `../data/vhh_3cdr` | `paired_hl_6cdr`: `6,466` unique (`5,169/647/650`, `3,557` clusters, `650` post2024 strict test, `502` scFv, `200` repaired, `2,760` term-masked); `vhh_3cdr`: `1,509` unique (`1,207/151/151`, `887` clusters, `151` post2024 strict test, `88` repaired, `641` term-masked) | 5/5 unit tests + 50+50 `.pt` smoke checks PASS; recovered `7tht`/`9lyo`/`4fqr`/`6mph`/`1dzb` |

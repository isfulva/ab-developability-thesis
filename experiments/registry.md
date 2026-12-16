# Experiment Registry

Authoritative provenance ledger. Every run informing figures, tables, or decisions must record:
`Code Commit/Dirty` | `Config` | `Input Data Ref` | `Run Command` | `Execution Location`.

| Exp ID | Phase | Date | Code Commit / Dirty | Config | Input Data Ref | Run Command | Execution Location | Key Metrics | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `D1.2_paired_hl_6cdr` | Step 1.2 (Data) | 2026-12-16 | `07ff717` (clean) | `configs/data_6cdr.yaml` (`6-CDR@0.90, c=0.80`; `Ag@0.40, c=0.80`) | `imgt_filtered_fixed_split` (15,431 PDBs) + `AbMPNN/sabdab_splits.csv` | `python scripts/prepare_6cdr_dataset.py --config configs/data_6cdr.yaml` | `TargetMachine_180` -> `../data/paired_hl_6cdr` | `7,237` complexes; `5,789/724/724`; `3,277` Ab clusters (`max=59`); `311` AbMPNN test / `714` clean test; `146` unseen Ag | Dropped `Fv@0.90`+`6-CDR@0.70` after audit caught 4D5 scaffold chaining; 4/4 unit tests + 50-pt smoke check PASS |

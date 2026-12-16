# Repository Map & Multi-Host Operations

## 1. Project Purpose & Entry Points
- **Goal**: Developability-aware antigen-conditioned antibody CDR design (`Phase 1`: fresh SAbDab2 dual-modality datasets `paired_hl_6cdr` + `vhh_3cdr` & `FiLM-MPNN v2` ablations; `Phase 2–3`: developability predictor, rule filters, and closed-loop redesign).
- **Primary Dev/Train Root**: `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo` on `TargetMachine_180` (`clab180`).
- **Conda Environment**: `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` (`python=3.10.22`, PyTorch `2.5.1+cu121`, `transformers=4.52.3`, `openmm=8.6.0`, `pdbfixer=1.12`).

## 2. Directory & Material Ownership
| Path | Git Tracked | Responsibility & Placement Rules |
| --- | --- | --- |
| `repo/src/abdev/` | Yes | Core Python package (`data/`, `models/`, `train/`, `eval/`, `utils/`) |
| `repo/configs/` | Yes | YAML experiment & ablation configs (`configs/data_sabdab2.yaml`, etc.) |
| `repo/scripts/` | Yes | CLI entrypoints (`scripts/prepare_sabdab2_datasets.py`, etc.) |
| `repo/tests/` | Yes | Unit & integration tests (`tests/test_sabdab2_pipeline.py`) |
| `repo/experiments/registry.md` | Yes | Authoritative experiment provenance ledger |
| `repo/results/` | Yes | Compact CSVs, summary JSONs (`results/phase1_data/{paired,vhh}_*.json`), and thesis figures |
| `../data/` | No | Raw SAbDab2 mmCIFs (`raw_sabdab2/`) + processed `.pt` / `manifest.csv` (`paired_hl_6cdr/`, `vhh_3cdr/`) |
| `../runs/` | No | Checkpoints, training logs, TensorBoard events (`runs/phase1_mpnn/<YYYYMMDD>_<exp>/`) |
| `../tools/` | No | External binaries (`Abalign_Linux`, etc.) |
| `../tmp/` | No | Scratch intermediate files (cleaned at closeout) |

## 3. Dataset & Benchmark Alignment Rules (SAbDab2 mmCIF)
- **Live SAbDab2 + RCSB mmCIF Source (`../data/raw_sabdab2/`)**: Downloaded live `all-summary` and `all-sd-h-summary` CSVs + `8,686/8,686` `.cif.gz` files (`resolution <= 5.0 Å`, NMR excluded, `>=1 {PROTEIN,PEPTIDE}` and zero `{NUCLEIC-ACID,NUCLEIC,DNA,RNA,HAPTEN}` antigen, polypeptide `ATOM` extraction excluding sugars/ions/HETATM solvent, `min_ab_ag_ca_dist <= 15.0 Å`, `CA-CA <= 4.5 Å` Fv peptide-bond continuity). Legacy `/mnt/data4T` PDBs are untouched and unused.
- **Paired H+L 6-CDR Dataset (`../data/paired_hl_6cdr/`)**: `13,470` filtered rows -> `13,409` mmCIF-resolved -> `13,407` H & `13,398` L annotated by `Abalign_Linux` v1.2.11 (IMGT) -> `12,879` QC-passed -> **`6,455` exact-deduplicated `H_Fv+L_Fv+AG` complexes** (`has_light_chain=True`, including `502` `scFv`, `206` internally repaired via `PDBFixer` + restrained single-thread CPU vacuum `amber14/protein.ff14SB`, `2,758` terminal-overhang masked with `mask=0.0`). `6-CDR@0.90` (`c=0.80`) yields `3,553` clusters -> **`train=5,146` / `val=662` / `test=647`** (`post2024_strict_test=647`, `unseen_antigen val=98 / test=104`, `1,366` Ag clusters at `AG@0.40`).
- **VHH 3-CDR Dataset (`../data/vhh_3cdr/`)**: `3,655` filtered `SD-H` rows -> `3,650` mmCIF-resolved -> `3,621` H annotated by `Abalign_Linux` -> `3,330` QC-passed -> **`1,503` exact-deduplicated `H_Fv+AG` VHH complexes** (`has_light_chain=False`, `85` locally repaired, `639` terminal-overhang masked). `3-CDR@0.90` (`c=0.80`) yields `884` clusters -> **`train=1,202` / `val=151` / `test=150`** (`post2024_strict_test=150`, `unseen_antigen val=46 / test=70`, `505` Ag clusters at `AG@0.40`).
- **`.pt` Tensor Schema (`[H_Fv, (L_Fv), AG_0, ...]`)**: Full antigen coordinates preserved in `.pt` (`coords [L,4,3]` float32, missing atoms zeroed with `mask=0.0`, dynamic `<= 25 Å` / `Top-512` cropping applied in DataLoader). `chain_labels` (`{0: H, 1: L, 2: AG}`), `chain_encoding` (`1=H, 2=L, 3+=AG_k`, or `2+=AG_k` for VHH), `residue_idx` (`+100` jump across physical chains), `cdr_region_id` (`0` non-CDR, `1..6` = `H1..L3`), `cdr_mask`, `has_light_chain`, `modality`, `is_scfv`, `is_locally_repaired`, `is_post2024_strict`, `is_unseen_antigen`, plus `h_masked_seq`/`l_masked_seq` (`[MASK]`-tokenized via raw `BertTokenizer`). All `test` clusters have `pdb_date >= 2024/01/01` and zero PDB ID overlap with `/mnt/data4T/ZhangXuanZhe/AbMPNN/sabdab_splits.csv` (bidirectional zero leakage vs `ProteinMPNN` 2021-08 & `AbMPNN` 2023-07).

## 4. Active Version vs. Historical Experiments
- Active code lives on Git `main` (backed up to GitHub via deploy key).
- Every run outputs to a timestamped directory `../runs/<phase>/<YYYYMMDD>_<exp_name>/` containing resolved config snapshot, logs, and checkpoints.

## 5. Experiment Provenance & Logging
Record every experiment whose outputs inform tables, figures, or decisions in `experiments/registry.md` with all five mandatory fields:
- `code_commit_dirty` (Git short SHA + dirty status)
- `config` (YAML config path / key CLI overrides)
- `input_data_ref` (dataset path + split tag)
- `run_command` (exact command executed)
- `execution_location` (`host` + output directory; plus `local_path`, `remote_state`, `pullback` status if pulled back)

## 6. Multi-Host Placement & Read-Only Reuse
| Host / Role | Code Checkout | Read-Only Reuse (Data / Envs / Weights) | Output & Scratch (Write Root) | Sync & Pull-Back |
| --- | --- | --- | --- | --- |
| `TargetMachine_180` (primary train/eval) | `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo` | `/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/{vanilla_model_weights,AntiBERTy_md_smooth,vocab.txt}`, `.../AbMPNN/{abmpnn.pt,sabdab_splits.csv}`, `.../mmseqs/bin/mmseqs`, conda `nano_mpnn`/`prodigy` | `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/{data,runs,tools,tmp}`, `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` | Git push via deploy key; keep `.pt`/logs remote |
| `local` Mac (analysis/writing) | `/Users/fulva/Desktop/code/ab_developability_thesis` | Pulled compact metrics & figures | `results/`, `tmp/` (ignored) | Git pull; `rsync -avz --partial-dir=.rsync-partial` |

- `160_3090` is inactive by default unless explicitly requested by the user.
- **Reusable Pull-Back Filter**: Include `*.csv`, `*.json`, `*.md`, `*.png`, `*.pdf`, `*.svg`; Exclude `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `*.safetensors`, `*.pdb`, `*.cif`, `*.tar*`, `*.zip`, `events.out.tfevents*`. Verify pulled results with `rsync -avnc`.

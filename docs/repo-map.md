# Repository Map & Multi-Host Operations

## 1. Project Purpose & Entry Points
- **Goal**: Developability-aware antigen-conditioned antibody CDR design for conventional paired H+L antibodies (`Phase 1`: Abalign 6-CDR dataset + FiLM-MPNN v2 ablations; `Phase 2–3`: developability predictor, rule filters, and closed-loop redesign).
- **Primary Dev/Train Root**: `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo` on `TargetMachine_180` (`clab180`).
- **Conda Environment**: `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` (`python=3.10`, PyTorch CUDA 12.1).

## 2. Directory & Material Ownership
| Path | Git Tracked | Responsibility & Placement Rules |
| --- | --- | --- |
| `repo/src/abdev/` | Yes | Core Python package (`data/`, `models/`, `train/`, `eval/`, `utils/`) |
| `repo/configs/` | Yes | YAML experiment & ablation configs |
| `repo/scripts/` | Yes | CLI entrypoints for data prep, training, evaluation, and pull-back |
| `repo/experiments/registry.md` | Yes | Authoritative experiment provenance ledger |
| `repo/results/` | Yes | Compact CSVs, summary JSONs, and thesis figures (PNG/PDF) |
| `../data/` | No | Processed 6-CDR JSON/PT files and cluster splits |
| `../runs/` | No | Checkpoints, training logs, TensorBoard events (`runs/phase1_mpnn/<YYYYMMDD>_<exp>/`) |
| `../tools/` | No | External binaries (`Abalign_Linux`, etc.) |
| `../tmp/` | No | Scratch intermediate files (cleaned at closeout) |

## 3. Dataset & Benchmark Alignment Rules
- **Source Structures & 6-CDR Dataset (`../data/paired_hl_6cdr/`)**: Read-only scan of 15,431 PDBs in `imgt_filtered_fixed_split` (`10,990` paired `H+L` + `4,441` H-only) yields `10,835` protein/peptide paired candidates -> `10,780` H & `10,723` L annotated by `Abalign_Linux` v1.2.11 (IMGT) -> `10,662` QC-passed -> **`7,237` deduplicated `H+L+AG` 6-CDR complexes**.
- **`.pt` Tensor Schema (`[H_Fv, L_Fv, AG_0, ...]`)**: `coords` (`[L,4,3]` float32, NaNs zeroed with `mask=0.0`), `chain_labels` (`{0: H, 1: L, 2: AG}`), `chain_encoding` (`1=H, 2=L, 3+=AG_k`), `residue_idx` (`+100` jump across physical chains), `cdr_region_id` (`0` non-CDR, `1..6` = `H1..L3`), `cdr_mask`, `h_cdr_positions`/`l_cdr_positions`/`cdr_positions`, plus `h_masked_seq`/`l_masked_seq` (`[MASK]`-tokenized via raw `BertTokenizer`). `AntiBERTy` (`AntiBERTy_md_smooth`, no LoRA) encodes `H` and `L` separately; `ab_mask = (chain_labels < 2)` enforces FiLM identity protection on antigen nodes.
- **Fair Benchmark Splitting**: Antibody `6-CDR@0.90` (`MMseqs2`, `--min-seq-id 0.90 --cov-mode 0 -c 0.80`, `3,277` clusters, max size `59`, avoiding 4D5 scaffold chaining) aligned with `/mnt/data4T/ZhangXuanZhe/AbMPNN/sabdab_splits.csv`, plus `Ag@0.40` (`c=0.80`, `1,517` clusters) for `is_unseen_antigen` evaluation. Split: **`train=5,789` / `val=724` / `test=724`**, including **`311` `AbMPNN` official test**, **`714` `abmpnn_clean_test`** (0 `AbMPNN` train homologs), and **`146` unseen-antigen test** complexes.

## 4. Active Version vs. Historical Experiments
- Active code lives on Git `main` (tagged/backed up to GitHub via deploy key).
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
| `TargetMachine_180` (primary train/eval) | `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo` | `/mnt/data4T/ZhangXuanZhe/Test/all_structures/imgt_filtered_fixed_split`, `.../Nano_MPNN/Nanompnn/checkpoints/{vanilla_model_weights,AntiBERTy_md_smooth,vocab.txt}`, `.../AbMPNN/{abmpnn.pt,sabdab_splits.csv}`, `.../mmseqs/bin/mmseqs`, conda `nano_mpnn`/`prodigy` | `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/{data,runs,tools,tmp}`, `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` | Git push via deploy key; keep `.pt`/logs remote |
| `local` Mac (analysis/writing) | `/Users/fulva/Desktop/code/ab_developability_thesis` | Pulled compact metrics & figures | `results/`, `tmp/` (ignored) | Git pull; `rsync -avz --partial-dir=.rsync-partial` |

- `160_3090` is inactive by default unless explicitly requested by the user.
- **Reusable Pull-Back Filter**: Include `*.csv`, `*.json`, `*.md`, `*.png`, `*.pdf`, `*.svg`; Exclude `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `*.safetensors`, `*.pdb`, `*.cif`, `*.tar*`, `*.zip`, `events.out.tfevents*`. Verify pulled results with `rsync -avnc`.

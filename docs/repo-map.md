# Repository Map & Multi-Host Operations

## 1. Project Purpose & Entry Points
- **Goal**: Developability-aware antigen-conditioned antibody CDR design (`Phase 1`: fresh SAbDab2 dual-modality datasets `paired_hl_6cdr` + `vhh_3cdr` & `FiLM-MPNN v2` ablations; `Phase 2–3`: developability predictor, rule filters, and closed-loop redesign).
- **Primary Dev/Train Root**: `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo` on `TargetMachine_180` (`clab180`).
- **Conda Environment**: `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` (`python=3.10.22`, PyTorch `2.5.1+cu121`, `transformers=4.52.3`, `openmm=8.6.0`, `pdbfixer=1.12`).

## 2. Directory & Material Ownership
| Path | Git Tracked | Responsibility & Placement Rules |
| --- | --- | --- |
| `repo/src/abdev/` | Yes | Core Python package (`data/`, `models/`, `train/`, `eval/`, `utils/`) |
| `repo/configs/` | Yes | YAML experiment & ablation configs (`configs/data_sabdab2.yaml`, `configs/phase1/*.yaml`) |
| `repo/scripts/` | Yes | CLI entrypoints (`prepare_sabdab2_datasets.py`, `precompute_antiberty.py`, `train_phase1.py`, `eval_phase1.py`) |
| `repo/tests/` | Yes | Unit & integration tests (`test_sabdab2_pipeline.py`, `test_phase1_models.py`) |
| `repo/experiments/registry.md` | Yes | Authoritative experiment provenance ledger |
| `repo/results/` | Yes | Compact CSVs, summary JSONs (`phase1_data/`, `phase1_mpnn/`), and thesis figures |
| `../data/` | No | Raw SAbDab2 mmCIFs (`raw_sabdab2/`), processed `.pt` + `manifest.csv` + `antiberty_cache_fp16.pt` (`paired_hl_6cdr/`, `vhh_3cdr/`) |
| `../runs/` | No | Checkpoints, training logs, TensorBoard events (`runs/phase1_mpnn/<YYYYMMDD>_<exp>/`) |
| `../tools/` | No | External binaries (`Abalign_Linux`, etc.) |
| `../tmp/` | No | Scratch intermediate files (cleaned at closeout) |

## 3. Dataset & Benchmark Alignment Rules (SAbDab2 mmCIF)
- **Live SAbDab2 + RCSB mmCIF Source (`../data/raw_sabdab2/`)**: Downloaded live `all-summary` and `all-sd-h-summary` CSVs + `8,686/8,686` `.cif.gz` files (`resolution <= 5.0 Å`, NMR excluded, `>=1 {PROTEIN,PEPTIDE}` and zero `{NUCLEIC-ACID,NUCLEIC,DNA,RNA,HAPTEN}` antigen, polypeptide `ATOM` extraction excluding sugars/ions/HETATM solvent, `min_ab_ag_ca_dist <= 15.0 Å`, `CA-CA <= 4.5 Å` Fv peptide-bond continuity). Legacy `/mnt/data4T` PDBs are untouched and unused.
- **Paired H+L 6-CDR Dataset (`../data/paired_hl_6cdr/`)**: `13,470` filtered rows -> `13,409` mmCIF-resolved -> `13,407` H & `13,398` L annotated by `Abalign_Linux` v1.2.11 (IMGT) -> `12,879` QC-passed -> **`6,455` exact-deduplicated `H_Fv+L_Fv+AG` complexes** (`has_light_chain=True`, including `502` `scFv`, `206` internally repaired via `PDBFixer` + restrained single-thread CPU vacuum `amber14/protein.ff14SB`, `2,758` terminal-overhang masked with `mask=0.0`). `6-CDR@0.90` (`c=0.80`) yields `3,553` clusters -> **`train=5,146` / `val=662` / `test=647`** (`post2024_strict_test=647`, `unseen_antigen val=98 / test=104`, `1,366` Ag clusters at `AG@0.40`).
- **VHH 3-CDR Dataset (`../data/vhh_3cdr/`)**: `3,655` filtered `SD-H` rows -> `3,650` mmCIF-resolved -> `3,621` H annotated by `Abalign_Linux` -> `3,330` QC-passed -> **`1,503` exact-deduplicated `H_Fv+AG` VHH complexes** (`has_light_chain=False`, `85` locally repaired, `639` terminal-overhang masked). `3-CDR@0.90` (`c=0.80`) yields `884` clusters -> **`train=1,202` / `val=151` / `test=150`** (`post2024_strict_test=150`, `unseen_antigen val=46 / test=70`, `505` Ag clusters at `AG@0.40`).
- **`.pt` Tensor Schema & Precomputed AntiBERTy Cache (`[H_Fv, (L_Fv), AG_0, ...]`)**: Full antigen coordinates preserved in `.pt`; DataLoader (`src/abdev/data/dataset.py`) applies **dynamic `<= 25 Å / Top-512` antigen cropping** while keeping exact original `residue_idx` and per-physical-chain `chain_encoding`, auto-detects `paired_hl` vs `vhh`, and precomputes `interface_cdr_mask` (`CA <= 8.0 Å`) before cropping. Frozen raw `AntiBERTy_md_smooth` (no LoRA) FP16 caches (`max_diff < 0.002` vs FP32) are saved at `../data/{paired_hl_6cdr,vhh_3cdr}/antiberty_cache_fp16.pt`. All `test` clusters have `pdb_date >= 2024/01/01` and zero PDB ID overlap with `AbMPNN/sabdab_splits.csv` (bidirectional zero leakage vs `ProteinMPNN` 2021-08 & `AbMPNN` 2023-07).

## 4. Phase 1 Architecture & Baselines (`FiLM-MPNN v2`)
- **`src/abdev/models/protein_mpnn.py`**: Exact `v_48_020.pt`/`abmpnn.pt` compatible `ProteinMPNN` (`strict=True`), eval-safe `augment_eps` (`if self.training`), fixed-before-design `build_decoding_order`, vectorized-prefix `sample()`, and post-`norm1` / pre-`dense` FiLM injection hooks in both `EncLayer` and `DecLayer`.
- **`src/abdev/models/film_mpnn.py`**: `FiLMProteinMPNN` supporting arbitrary `film_layers` subset of `{"enc0","enc1","enc2","dec0","dec1","dec2"}` via zero-init `BoundedResidualFiLM` (`gamma = 1 + s_g*tanh`, `beta = s_b*tanh`) with strict `ab_mask = (chain_labels < 2) & (mask > 0.5)` antigen identity guard.
- **Zero-Shot Baselines (`results/phase1_mpnn/baselines_summary.csv`)**: Verified on `paired_hl_6cdr/test` (647) & `vhh_3cdr/test` (150) with `crop_minus_full_aar` within `[-0.14%, +0.49%]` (validating dynamic `25 Å / Top-512` cropping).
- **Phase 1 Batch A Layer Ablations (`results/phase1_mpnn/batch_a_comparison.csv`)**: Across 7 runs trained on `paired_hl_6cdr/train` (effective `BS=16`, `bs=4 x accum=4`, `film_lr=1e-3`, `mpnn_lr=1e-4`), FiLM conditioning improved `6-CDR AAR` from `64.54%` (`no_film`) to `71.08%` (`enc2`, best PPL `2.704`, H3 `58.86%`) and `71.22%` (`enc012_dec0`, PPL `2.7295`, VHH zero-shot `51.71%`), showing monotonic depth gain `enc0 -> enc1 -> enc2` and strong parameter efficiency (`69.57%` with `148.8K` FiLM-only trainable params).
- **Phase 1 Batch B Combination, Noise & Joint Ablations (`results/phase1_mpnn/batch_b_comparison.csv`)**: Main-line runs strictly initialized from vanilla `ProteinMPNN` (`v_48_020.pt`) revealed: (i) strict monotonic noise sensitivity (`eps=0.0` achieved `PPL=2.6720 / 6-CDR=71.44% / Iface=63.27%` vs `0.1` `2.7040` and `0.2` `2.7309`); (ii) positive bidirectional transfer in `paired_hl + vhh` joint training (`enc2`, lifting paired `H3` to `59.58%` and `VHH 3-CDR` from `50.66%` to `58.73%`); and (iii) synergistic `enc2+dec0` antigen sensitivity (`DeltaAg_Iface=+8.26%`, `6-CDR=71.42%`). Two additional `abmpnn.pt` runs verified plug-and-play orthogonality (`Unseen=73.87%`), retained purely as auxiliary reference outside main-line champion selection.
- **Phase 1 Batch C Decoder-Layer Ablations (`results/phase1_mpnn/batch_c_comparison.csv`)**: Strictly initialized from vanilla `ProteinMPNN` (`v_48_020.pt`, `eps=0.1`), completing the symmetric 6-layer Encoder x Decoder depth study (`enc0 -> enc1 -> enc2 -> dec0 -> dec1 -> dec2`): validation NLL improved strictly monotonically across all 6 single layers (`0.9714 -> 0.9470 -> 0.9397 -> 0.9339 -> 0.9220 -> 0.9145`), with `[dec2]` reaching `6-CDR=71.52% / Iface=63.45% / Unseen=73.73% / DeltaAg_Iface=+8.27%` and `[enc2,dec012]` reaching `6-CDR=71.64%`, while stacking all layers (`dec012` / `enc012_dec012`) caused earlier overfitting. Unified scientific summary consolidated in `results/phase1_mpnn/phase1_master_table.csv`.
- **Phase 1 Step 1.4d Champion Refinement (`results/phase1_mpnn/step14d_champion_comparison.csv`)**: All 7 canonical runs strictly initialized from vanilla `ProteinMPNN` (`v_48_020.pt`, `seed=42`). Pure-Paired champions set new peaks: `mpnn_D2_hl_eps00_cos` (`6-CDR=71.94%`), `mpnn_D2_hl_eps002_cos` (`Unseen=74.28%`, `PPL=2.6669`, `Iface=63.87%`), and `mpnn_E2D2_hl_eps00_plateau` (`PPL=2.6642`, `H3=59.66%`). Unified cross-modal champions further pushed both domains simultaneously: `mpnn_D2_joint_eps00_plateau` achieved the highest `Paired Iface=63.91%` (`Unseen=74.27%`) while breaking `60%` on nanobodies (`VHH 3-CDR=60.10%`, `H3=54.50%`), and `mpnn_E2D2_joint_eps00_plateau` reached `VHH PPL=3.8732`.

## 5. Experiment Provenance & Logging
Record every experiment whose outputs inform tables, figures, or decisions in `experiments/registry.md` with all five mandatory fields:
`code_commit_dirty` | `config` | `input_data_ref` | `run_command` | `execution_location`.

## 6. Multi-Host Placement & Read-Only Reuse
| Host / Role | Code Checkout | Read-Only Reuse (Data / Envs / Weights) | Output & Scratch (Write Root) | Sync & Pull-Back |
| --- | --- | --- | --- | --- |
| `TargetMachine_180` (primary train/eval) | `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/repo` | `/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/{vanilla_model_weights,AntiBERTy_md_smooth,vocab.txt}`, `.../AbMPNN/{abmpnn.pt,sabdab_splits.csv}`, `.../mmseqs/bin/mmseqs`, conda `nano_mpnn`/`prodigy` | `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/{data,runs,tools,tmp}`, `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` | Git push via deploy key; keep `.pt`/logs remote |
| `local` Mac (analysis/writing) | `/Users/fulva/Desktop/code/ab_developability_thesis` | Pulled compact metrics & figures | `results/`, `tmp/` (ignored) | Git pull; `rsync -avz --partial-dir=.rsync-partial` |

- `160_3090` is inactive by default unless explicitly requested by the user.
- **Reusable Pull-Back Filter**: Include `*.csv`, `*.json`, `*.md`, `*.png`, `*.pdf`, `*.svg`; Exclude `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `*.safetensors`, `*.pdb`, `*.cif`, `*.tar*`, `*.zip`, `events.out.tfevents*`. Verify pulled results with `rsync -avnc`.

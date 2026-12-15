# Project Conventions
- Place all runtime outputs, checkpoints, logs, new datasets, and new tools under `/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/{data,runs,tools,tmp}` and install packages only into `/mnt/data4T_2/ZhangXuanZhe/conda_envs/ab_thesis` (never write into `repo/` or `/mnt/data4T`).
- Reuse `/mnt/data4T/ZhangXuanZhe/` datasets, checkpoints, `mmseqs`, and existing conda environments (`nano_mpnn`, `prodigy`) strictly read-only; keep all external projects and teammates directories unmodified.
- Write all source code and code comments in English.
- Before placing data, reorganizing directories, touching remote servers, or pulling back results, read `docs/repo-map.md`.

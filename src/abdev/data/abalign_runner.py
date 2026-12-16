"""Abalign CLI wrapper, IMGT CDR parser, and coordinate alignment utilities."""

from __future__ import annotations

import subprocess
from pathlib import Path


def write_fasta(records: list[tuple[str, str]], fasta_path: Path | str) -> None:
    """Write sequence records to FASTA without wrapping."""
    path = Path(fasta_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for seq_id, seq in records:
            fh.write(f">{seq_id}\n{seq}\n")


def run_abalign(
    fasta_path: Path | str,
    out_msa: Path | str,
    out_num: Path | str,
    chain_type: str,
    abalign_dir: Path | str,
    threads: int = 16,
) -> Path:
    """Run Abalign in batch mode for Heavy (-ah) or Light (-al) chains."""
    if chain_type not in ("H", "L"):
        raise ValueError(f"Unsupported chain_type: {chain_type}")

    abalign_root = Path(abalign_dir).resolve()
    abalign_bin = abalign_root / "lib" / "Abalign"
    fasta_abs = Path(fasta_path).resolve()
    out_msa_abs = Path(out_msa).resolve()
    out_num_abs = Path(out_num).resolve()
    out_msa_abs.parent.mkdir(parents=True, exist_ok=True)
    out_num_abs.parent.mkdir(parents=True, exist_ok=True)

    flag = "-ah" if chain_type == "H" else "-al"
    cmd = [
        str(abalign_bin),
        "-i", str(fasta_abs),
        flag, str(out_msa_abs),
        "-o", str(out_num_abs),
        "-g",
        "-s",
        "-t", str(threads),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(abalign_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    temp_path = Path(f"{out_msa_abs}.temp.txt")
    # Note: Abalign returns exit code 1 even after cleanly finishing all sequences.
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"Abalign failed with code {proc.returncode}: {proc.stderr[-500:]}"
        )
    if not temp_path.exists() or temp_path.stat().st_size == 0:
        raise RuntimeError(
            f"Abalign did not produce non-empty temp file {temp_path}. "
            f"stdout={proc.stdout[-300:]} stderr={proc.stderr[-300:]}"
        )
    return temp_path


def _parse_gene_metadata(header_line: str) -> tuple[str, str, str, str]:
    """Parse sample_id, v_gene, j_gene, and species from Abalign header line."""
    tokens = header_line.lstrip(">").strip().split("|")
    sample_id = tokens[0].strip()
    v_gene = ""
    j_gene = ""
    species = ""

    for idx, tok in enumerate(tokens[1:], start=1):
        if tok.startswith("VGENE="):
            v_gene = tok.split("=", 1)[1].strip()
            if idx + 1 < len(tokens) and "=" not in tokens[idx + 1]:
                species = tokens[idx + 1].strip()
        elif tok.startswith("JGENE="):
            j_gene = tok.split("=", 1)[1].strip()
            if not species and idx + 1 < len(tokens) and "=" not in tokens[idx + 1]:
                species = tokens[idx + 1].strip()

    return sample_id, v_gene, j_gene, species


def parse_abalign_temp(temp_path: Path | str) -> tuple[dict[str, dict], list[tuple[str, str]]]:
    """Parse Abalign *.temp.txt into IMGT CDR positions and metadata."""
    records: dict[str, dict] = {}
    rejected: list[tuple[str, str]] = []

    current_header: str | None = None
    seq_chunks: list[str] = []

    def _flush(header: str, raw_seq: str) -> None:
        sample_id, v_gene, j_gene, species = _parse_gene_metadata(header)
        ungapped = raw_seq.replace("-", "")
        parts = ungapped.split("*")
        if len(parts) != 7:
            rejected.append((sample_id, f"invalid_cdr_segments:{len(parts)}"))
            return
        if any(len(parts[idx]) == 0 for idx in (1, 3, 5)):
            rejected.append((sample_id, "empty_cdr_region"))
            return

        fv_seq = "".join(parts)
        pos = 0
        cdr_positions: dict[str, list[int]] = {}
        cdr_names = {1: "CDR1", 3: "CDR2", 5: "CDR3"}
        for idx, segment in enumerate(parts):
            end = pos + len(segment)
            if idx in cdr_names:
                name = cdr_names[idx]
                assert fv_seq[pos:end] == segment
                cdr_positions[name] = [pos, end]
            pos = end

        records[sample_id] = {
            "fv_seq": fv_seq,
            "cdr_positions": cdr_positions,
            "cdr_seqs": {
                "CDR1": parts[1],
                "CDR2": parts[3],
                "CDR3": parts[5],
            },
            "v_gene": v_gene,
            "j_gene": j_gene,
            "species": species,
        }

    with open(temp_path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    _flush(current_header, "".join(seq_chunks))
                current_header = line
                seq_chunks = []
            else:
                seq_chunks.append(line)

        if current_header is not None:
            _flush(current_header, "".join(seq_chunks))

    return records, rejected


def align_fv_to_pdb_chain(
    fv_seq: str,
    pdb_residues: list[dict],
) -> tuple[tuple[int, int] | None, str | None]:
    """Find exact contiguous Fv match within a PDB residue list."""
    pdb_seq = "".join(r["aa"] for r in pdb_residues)
    start = pdb_seq.find(fv_seq)
    if start == -1:
        return None, "fv_not_in_pdb"
    if pdb_seq.find(fv_seq, start + 1) != -1:
        return None, "ambiguous_fv_match"
    return (start, start + len(fv_seq)), None

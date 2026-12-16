from pathlib import Path
from typing import Dict, List, Tuple

VALID_DNA = set("ACGT")
AMBIGUOUS_DNA = set("NRYSWKMBDHV")


def parse_fasta_text(fasta_text: str) -> List[Tuple[str, str]]:
    if not fasta_text or not fasta_text.strip():
        raise ValueError("Input FASTA content is empty.")

    records: List[Tuple[str, str]] = []
    current_id = None
    seq_chunks: List[str] = []

    for raw_line in fasta_text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None:
                records.append((current_id, "".join(seq_chunks).upper()))
            header = line[1:].strip()
            if not header:
                raise ValueError("Malformed FASTA header: empty identifier after '>'.")
            current_id = header.split()[0]
            seq_chunks = []
        else:
            if current_id is None:
                raise ValueError("Invalid FASTA format: sequence data appeared before '>' header.")
            seq_chunks.append(line.replace(" ", ""))

    if current_id is not None:
        records.append((current_id, "".join(seq_chunks).upper()))

    if not records:
        raise ValueError("No valid FASTA records found.")
    return records


def load_fasta_file(filepath: str | Path) -> List[Tuple[str, str]]:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"FASTA file not found: {path}")
    return parse_fasta_text(path.read_text(encoding="utf-8"))


def validate_sequence(seq: str, allow_ambiguous: bool = True) -> Dict:
    cleaned = seq.strip().upper()
    if not cleaned:
        raise ValueError("Sequence is empty.")

    allowed = VALID_DNA | AMBIGUOUS_DNA if allow_ambiguous else VALID_DNA
    invalid_chars = sorted(set(cleaned) - allowed)
    if invalid_chars:
        raise ValueError(f"Invalid DNA characters detected: {', '.join(invalid_chars)}")

    ambiguous_count = sum(1 for base in cleaned if base in AMBIGUOUS_DNA)
    n_count = cleaned.count("N")
    return {
        "sequence": cleaned,
        "length": len(cleaned),
        "ambiguous_count": ambiguous_count,
        "n_count": n_count,
        "is_strict_acgt": ambiguous_count == 0,
    }

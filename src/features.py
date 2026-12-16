import itertools
import math
from typing import Dict, List
import pandas as pd

BASES = ("A", "C", "G", "T")


def shannon_entropy(seq: str) -> float:
    s = [b for b in seq.upper() if b in BASES]
    if not s:
        return 0.0
    n = len(s)
    entropy = 0.0
    for b in BASES:
        p = s.count(b) / n
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def extract_sequence_features(seq: str, k_values: List[int] = [2, 3]) -> Dict[str, float]:
    s = seq.strip().upper()
    acgt_seq = "".join(b for b in s if b in BASES)
    n = max(len(acgt_seq), 1)

    feats: Dict[str, float] = {
        "gc_content": (acgt_seq.count("G") + acgt_seq.count("C")) / n,
        "at_content": (acgt_seq.count("A") + acgt_seq.count("T")) / n,
        "shannon_entropy": shannon_entropy(acgt_seq),
    }

    for b in BASES:
        feats[f"freq_{b}"] = acgt_seq.count(b) / n

    for k in k_values:
        vocab = ["".join(p) for p in itertools.product(BASES, repeat=k)]
        counts = {kmer: 0 for kmer in vocab}
        total_kmers = max(len(s) - k + 1, 1)
        for i in range(len(s) - k + 1):
            sub = s[i : i + k]
            if sub in counts:
                counts[sub] += 1
        for kmer in vocab:
            feats[f"kmer_{kmer}"] = counts[kmer] / total_kmers

    return feats


def featurize_sequences(sequences: List[str], k_values: List[int] = [2, 3]) -> pd.DataFrame:
    rows = [extract_sequence_features(seq, k_values=k_values) for seq in sequences]
    return pd.DataFrame(rows)

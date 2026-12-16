from typing import Dict, List

COMPLEMENT_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def analyze_sequence(seq: str) -> Dict:
    s = seq.strip().upper()
    if not s:
        raise ValueError("Cannot analyze an empty sequence.")

    counts = {b: s.count(b) for b in ("A", "T", "G", "C", "N")}
    acgt_total = counts["A"] + counts["T"] + counts["G"] + counts["C"]
    if acgt_total == 0:
        raise ValueError("Sequence contains no unambiguous A/C/G/T bases.")

    gc_pct = ((counts["G"] + counts["C"]) / acgt_total) * 100.0
    at_pct = ((counts["A"] + counts["T"]) / acgt_total) * 100.0
    complement = s.translate(COMPLEMENT_TABLE)
    reverse_complement = complement[::-1]

    return {
        "length": len(s),
        "counts": counts,
        "gc_percent": round(gc_pct, 2),
        "at_percent": round(at_pct, 2),
        "complement": complement,
        "reverse_complement": reverse_complement,
    }


def sliding_window_gc(seq: str, window: int = 50, step: int = 10) -> List[Dict]:
    s = seq.strip().upper()
    if len(s) < window:
        stats = analyze_sequence(s)
        return [{"start": 0, "end": len(s), "gc_percent": stats["gc_percent"]}]

    profile = []
    for start in range(0, len(s) - window + 1, step):
        sub = s[start : start + window]
        gc = sub.count("G") + sub.count("C")
        acgt = gc + sub.count("A") + sub.count("T")
        gc_pct = round((gc / acgt) * 100.0, 2) if acgt > 0 else 0.0
        profile.append({"start": start, "end": start + window, "gc_percent": gc_pct})
    return profile

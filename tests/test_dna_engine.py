import pytest
from src.sequence_io import parse_fasta_text, validate_sequence
from src.dna_analyzer import analyze_sequence
from src.features import extract_sequence_features


def test_known_reference_sequence():
    seq = "ATGCGTACGTAGCTAG"
    res = analyze_sequence(seq)
    assert res["length"] == 16
    assert res["counts"]["A"] == 4
    assert res["counts"]["T"] == 4
    assert res["counts"]["G"] == 5
    assert res["counts"]["C"] == 3
    assert res["gc_percent"] == 50.00
    assert res["at_percent"] == 50.00
    assert res["complement"] == "TACGCATGCATCGATC"
    assert res["reverse_complement"] == "CTAGCTACGTACGCAT"


def test_fasta_parsing_and_invalid_input():
    fasta = ">seq1 test\nATGC\nGTAC\n"
    records = parse_fasta_text(fasta)
    assert records == [("seq1", "ATGCGTAC")]

    with pytest.raises(ValueError):
        parse_fasta_text("")

    with pytest.raises(ValueError):
        validate_sequence("ATGCX123")


def test_feature_vector_consistency():
    f1 = extract_sequence_features("ATGCGTACGTAGCTAG", k_values=[2, 3])
    f2 = extract_sequence_features("GGGGCCCCAAAATTTT", k_values=[2, 3])
    assert list(f1.keys()) == list(f2.keys())
    assert "kmer_CG" in f1

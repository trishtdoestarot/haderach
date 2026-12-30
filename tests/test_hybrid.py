"""Unit tests for the hybrid recall merge (RRF) — pure, no DB, no model.
DB-backed recall (text/cosine/vector SQL) is covered by the live
integration script against a real Postgres."""
from mnemosyne.recall import RRF_K, rrf_merge


def _doc(i):
    return {"id": i, "topic": f"t{i}", "content": f"c{i}", "veracity": 50}


def test_doc_in_both_lists_ranks_first():
    text = [_doc(1), _doc(2), _doc(3)]
    vector = [_doc(2), _doc(4)]
    out = rrf_merge({"text": text, "vector": vector}, limit=10)
    assert out[0]["id"] == 2  # in both lists
    assert out[0]["_via"] == "text+vector"
    assert out[1]["id"] in (1, 4)


def test_rrf_score_is_summed_reciprocals():
    text = [_doc(1)]
    vector = [_doc(1)]
    out = rrf_merge({"text": text, "vector": vector}, limit=5)
    expected = 1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 1)
    assert out[0]["_rrf_score"] == round(expected, 6)


def test_deterministic_repeated_calls():
    text = [_doc(3), _doc(1), _doc(2)]
    vector = [_doc(2), _doc(1), _doc(9)]
    a = rrf_merge({"text": text, "vector": vector}, limit=10)
    b = rrf_merge({"text": text, "vector": vector}, limit=10)
    assert a == b
    # doc 1 and 2 both in both lists; doc 1 ranks better in text (rank 1 vs 0? no:
    # doc1 text-rank 1, doc2 text-rank 2; doc2 vector-rank 0, doc1 vector-rank 1)
    # net: doc1 = 1/(k+2)+1/(k+2); doc2 = 1/(k+3)+1/(k+1) -> doc2 higher
    assert a[0]["id"] == 2


def test_ties_broken_by_id_ascending():
    text = [_doc(7), _doc(3)]
    out = rrf_merge({"text": text}, limit=5)
    # equal scores (same rank position impossible here); force a tie:
    tied = rrf_merge({"a": [_doc(9)], "b": [_doc(5)]}, limit=5)
    scores = {d["id"]: d["_rrf_score"] for d in tied}
    assert scores[9] == scores[5]
    assert [d["id"] for d in tied] == [5, 9]  # id ascending on tie


def test_limit_respected():
    text = [_doc(i) for i in range(10)]
    out = rrf_merge({"text": text}, limit=3)
    assert len(out) == 3


def test_docs_without_id_skipped():
    text = [{"topic": "no id"}, _doc(1)]
    out = rrf_merge({"text": text}, limit=5)
    assert [d["id"] for d in out] == [1]


def test_single_list_passthrough_via_label():
    text = [_doc(1), _doc(2)]
    out = rrf_merge({"text": text}, limit=10)
    assert all(d["_via"] == "text" for d in out)

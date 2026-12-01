"""
Regression test: a stale document revision must be filtered out even when the
newer revision of that document is NOT among the retrieved candidates.
(Old behaviour computed "latest" only over the retrieved chunks, so the stale
revision survived.)  Uses fakes; needs no chromadb / index.
"""
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
stub = types.ModuleType("ingest.build_index")
stub.get_chroma_collection = lambda: None
sys.modules.setdefault("ingest", types.ModuleType("ingest"))
sys.modules["ingest.build_index"] = stub
from retrieval import retrieve as R  # noqa: E402


class FakeBM25:
    def __init__(self, scores):
        self.scores = scores

    def get_scores(self, tokens):
        return self.scores


def meta(doc, rev):
    return {"doc_id": doc, "revision": rev, "title": "t", "section": "s"}


class RevisionFilter(unittest.TestCase):
    def test_stale_revision_filtered_when_newer_not_retrieved(self):
        # corpus: SOP-022 has revB (old) and revC (new). Only revB matches the query.
        metas = [meta("SOP-022", "B"), meta("SOP-022", "C"), meta("SOP-014", "C")]
        idx = {"bm25": FakeBM25([5.0, 0.0, 0.0]), "chunk_ids": ["b1", "c1", "x1"],
               "texts": ["old", "new", "other"], "metadatas": metas}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bm25.pkl"
            path.write_bytes(pickle.dumps({**idx, "bm25": None}))  # exists on disk
            with mock.patch.object(R, "BM25_INDEX_PATH", path), \
                 mock.patch.object(R, "_BM25", idx), \
                 mock.patch.object(R, "_CORPUS_LATEST", None), \
                 mock.patch.object(R, "_vector_search", return_value=[]), \
                 mock.patch.object(R, "TOP_K_KEYWORD", 1), \
                 mock.patch.object(R, "ENFORCE_LATEST_REVISION_ONLY", True):
                out = R.retrieve("calibration", top_k=3)
        self.assertNotIn("b1", [c.chunk_id for c in out])


if __name__ == "__main__":
    unittest.main()

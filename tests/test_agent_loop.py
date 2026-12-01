"""
Unit tests for the verifier loop, retrieval client/service and citation checks.
No Ollama or index needed: LLM and retrieval are faked.

    python -m unittest tests.test_agent_loop -v
"""
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import generate_report as gr
from inference import verifier
from retrieval import client as rclient
from retrieval import service as rservice
from retrieval.schema import RetrievedChunk
from validation.citation_check import validate_finding


def chunk(cid, text="text", doc="SOP-022"):
    return RetrievedChunk(cid, doc, "B", "Title", "sec", text, 0.03)


class FakeLLM:
    """Returns queued responses; raises if a queued item is an Exception."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, system=None, **kw):
        self.calls.append(prompt)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def finding_json(cat="observation", cited=("c1",), conf="medium", detail="See c1."):
    return {"category": cat, "summary": "s", "detail": detail,
            "cited_chunk_ids": list(cited), "confidence": conf}


def verdict_json(v="supported", query="", rec="observation", reason="ok"):
    return {"verdict": v, "reason": reason, "follow_up_query": query, "recommended_category": rec}


class AgentLoop(unittest.TestCase):
    def run_finding(self, gen, ver, retrieval):
        gen_llm, ver_llm = FakeLLM(gen), FakeLLM(ver)
        retr = mock.Mock(side_effect=retrieval)
        with mock.patch.object(gr, "remote_client", return_value=gen_llm), \
             mock.patch.object(verifier, "verifier_client", return_value=ver_llm), \
             mock.patch.object(gr, "retrieve_remote", retr):
            f = gr.generate_finding("Gauge GB-12 log says in cal, label says overdue.")
        return f, gen_llm, ver_llm, retr

    def test_needs_more_evidence_triggers_second_retrieval(self):
        f, gen, ver, retr = self.run_finding(
            gen=[finding_json(), finding_json(cat="possible_non_conformance", cited=("c2",), detail="c2 says remove")],
            ver=[verdict_json("needs_more_evidence", query="expired calibration remove from service"),
                 verdict_json("supported", rec="possible_non_conformance")],
            retrieval=[[chunk("c1")], [chunk("c2"), chunk("c1")]],
        )
        self.assertEqual(retr.call_count, 2)
        self.assertEqual(retr.call_args_list[1].args[0], "expired calibration remove from service")
        self.assertEqual(f.verify_rounds, 2)
        self.assertEqual(f.verifier_verdict, "supported")
        self.assertEqual(f.category, "possible_non_conformance")
        self.assertIn("[c2]", gen.calls[1])           # generator saw the new chunk
        self.assertEqual(f.retrieved_chunk_ids[0], "c2")

    def test_rounds_are_bounded(self):
        f, gen, ver, retr = self.run_finding(
            gen=[finding_json(), finding_json()],
            ver=[verdict_json("needs_more_evidence", query="q1"),
                 verdict_json("needs_more_evidence", query="q2")],
            retrieval=[[chunk("c1")], [chunk("c2")]],
        )
        self.assertEqual(f.verify_rounds, 2)
        self.assertEqual(len(gen.calls), 2)
        self.assertEqual(f.verifier_verdict, "needs_more_evidence")
        self.assertEqual(f.confidence, "low")          # not positively supported

    def test_repeated_query_stops_loop(self):
        f, *_ = self.run_finding(
            gen=[finding_json()],
            ver=[verdict_json("needs_more_evidence", query="Gauge GB-12 log says in cal, label says overdue.")],
            retrieval=[[chunk("c1")]],
        )
        self.assertEqual(f.verify_rounds, 1)

    def test_garbage_verifier_fails_closed_and_downgrades_nc(self):
        f, *_ = self.run_finding(
            gen=[finding_json(cat="possible_non_conformance", conf="high")],
            ver=["not json at all"],
            retrieval=[[chunk("c1")]],
        )
        self.assertEqual(f.verifier_verdict, "unsupported")
        self.assertEqual(f.category, "observation")
        self.assertEqual(f.confidence, "low")

    def test_unknown_verdict_fails_closed(self):
        v = verifier.parse_verdict(json.dumps({"verdict": "approved!!"}))
        self.assertEqual((v.verdict, v.valid), ("unsupported", False))

    def test_verifier_down_is_flagged_not_fatal(self):
        f, *_ = self.run_finding(
            gen=[finding_json(cat="possible_non_conformance", conf="high")],
            ver=[RuntimeError("ollama down")],
            retrieval=[[chunk("c1")]],
        )
        self.assertEqual(f.verifier_verdict, "unavailable")
        self.assertEqual(f.category, "observation")
        flags = validate_finding(f).flags
        self.assertTrue(any(x.startswith("VERIFIER UNAVAILABLE") for x in flags))

    def test_generator_down_degrades_one_observation(self):
        f, *_ = self.run_finding(
            gen=[RuntimeError("ollama down")], ver=[], retrieval=[[chunk("c1")]],
        )
        self.assertEqual((f.category, f.confidence), ("observation", "low"))
        self.assertIn("Generation failed", f.detail)

    def test_retrieval_unavailable_degrades(self):
        f, *_ = self.run_finding(
            gen=[], ver=[], retrieval=[rclient.RetrievalUnavailable("down")],
        )
        self.assertEqual(f.confidence, "low")
        self.assertIn("Retrieval unavailable", f.detail)

    def test_verifier_cannot_escalate(self):
        f, *_ = self.run_finding(
            gen=[finding_json(cat="observation")],
            ver=[verdict_json("supported", rec="possible_non_conformance")],
            retrieval=[[chunk("c1")]],
        )
        self.assertEqual(f.category, "observation")
        flags = validate_finding(f).flags
        self.assertTrue(any("MORE SEVERE" in x for x in flags))


class CitationCheck(unittest.TestCase):
    def make(self, **kw):
        base = dict(observation_text="o", category="observation", summary="s", detail="d",
                    cited_chunk_ids=[], confidence="medium", retrieved_chunk_ids=["c1"])
        base.update(kw)
        return gr.Finding(**base)

    def test_no_citation_is_not_verified(self):
        self.assertFalse(validate_finding(self.make()).citations_verified)

    def test_real_citation_is_verified(self):
        v = validate_finding(self.make(detail="per [c1] ...", cited_chunk_ids=["c1"]))
        self.assertTrue(v.citations_verified)

    def test_high_confidence_uncited_flagged(self):
        flags = validate_finding(self.make(confidence="high")).flags
        self.assertTrue(any(f.startswith("HIGH CONFIDENCE") for f in flags))

    def test_invalid_category_normalised(self):
        v = validate_finding(self.make(category="critical!!"))
        self.assertEqual(v.finding.category, "observation")

    def test_invented_bracket_id_flagged(self):
        v = validate_finding(self.make(detail="per [SOP-999_revA_s1_p0]"))
        self.assertFalse(v.citations_verified)
        self.assertTrue(any("HALLUCINATED" in f for f in v.flags))


class RetrievalClientAndService(unittest.TestCase):
    def setUp(self):
        rclient.breaker.record_success()
        self._sleep = mock.patch.object(rclient, "_sleep", lambda s: None)
        self._sleep.start()

    def tearDown(self):
        self._sleep.stop()
        rclient.breaker.record_success()

    def test_breaker_opens_after_threshold(self):
        with mock.patch.object(rclient, "RETRIEVAL_URL", "http://127.0.0.1:9"):  # nothing listens
            for _ in range(rclient.BREAKER_FAILURE_THRESHOLD):
                with self.assertRaises(rclient.RetrievalUnavailable):
                    rclient.retrieve_remote("q")
            self.assertTrue(rclient.breaker.is_open)
            with mock.patch.object(rclient.requests, "post") as post:
                with self.assertRaisesRegex(rclient.RetrievalUnavailable, "circuit breaker open"):
                    rclient.retrieve_remote("q")
                post.assert_not_called()      # failed fast, no network

    def test_breaker_half_open_after_cooldown(self):
        t = [0.0]
        b = rclient.CircuitBreaker(2, 10, clock=lambda: t[0])
        b.record_failure(); b.record_failure()
        self.assertTrue(b.is_open)
        t[0] = 11
        self.assertFalse(b.is_open)

    def test_service_round_trip_and_bad_requests(self):
        fake = [chunk("c1", "hello"), chunk("c2", "world")]
        with mock.patch.object(rservice, "_retrieve", return_value=fake) as r:
            server = rservice.make_server("127.0.0.1", 0)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{port}"
                with mock.patch.object(rclient, "RETRIEVAL_URL", url):
                    got = rclient.retrieve_remote("esd strap", top_k=2)
                    self.assertEqual([c.chunk_id for c in got], ["c1", "c2"])
                    r.assert_called_with("esd strap", 2)
                    self.assertTrue(rclient.service_healthy())
                    # permanent errors: 4xx, not retried, breaker untouched
                    bad = requests.post(f"{url}/retrieve", json={"query": ""})
                    self.assertEqual(bad.status_code, 400)
                    bad = requests.post(f"{url}/retrieve", data="{not json")
                    self.assertEqual(bad.status_code, 400)
                    self.assertEqual(requests.get(f"{url}/nope").status_code, 404)
                    with self.assertRaises(rclient.RetrievalUnavailable):
                        rclient.retrieve_remote("   ")
                    self.assertEqual(rclient.breaker.failures, 0)
                # service-side exception -> 500 -> retried -> breaker counts one failure
                with mock.patch.object(rclient, "RETRIEVAL_URL", url), \
                     mock.patch.object(rservice, "_retrieve", side_effect=RuntimeError("chroma gone")):
                    with self.assertRaises(rclient.RetrievalUnavailable):
                        rclient.retrieve_remote("q")
                    self.assertEqual(rclient.breaker.failures, 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_malformed_chunk_is_permanent_error(self):
        resp = mock.Mock(status_code=200)
        resp.json.return_value = {"chunks": [{"chunk_id": "c1"}]}
        with mock.patch.object(rclient.requests, "post", return_value=resp) as post:
            with self.assertRaisesRegex(rclient.RetrievalUnavailable, "malformed"):
                rclient.retrieve_remote("q")
            self.assertEqual(post.call_count, 1)   # not retried


if __name__ == "__main__":
    unittest.main()

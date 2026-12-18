import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dashboard import poll_delay, read_tail, sample, slot_metrics, summary


class DashboardTest(unittest.TestCase):
    @patch("dashboard.gpu", return_value={})
    @patch("dashboard.linux", return_value={})
    @patch("dashboard.urllib.request.urlopen", side_effect=TimeoutError)
    def test_snapshot_timeout(self, get, linux, gpu):
        row = sample(None, 12345, 0)
        self.assertIsNone(row["slots"])
        delay = poll_delay(row["slots"], 0)
        self.assertEqual(delay, 4)
        self.assertEqual(poll_delay(None, delay), 8)
        self.assertEqual(poll_delay(None, 16), 30)
        self.assertEqual(poll_delay([{"id": 0}], 30), 0)
        skipped = sample(row, 12345, 0, poll_slots=False)
        self.assertIsNone(skipped["slots"])
        get.assert_called_once_with("http://127.0.0.1:12345/telemetry/slots", timeout=1)
        self.assertEqual(linux.call_count, 2)

    def test_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            self.assertEqual(read_tail(path, 50), [])
            path.write_text('broken\n{"schema":1}\n{"schema":')
            self.assertEqual(read_tail(path, 50), [{"schema": 1}])

    def test_summary(self):
        self.assertIsNone(summary([])["ttft"])
        counters = dict(hits=3, misses=1, direct_read_bytes=500, upload_bytes=600, cpu_misses=0, copied_experts=1)
        r = dict(stop="tokens", ttft_ms=30, total_ms=70, cached=10, processed=20, generated=5,
                 decode_ms=40, prefill_ms=20, slots=1, moe=True, prefill=counters, decode=counters)
        s = summary([r, dict(r, ttft_ms=100, generated=3, decode_ms=80), dict(r, stop="interrupted")])
        self.assertEqual((s["ttft"], s["p95"], s["discarded"]), (30, 100, 1))
        self.assertEqual(s["decode"], 50)
        self.assertEqual(s["moe"]["decode"]["hits"], 6)
        self.assertIsNone(summary([dict(r, slots=2)])["moe"])
        self.assertIsNone(summary([dict(r, generated=1)])["decode"])

    def test_sample_privacy_and_boundaries(self):
        slot = dict(id=1, id_task=7, is_processing=True, n_ctx=128, prompt="secret",
                    next_token=[dict(n_decoded=3, text="secret")])
        old = slot_metrics(slot, [], 0)
        self.assertNotIn("secret", json.dumps(old))
        slot["next_token"][0]["n_decoded"] += 10
        self.assertEqual(slot_metrics(slot, [old], 2)["tps"], 5)
        self.assertNotIn("tps", slot_metrics(dict(slot, id_task=8), [old], 2))


if __name__ == "__main__":
    unittest.main()

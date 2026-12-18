import json
import os
from pathlib import Path
import tempfile
import unittest

from dashboard import save_incident
from memory_trace import cache_metrics, pressure, rates, trace


class MemoryTest(unittest.TestCase):
    def test_proc(self):
        with tempfile.TemporaryDirectory() as folder:
            proc = Path(folder)
            (proc / "net").mkdir()
            (proc / "net/tcp").write_text("header\n0: 0100007F:4707 remote 0A tx tr rt uid to 456\n")
            (proc / "pressure").mkdir()
            (proc / "pressure/memory").write_text("full avg10=8.2 avg60=1.2 total=4000\n")
            for n in (123, 456):
                task = proc / str(n)
                (task / "fd").mkdir(parents=True)
                (task / "fd/7").symlink_to(f"socket:[{n}]")
                (task / "comm").write_text("llama-server\n")
                (task / "stat").write_text(f"{n} (llama-server) S " + " ".join(map(str, range(4, 23))))
                (task / "status").write_text("VmRSS: 4096 kB\nRssAnon: 2048 kB\nVmSwap: 1024 kB\n")
                (task / "cmdline").write_text("secret")
            mem = dict(MemAvailable=2**21, SwapFree=0, SwapTotal=2**20)
            row = trace(18183, mem, {}, proc)
            self.assertEqual((row["pid"], row["server_faults"], row["start"]), (456, 12, 22))
            self.assertEqual((row["rss"], row["anon"], row["server_swap"]), (4, 2, 1))
            self.assertNotIn("secret", json.dumps(row))
            self.assertEqual(pressure(row), "pressure")
            self.assertNotIn("pid", trace(18184, mem, {}, proc))
            self.assertNotIn("server_reads", row)

    def test_rates(self):
        prev = dict(pid=9, start=10, server_reads=0, server_faults=100, pswpin=12, pswpout=0, oom_kill=1)
        row = dict(prev, server_reads=2**21, server_faults=108, pswpin=1, pswpout=512)
        restarted = dict(row, start=20)
        rates(row, prev, 2)
        self.assertEqual((row["server_read_mib_s"], row["server_faults_s"]), (1, 4))
        self.assertEqual(row["swap_out"], os.sysconf("SC_PAGE_SIZE") / 4096)
        self.assertNotIn("swap_in", row)
        rates(restarted, prev, 2)
        self.assertNotIn("server_faults_s", restarted)
        rates(restarted, dict(prev, oom_kill=0), 60)
        self.assertEqual(pressure(restarted), "oom")

    def test_incident(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.jsonl"
            normal = dict(available=2000, swap_free=0)
            self.assertEqual(pressure(normal), "normal")
            level = pressure(dict(normal, available=300))
            self.assertEqual(level, "critical")
            history = [dict(ts=i) for i in range(100)]
            for n, kind in enumerate((level, level, "oom", level)):
                history.append(dict(ts=100+n, pressure=kind))
                save_incident(path, history)
                record = json.loads(path.with_suffix("." + kind + ".json").read_text())
                self.assertEqual(len(record["samples"]), 61)
                self.assertEqual(record["ts"], [100, 100, 102, 103][n])
            self.assertEqual(json.loads(path.with_suffix(".oom.json").read_text())["ts"], 102)

    def test_cache_metrics(self):
        self.assertEqual(cache_metrics({}), {})
        data = dict(states=2, checkpoints=3, cache_mib=8192, state_bytes=2**21, checkpoint_bytes=2**20)
        row = cache_metrics(dict(memory_telemetry=data))
        self.assertEqual((row["state_mib"], row["checkpoint_mib"]), (2, 1))


if __name__ == "__main__":
    unittest.main()

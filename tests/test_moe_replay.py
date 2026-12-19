import csv
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/moe-cache-replay.py"
replay = runpy.run_path(str(SCRIPT))
MIB = 1 << 20


def example(records):
    # One layer with four 1 MiB experts. The bank reserves one extra slot.
    header = struct.pack("<4s3I4I2d3QIQ", b"MCT1", 1, 1, 1, 0, 4, 1, 0,
                         1., 1., 4*MIB, 4*MIB, 1, 1, MIB)
    return header + b"".join(struct.pack("<3i" + "i"*len(ids), 0, 1, len(ids), *ids)
                             for ids in records)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.mct"
        self.path.write_bytes(example([[0], [1], [0], [2], [0]]))

    def test_cli(self):
        output = subprocess.check_output([sys.executable, SCRIPT, self.path, "--mib", "3", "5",
                                          "--half-life", "128"], text=True)
        rows = list(csv.DictReader(output.splitlines()))
        self.assertEqual([r["misses"] for r in rows[:2]], ["4", "3"])
        self.assertEqual([r["upload_mib"] for r in rows[3:]], ["3.0"] * 3)

    def test_reference(self):
        tune = replay["tune"]
        trace = tune["read_trace"](self.path)
        per_token, _ = tune["replay"](trace, 3, 0, 0)
        row = replay["simulate"](replay["load"](self.path), 3, "crf128")
        self.assertEqual(row["upload_mib"], per_token * 1024 * 5)

    def test_selected_are_protected_and_duplicates_count_once(self):
        self.path.write_bytes(example([[0], [1], [2, 0], [0], [0, 0]]))
        for policy in ("lru", "fifo", "crf128"):
            row = replay["simulate"](replay["load"](self.path), 3, policy)
            self.assertEqual((row["lookups"], row["misses"]), (6, 3))
            row = replay["simulate"](replay["load"](self.path), 1, policy)
            self.assertEqual((row["bypassed"], row["misses"]), (5, 6))

    def test_invalid(self):
        for data in (example([]), example([[-1]]), example([[4]]), example([[1]])[:-1]):
            self.path.write_bytes(data)
            with self.assertRaises((ValueError, struct.error)):
                replay["load"](self.path)


if __name__ == "__main__":
    unittest.main()

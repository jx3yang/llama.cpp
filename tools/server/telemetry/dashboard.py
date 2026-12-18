"""Loopback-only llama.cpp telemetry viewer. Python 3.10+, no extra packages."""
import argparse
import collections
import http.server
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

import memory_trace


def read_tail(path, count, limit=2**20):
    rows = []
    try:
        with path.open("rb") as f:
            offset = max(0, f.seek(0, 2) - limit)
            f.seek(offset)
            if offset:
                f.readline()
            for line in f.readlines()[-count:]:
                if line.endswith(b"\n"):
                    try:
                        row = json.loads(line)
                        if isinstance(row, dict) and row.get("schema") == 1:
                            rows.append(row)
                    except ValueError:
                        continue
    except FileNotFoundError:
        pass
    return rows


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1] if values else None


def summary(rows):
    ok = [r for r in rows if r["stop"] != "interrupted" and r["ttft_ms"] is not None]
    ttft = [r["ttft_ms"] for r in ok]
    latency = [r["total_ms"] for r in ok]
    cached = sum(r["cached"] for r in ok)
    processed = sum(r["processed"] for r in ok)
    decode_ms = sum(r["decode_ms"] for r in ok)
    prefill_ms = sum(r["prefill_ms"] for r in ok)
    steps = sum(max(0, r["generated"] - 1) for r in ok)
    # A shared context's counters cannot be attributed to overlapping requests.
    serial = [r for r in ok if r["slots"] == 1 and r["moe"]]
    phases = {p: {key: sum(r[p][key] for r in serial) for key in
                  ("hits", "misses", "direct_read_bytes", "upload_bytes", "cpu_misses", "copied_experts")}
              for p in ("prefill", "decode")}
    return dict(count=len(ok), ttft=percentile(ttft, .5), p95=percentile(ttft, .95),
                latency=percentile(latency, .95), cached=cached, processed=processed,
                decode=1000 * steps / decode_ms if steps and decode_ms else None,
                prefill=1000 * processed / prefill_ms if processed and prefill_ms else None,
                moe=phases if serial else None, discarded=len(rows) - len(ok))


def gpu(index):
    fields = "utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-i", str(index), "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return {}
    result = {}
    for key, raw in zip(("gpu", "bus", "vram", "capacity", "watts", "temp", "clock"), output.split(",")):
        try:
            result[key] = float(raw)
        except ValueError:
            pass
    return result


def linux(port):
    memory = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    vm = {k: int(v) for k, v in map(str.split, Path("/proc/vmstat").read_text().splitlines())}
    return dict(**memory_trace.trace(port, memory, vm), ram=(memory["MemTotal"] - memory["MemAvailable"]) / 1024,
                ram_total=memory["MemTotal"] / 1024, swap=(memory["SwapTotal"] - memory["SwapFree"]) / 1024,
                ticks=sum(cpu), idle=cpu[3]+cpu[4], faults=vm["pgmajfault"], reads=vm["pgpgin"])


def slot_metrics(slot, previous, elapsed):
    tokens = slot.get("next_token") or [{}]
    item = dict(id=slot["id"], task=slot.get("id_task"), busy=slot["is_processing"],
                context=slot["n_ctx"], used=slot.get("n_prompt_tokens", 0),
                cached=slot.get("n_prompt_tokens_cache", 0), processed=slot.get("n_prompt_tokens_processed", 0),
                generated=tokens[0].get("n_decoded", 0))
    if item["busy"] and 0 < elapsed < 15:
        for old in previous:
            if old["id"] == item["id"] and old.get("task") == item["task"] and old["busy"]:
                phase = "generated" if item["generated"] else "processed"
                if bool(item["generated"]) == bool(old["generated"]) and phase in old:
                    item["tps"] = max(0, item[phase] - old[phase]) / elapsed
    return item


def sample(previous, port, device, poll_slots=True):
    row = dict(schema=1)
    try:
        row.update(linux(port))
    except (OSError, KeyError, ValueError):
        pass
    # Avoid starting another process when the guest is close to exhaustion.
    if row.get("available", 512) >= 512:
        row.update(gpu(device))
    row["ts"] = time.time()
    if previous and "ticks" in row and "ticks" in previous:
        dt = row["ts"] - previous["ts"]
        memory_trace.rates(row, previous, dt)
        ticks = row["ticks"] - previous["ticks"]
        if 0 < dt < 30 and ticks > 0:
            row.update(cpu=100 * (1 - (row["idle"] - previous["idle"]) / ticks),
                       read_mib_s=max(0, row["reads"] - previous["reads"]) / dt / 1024,
                       major_faults_s=max(0, row["faults"] - previous["faults"]) / dt)
    row["pressure"] = memory_trace.pressure(row)
    if not poll_slots:
        row["slots"] = None
        return row
    try:
        # /slots posts a high-priority inference task. Never use it for monitoring.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/telemetry/slots", timeout=1) as response:
            slots = json.load(response)
        if slots:
            row.update(memory_trace.cache_metrics(slots[0]))
        last = previous or {}
        row["slots"] = [slot_metrics(s, last.get("slots") or [], row["ts"] - last.get("ts", 0))
                        for s in slots]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        row["slots"] = None
    return row


def poll_delay(slots, previous_delay):
    return 0 if slots is not None else min(30, max(4, previous_delay * 2))


def save_incident(path, history):
    # Keep the last OOM separately so a later low-memory warning cannot replace it.
    row = history[-1]
    level = row.get("pressure")
    if level not in ("critical", "oom", "pressure"):
        return
    if level != "oom" and len(history) > 1 and history[-2].get("pressure") == level:
        return
    target = path.with_suffix("." + level + ".json")
    temp = target.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(dict(event=level, ts=row["ts"], samples=list(history)[-61:]), f)
    temp.replace(target)


def report(level, path, samples):
    if not samples:
        print("No samples in", path)
        return
    print(level, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(samples[-1]["ts"])), path)
    print("Memory in MiB, swap in/out in MiB/s, full stalls in %, active slot throughput in tokens/s")
    print("  time       avail   swapFree     RSS    anon    file  states   ckpts   stall      in     out     t/s")
    for row in samples:
        values = [row.get(k) for k in ("available", "swap_free", "rss", "anon", "file", "state_mib",
                                       "checkpoint_mib", "psi_full", "swap_in", "swap_out")]
        values.append(next((s.get("tps") for s in row.get("slots") or [] if s["busy"]), None))
        print(" ", time.strftime("%H:%M:%S", time.localtime(row["ts"])),
              " ".join(f"{v:7.1f}" if v is not None else "      -" for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path(os.getenv("LLAMA_TELEMETRY_FILE", "requests.jsonl")))
    parser.add_argument("--port", type=int, default=18184)
    parser.add_argument("--server-port", type=int, default=int(os.getenv("PORT", "18183")))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--memory-report", action="store_true", help="Summarize recent memory incidents offline")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(summary(read_tail(args.file, 500)), indent=2))
        return
    if args.memory_report:
        for level in ("pressure", "critical", "oom"):
            path = args.file.with_suffix("." + level + ".json")
            if path.exists():
                report(level, path, json.loads(path.read_text())["samples"])
        path = args.file.with_suffix(".system.jsonl")
        report("latest", path, read_tail(path, 10))
        return
    os.umask(0o077)
    args.file.parent.mkdir(parents=True, exist_ok=True)
    system = args.file.with_suffix(".system.jsonl")
    samples = collections.deque(read_tail(system, 300), maxlen=300)
    html = Path(__file__).with_name("index.html").read_bytes()
    lock = threading.Lock()

    def monitor():
        prev = None
        retry_at = delay = 0
        while True:
            start = time.monotonic()
            poll = start >= retry_at
            row = sample(prev, args.server_port, args.gpu, poll_slots=poll)
            if poll:
                delay = poll_delay(row["slots"], delay)
                retry_at = start + delay
            prev = row
            with lock:
                samples.append(row)
            try:
                if system.exists() and system.stat().st_size >= 8 * 1024**2:
                    system.replace(system.with_suffix(".old"))
                with system.open("a") as f:
                    print(json.dumps(row), file=f)
                save_incident(args.file, samples)
            except OSError as err:
                print("Cannot save system samples", err, flush=True)
            time.sleep(max(.1, 2 - (time.monotonic() - start)))

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"):
                return self.send_error(403)
            if self.path == "/":
                data, mime = html, "text/html; charset=utf-8"
            elif self.path in ("/api/50", "/api/100", "/api/500"):
                rows = read_tail(args.file, int(self.path.split("/")[-1]))
                with lock:
                    history = list(samples)
                data = json.dumps(dict(summary=summary(rows), requests=rows, samples=history)).encode()
                mime = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=monitor, daemon=True).start()
    print(f"Dashboard http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

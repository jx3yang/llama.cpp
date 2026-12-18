"""Low-overhead Linux counters. Never read process arguments or memory contents."""
import os
from pathlib import Path

PROC = Path("/proc")


def listener(port, proc=PROC):
    """Match the loopback listener by socket inode, even with multiple servers."""
    sockets = set()
    for table, address in (("tcp", "0100007F"), ("tcp6", "0000000000000000FFFF00000100007F")):
        try:
            with (proc / "net" / table).open() as f:
                next(f, None)
                for line in f:
                    fields = line.split()
                    if len(fields) < 10 or fields[3] != "0A":
                        continue
                    ip, number = fields[1].split(":")
                    if int(number, 16) == port and ip in (address, "0" * len(address)):
                        sockets.add("socket:[" + fields[9] + "]")
        except (OSError, ValueError):
            continue
    if not sockets:
        return None
    for path in proc.iterdir():
        if not path.name.isdecimal():
            continue
        try:
            if (path / "comm").read_text().strip() != "llama-server":
                continue
            for fd in (path / "fd").iterdir():
                try:
                    if os.readlink(fd) in sockets:
                        return path
                except OSError:
                    continue
        except (OSError, UnicodeError):
            continue
    return None


def process(path):
    # /proc/PID/stat comm may contain spaces and parentheses.
    stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
    result = dict(pid=int(path.name), start=int(stat[19]), server_faults=int(stat[9]))
    keys = {"VmRSS": "rss", "RssAnon": "anon", "RssFile": "file", "RssShmem": "shared",
            "VmSwap": "server_swap", "VmLck": "locked", "VmPin": "pinned", "VmHWM": "peak"}
    for line in (path / "status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            result[keys[key]] = int(value.split()[0]) / 1024
    try:
        with (path / "io").open() as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    result["server_reads"] = int(line.split()[1])
    except OSError:
        pass
    return result


def trace(port, mem, vm, proc=PROC):
    row = dict(available=mem["MemAvailable"] / 1024, swap_free=mem["SwapFree"] / 1024,
               swap_total=mem["SwapTotal"] / 1024)
    for key, field in (("AnonPages", "host_anon"), ("Cached", "cached_pages"),
                       ("Shmem", "shmem"), ("SUnreclaim", "kernel_slab"), ("Unevictable", "unevictable")):
        if key in mem:
            row[field] = mem[key] / 1024
    for key in ("pswpin", "pswpout", "oom_kill", "workingset_refault_file", "pgscan_direct"):
        if key in vm:
            row[key] = vm[key]
    try:
        for line in (proc / "pressure/memory").read_text().splitlines():
            kind, *values = line.split()
            if kind in ("some", "full"):
                row["psi_" + kind] = float(dict(v.split("=") for v in values)["avg10"])
    except (OSError, KeyError, ValueError):
        pass
    try:
        path = listener(port, proc)
        if path:
            row.update(process(path))
    except (OSError, ValueError, IndexError):
        pass
    return row


def rates(row, prev, dt):
    if "oom_kill" in row and "oom_kill" in prev and row["oom_kill"] > prev["oom_kill"]:
        row["new_kills"] = row["oom_kill"] - prev["oom_kill"]
    if not 0 < dt < 30:
        return
    page = os.sysconf("SC_PAGE_SIZE") / 2**20
    fields = [("pswpin", "swap_in", page), ("pswpout", "swap_out", page),
              ("workingset_refault_file", "refaults_s", 1), ("pgscan_direct", "scanned_s", 1)]
    if row.get("pid") and (row["pid"], row["start"]) == (prev.get("pid"), prev.get("start")):
        fields += [("server_faults", "server_faults_s", 1), ("server_reads", "server_read_mib_s", 2**-20)]
    for key, name, scale in fields:
        if key in row and key in prev and row[key] >= prev[key]:
            row[name] = round((row[key] - prev[key]) * scale / dt, 2)


def cache_metrics(slot):
    cache = slot.get("memory_telemetry") or {}
    if not cache:
        return {}
    return dict(state_mib=cache["state_bytes"] / 2**20, checkpoint_mib=cache["checkpoint_bytes"] / 2**20,
                states=cache["states"], checkpoints=cache["checkpoints"], cache_mib=cache["cache_mib"])


def pressure(row):
    if row.get("new_kills"):
        return "oom"
    if "available" not in row:
        return None
    if row["available"] < 512 and row["swap_free"] < 256:
        return "critical"
    if row["available"] < 1024 or row.get("psi_full", 0) >= 5:
        return "pressure"
    return "normal"

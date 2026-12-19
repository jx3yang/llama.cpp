"""Compare expert replacement policies on a saved routing trace. No server or model required."""
import argparse
import csv
from collections import OrderedDict
import math
from pathlib import Path
import runpy
import struct
import sys

# Use the tuner's MCT1 parser, bank sizing and reference CRF without running its calibration CLI.
tune = runpy.run_path(str(Path(__file__).with_name("moe-cache-tune.py")))
MIB = 1 << 20


class OrderedCache:
    def __init__(self, capacity, policy):
        self.entries = OrderedDict()
        self.capacity = capacity
        self.policy = policy

    def lookup(self, layer, ids, width):
        # Protect all experts selected in this lookup until every miss has a slot.
        keys = {(layer, e): None for e in ids}
        misses = []
        for key in keys:
            if key not in self.entries:
                misses.append(key)
            elif self.policy == "lru":
                self.entries.move_to_end(key)
        remove = max(0, len(self.entries) + len(misses) - self.capacity)
        if remove:
            victims = []
            for key in self.entries:
                if key not in keys:
                    victims.append(key)
                    if len(victims) == remove:
                        break
            for key in victims:
                del self.entries[key]
        self.entries.update(dict.fromkeys(sorted(misses)))
        return len(misses)


class ReferenceCache(tune["ClassLRU"]):
    def lookup(self, layer, ids, width):
        return self.plan(layer, ids, width, 0, lambda _: 0)[0]


def load(path):
    if path.stat().st_size > 4*MIB:
        raise ValueError("expected a bounded route file (up to 4 MiB)")
    layers, width, groups, records = tune["read_trace"](path)
    if not records or not 0 < width <= 65536 or not 0 < layers <= 65536:
        raise ValueError("empty trace or invalid dimensions")
    by_layer = {}
    total = 0
    for g in groups:
        total += len(g.layers)*g.n_expert
        if (not g.layers or not g.n_expert or total > 2_000_000 or not g.alignment
                or not g.nb2 or not min(g.nb2) or not 0 < g.host_bytes <= g.dev_host_bytes
                or not 0 < g.split <= g.split_sum or not math.isfinite(g.split_sum)):
            raise ValueError("invalid or unsupported cache group")
        for layer in g.layers:
            if layer >= layers or layer in by_layer:
                raise ValueError("invalid layer mapping")
            by_layer[layer] = g
    for layer, used, ids in records:
        if (layer not in by_layer or not 0 < used <= width or not ids or len(ids) % used
                or min(ids) < 0 or max(ids) >= by_layer[layer].n_expert):
            raise ValueError("invalid route record")
    return width, groups, records


def simulate(trace, mib, policy):
    width, groups, records = trace
    mapping = {}
    for g in groups:
        slots = tune["n_slots_of"](g, mib, 0, width)
        if policy.startswith("crf"):
            cache = ReferenceCache(g.layers, g.n_expert, slots)
            cache.CRF_HALF_LIFE = int(policy[3:])
        else:
            cache = OrderedCache(slots, policy)
        for layer in g.layers:
            mapping[layer] = (g, slots, cache)

    lookups = misses = payload = bypassed = 0
    for layer, used, ids in records:
        group, slots, cache = mapping[layer]
        distinct = len(set(ids))
        lookups += distinct
        if len(ids) // used > tune["MAX_BATCH"] or min(len(ids), group.n_expert) > slots:
            # Charge all uploads for a batch too large for this candidate, without altering cache state.
            count = distinct
            bypassed += 1
        else:
            count = cache.lookup(layer, ids, used)
        misses += count
        payload += count * group.expert_bytes
    return dict(mib=mib, policy=policy, records=len(records), bypassed=bypassed,
                lookups=lookups, misses=misses, hit_pct=round(100*(lookups-misses)/lookups, 3),
                upload_mib=round(payload/MIB, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--mib", nargs="+", type=int, default=[1136, 2264],
                        help="effective GPU cache sizes in MiB")
    parser.add_argument("--half-life", nargs="+", type=int, default=[32, 128, 512],
                        help="CRF half-lives in tokens, compared with FIFO and LRU")
    args = parser.parse_args()
    if min(args.mib + args.half_life) <= 0 or max(args.mib + args.half_life) > 2**31:
        parser.error("expected positive budgets and half-lives up to 2^31")
    try:
        trace = load(args.trace)
        policies = ["fifo", "lru"] + [f"crf{n}" for n in args.half_life]
        writer = None
        for mib in args.mib:
            for policy in policies:
                row = simulate(trace, mib, policy)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    except (OSError, struct.error, ValueError, OverflowError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

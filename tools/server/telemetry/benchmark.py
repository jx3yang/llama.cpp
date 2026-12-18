"""Compare uncached and repeated prompts against an idle local llama-server."""
import argparse
import json
import os
import statistics
import time
import urllib.request


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--port", type=int, default=int(os.getenv("PORT", "18183")))
    arg.add_argument("--pairs", type=int, default=3)
    arg.add_argument("--lines", type=int, default=64)
    arg.add_argument("--tokens", type=int, default=48)
    args = arg.parse_args()
    if min(args.pairs, args.lines, args.tokens) < 1:
        arg.error("Pair, line and token counts must be positive")
    url = f"http://127.0.0.1:{args.port}"
    with urllib.request.urlopen(url + "/slots", timeout=5) as response:
        slots = json.load(response)
    if len(slots) != 1 or slots[0]["is_processing"]:
        raise SystemExit("Benchmark requires one idle slot. Finish the active request first.")

    rows = []
    for i in range(args.pairs):
        prompt = f"# Example {i}\n" + "".join(f"v{j} = {j} + 1\n" for j in range(args.lines))
        for reuse in (False, True):
            payload = dict(prompt=prompt, cache_prompt=reuse, temperature=0, seed=42,
                           n_predict=args.tokens, ignore_eos=True)
            request = urllib.request.Request(url + "/completion", json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
            start = time.monotonic()
            with urllib.request.urlopen(request, timeout=900) as response:
                result = json.load(response)
            t = result["timings"]
            row = dict(pair=i, reuse=reuse, wall_ms=round((time.monotonic() - start)*1000, 2),
                       cached=t.get("cache_n", result.get("tokens_cached")), processed=t["prompt_n"],
                       generated=t["predicted_n"], prefill_ms=t["prompt_ms"], decode_tps=t["predicted_per_second"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    for reuse in (False, True):
        subset = [r for r in rows if r["reuse"] == reuse]
        print(json.dumps(dict(reuse=reuse, **{"median_" + k: statistics.median(r[k] for r in subset)
                                             for k in ("wall_ms", "prefill_ms", "decode_tps")})))


if __name__ == "__main__":
    main()

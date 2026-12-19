# Local inference monitor

Start a server with a private, writable file for completed requests. Use a distinct file per model and configuration when comparing runs.

```bash
mkdir -p ~/.local/state/llama
export LLAMA_TELEMETRY_FILE="$HOME/.local/state/llama/requests.jsonl"
umask 077
build/bin/llama-server -m model.gguf -np 1 --port 18183
```

From the same checkout in a second shell, start the monitor and open http://127.0.0.1:18184. Python 3.10+ is sufficient. Linux /proc and NVIDIA nvidia-smi provide optional hardware metrics.

```bash
python3 tools/server/telemetry/dashboard.py --file ~/.local/state/llama/requests.jsonl
```

Use --gpu to select a physical NVIDIA device index, --server-port for the inference endpoint, and --port for the dashboard. The dashboard reads /telemetry/slots, a numeric snapshot published by the inference thread up to four times a second and on idle transitions. Reading it does not enqueue work or wake a sleeping model. During a long decode step the snapshot can lag. After failed polls the dashboard retries after 4, 8, 16 and then 30 seconds while continuing system measurements. Older servers without this route still support hardware monitoring and file-based request history. Rebuild and restart the fork for live slots. Missing counters appear as dashes. Pause freezes the display while sampling continues. Closing the browser does not stop the collector. Stop it with Ctrl+C.

## What gets measured

* The server appends a schema 1 JSON line when a completion slot is released. A queued request cancelled before slot assignment is absent. Tool calls and separate agent turns each count as requests. Neither process records text, tool arguments or file names in these records. Ordinary server logs are separate.
* Queue time covers enqueue through slot assignment, including scheduling work. TTFT ends when the first token is sampled. Total time ends at slot release. Both start at enqueue. HTTP parsing, tokenization before enqueue, transport and client rendering are outside these intervals. An interrupted task or one with no first token is excluded from latency and throughput aggregates. Percentiles use nearest rank.
* Prefill throughput divides evaluated prompt tokens by prefill time. Decode throughput excludes each first token. Prompt reuse compares cached tokens to cached plus processed tokens. Query patterns describe token lengths and stop reasons, without classifying prompt content.
* MoE counters are host-observed context deltas, split at the first token. In-graph updates can lag until the next normal device refresh. No extra GPU synchronization is requested. Hits and misses cover cache lookups, not every expert in a large batch. Upload bytes count cache fills. Direct read bytes count MoE direct I/O traffic, not mmap page faults. The dashboard excludes overlapping-capable contexts from these aggregates because concurrent requests share counters.
* System samples are taken about every two seconds. Host reads use Linux pgpgin in KiB. CPU, RAM, swap, major faults and GPU counters include other processes. GPU memory activity is the fraction of time device memory was read or written. Slot throughput uses differences between consecutive samples of the same task and phase. A cache miss alone does not establish a hardware bottleneck.

## Compare runs

Use an idle, single-slot server. This test replaces the current cached prompt and consumes inference time. Use the same prompt length, context, device, and generation limit for each run. Run a warmup pair separately. Compare repeated trials and include a representative coding task before drawing conclusions.

```bash
python3 tools/server/telemetry/benchmark.py --pairs 1
python3 tools/server/telemetry/benchmark.py --pairs 5 --lines 64 --tokens 48
python3 tools/server/telemetry/dashboard.py --file ~/.local/state/llama/requests.jsonl --summary
python3 -B -m unittest discover -s tools/server/telemetry
```

The benchmark alternates cache-disabled and repeated prompts. Check the reported cached counts. The test does not flush the OS page cache or expert cache. Compare time to first token against prompt reuse, and decode speed against expert misses, transfer volume and GPU activity.

## Retention

The dashboard serves loopback HTTP without authentication. System history uses a sibling .system.jsonl file and one rotated .old file of about 8 MiB each. The in-memory history holds 300 samples. Request logs grow until you move or delete them. The server reopens the file for each record. The viewer and summary read up to the last 500 records within the last MiB. Export downloads the selected request window and recent system samples. Keep logs and exports private since timings and sizes can reveal activity patterns.

## Investigating WSL2 memory pressure

Start the dashboard alongside the server in the same Linux environment. The dashboard samples even when a request never finishes. With the rebuilt server and LLAMA_TELEMETRY_FILE set, the first slot returned by /telemetry/slots and /slots includes a global memory_telemetry object. Its saved state and checkpoint byte counts measure payload sizes. Checkpoints shared by slots and saved states count once. The prompt cache limit is a budget, and a value of -1 means unlimited. These numbers exclude model weights, allocator overhead, workspace and the active KV cache. They can overlap resident and swapped memory.

The collector matches the listening socket to llama-server under /proc. Permissions, isolated PID namespaces or a nonstandard binary name can leave process fields blank. Linux totals cover the guest, including other tasks. No process arguments, prompts or mapped filenames are recorded.

* Compare RSS and its anonymous, file-backed and shared components with saved states and checkpoints. Growth in anonymous RAM alongside growing cache payloads suggests testing a smaller --cache-ram budget. Anonymous memory has other sources, so repeat the workload before attributing growth.
* Compare swap traffic, file refaults, direct reclaim scans and major faults with tokens per second. PSI some and full measure the percentage of the last ten seconds with at least one or all non-idle tasks stalled on memory. A full swap device alone does not imply active paging.
* Process read bytes include storage reads outside the expert cache. Compare them with request-level direct reads. Missing GPU samples below 512 MiB available are intentional to avoid launching nvidia-smi under severe pressure.

The dashboard saves up to 61 samples (roughly two minutes) on entry to each alert level. Each file replaces the previous event of the same kind.

| File beside requests.jsonl | Trigger |
| --- | --- |
| requests.pressure.json | Below 1024 MiB available or full memory stalls at least 5% |
| requests.critical.json | Below 512 MiB available and below 256 MiB swap free |
| requests.oom.json | Linux oom_kill counter increased between samples |

Thresholds are diagnostics. Short spikes can fall between samples, and OOM recording requires the monitor to survive. The counter covers all victims in the guest. Check the kernel log for which process was killed. The offline report shows saved events followed by the last ten system samples.

```bash
python3 tools/server/telemetry/dashboard.py --file ~/.local/state/llama/requests.jsonl --memory-report
journalctl -k -b -g 'Out of memory: Killed process'
```

## Reading the overview

The six tiles use the selected request window. Total tokens includes prompt tokens (including reused input) and generated tokens. The token and request charts group records by completion time into equal intervals, including empty intervals. Hover for the interval start and counts. The other four sparklines show individual timed requests in completion order, with throughput shown only when the phase produced work. Headline latencies are percentiles and throughput is weighted by time.

Hover or tap a chart to see a dated breakdown. With the keyboard, Tab to a chart and use the arrow keys to step through samples. Escape closes the tooltip. Pause freezes the display while the collector keeps recording.

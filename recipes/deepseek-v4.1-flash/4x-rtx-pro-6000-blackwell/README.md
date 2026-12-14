# DeepSeek V4.1 Flash on four RTX PRO 6000 Blackwell GPUs

**Measurement notes, December 12–13, 2026.** The strongest latency gain
came from reusing the prompt. For a repeated 128K input, median time to first
visible content fell from 2.41 seconds to 60 ms. A larger prefill block and
a CUDA connection override both failed to earn a place in the final setup.

The last three warm rounds measured **593.1 decode tokens/s** with one
stream and **1,909.5 output tokens/s in total** with eight Python requests.
The second figure includes prefill. The [six-GPU vLLM recipe](../6x-rtx-pro-6000-blackwell/README.md)
uses different weights, parallelism and fixtures. Compare variants within
each experiment.

## What ran

- A locally modified DeepSeek V4.1 Flash 1017 checkpoint based on revision
  `1bae0e1088993b9b82de08f59de5be5a34e42170`. The exact derived weights
  and compiled cores are unavailable here. This limits reproduction to the
  measurement protocol and the published data.
- [NVIDIA Hyperflare v0.7.4](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.4)
  on four 96 GB GPUs, tensor parallelism 4, CSF, BF16 MLA and NVMe-backed
  Engram. The `flare-linux-amd64.tgz` SHA-256 was
  `b43ec68a8725e850eac0d61d04bd5d400d027bf78679e0f7c3796b0aa25f9887`.
  The Debian runtime base was `trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0`.
- The retained configuration used an 8,192-token prefill block, seven
  DSpark draft tokens, adaptive verification with budget 128 and alpha 1.0,
  the `balanced` scheduler and a concurrency ceiling of 32. The largest
  measured group had eight clients. The block size controls a prefill step.
  A request can span many steps.

| Layout | PCIe links | Embedding cache | Prefix cache |
| --- | --- | ---: | --- |
| Isolated comparison | 1 × x16, 3 × x8 | 4 GiB | 1 GiB RAM |
| Serving comparison | 4 × Gen5 x16 | 16 GiB | 32 GiB RAM, 128 GiB disk |

Spot checks on the serving layout showed just 68–71 MiB free per GPU with
the memory-based KV cache limit. Measure headroom again on your own build.
The two layouts changed several variables together.

## Prefix reuse

For each stage and size, send three different synthetic documents with an
embedded lookup value. Repeat each request immediately, byte for byte.
Check the value, cached token count and time to first token (TTFT) separately.
These medians come from the restored configuration in the
[27 paired observations](benchmarks/prefix.csv).

| Input tokens | First TTFT | Repeat TTFT |
| ---: | ---: | ---: |
| 4,047–4,048 | 120.5 ms | 33.4 ms |
| 32,920 | 644.8 ms | 32.5 ms |
| 128,079–128,080 | 2,405.5 ms | 59.6 ms |

All 54 lookups passed. The first requests reused at most one token and
repeats reported a hit for every input token. Put stable instructions and
reference material first, then append the variable question. Measure partial
matches separately. The table describes complete reuse and says little about
decode speed or general long-context accuracy.

## Should the CUDA connection limit change?

We restarted the server for each configuration. The isolated sequence was
A, B, C, C, B, A. On the serving layout we measured the default, set
`CUDA_DEVICE_MAX_CONNECTIONS=32`, then removed the override. The default
means the variable was unset.

| Layout and stage | Rounds | Serial decode (tokens/s) | Eight clients (tokens/s total) | Serial TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| Isolated A · 0.7.4 default | 2 | 563.3 | 1,599.3 | 48.2 |
| Isolated B · 0.7.4 with 32 | 2 | 579.8 | 1,658.4 | 46.2 |
| Isolated C · [development build](https://github.com/NVIDIA/hyperflare-inference/commit/2b4676dafdd9d8b50c1fecf5287e5089c901dc6d) with 32 | 2 | 578.4 | 1,672.9 | 47.3 |
| Serving · baseline, warm | 3 | 615.2 | 1,870.7 | 20.8 |
| Serving · 32, warm | 3 | 586.7 | 1,891.0 | 21.3 |
| Serving · 32, repeat | 3 | 594.5 | 1,892.4 | 20.3 |
| Serving · restored, warm | 2 | 594.9 | 1,904.2 | 20.0 |
| Serving · restored, repeat | 3 | 593.1 | 1,909.5 | 20.4 |

The isolated change gained 2.9% serially and 3.7% in aggregate. After the
rollback, even the original 615.2 tokens/s failed to repeat. The final
three rounds with each setting were close enough to retain the default.

### Repeating the stream comparison

The [stream measurements](benchmarks/streams.csv) cover 30 rounds. Each
includes one excluded 96-token warmup, 15 serial streams and two groups of
eight. Set `stream=true`, request usage, disable thinking, and use a
512-token output budget. Each measured stream produced 512 tokens. The
fixtures rotate through five application ideas, each requested as a guide
with code, a Python implementation and a web page. The groups use Python.
Use fixed seeds per case, start parallel clients together, check the stream
for errors and reconcile completed requests and generated tokens with
server counters. Generated code was never executed.

- Serial rate is `1000 × sum(output_tokens − 1) / sum(decode_ms)`.
  Time runs from first visible content to stream end. TTFT is the median
  across serial requests. Serial input lengths varied by task. Repeated
  prompts retained cache hits, averaging 46.9 cached tokens on the serving
  layout. Use the [separate vLLM protocol](../../../docs/benchmarking.md)
  for exact-length, zero-hit measurements.
- Eight-client throughput is the arithmetic mean of group `wall_tok_s`.
  Each group counts 4,096 output tokens from first start to last completion.
  Group TTFT is the median across clients, cached tokens are summed and
  the serial `decode_ms` column is empty.
- Serving rounds 1–3 preceded the context checks. Rounds 4–6 were warm,
  and 7–9 were extra repeats where available. The CSV calls the 32 setting
  `tuned`. Retain the `delayed` round for diagnosis and exclude it from
  both speed comparisons. In `restored6` a Python stream took 6.65 s to
  first content, then drained in 4.75 ms despite 791 ms of GPU replay time.
  Its apparent 107,494 tokens/s measures delivery timing. The cause is unknown.

## Core export and scheduling

The [ten configurations](benchmarks/cores.csv) ran on the isolated layout
with fresh caches. Each used the same 15 serial and two parallel groups,
plus three lookups around 23,320 input tokens. The per-task guide, Python
and web columns in this earlier sweep are medians.

| Block | Alpha | Scheduler | Serial tokens/s | Eight total tokens/s | Lookup TTFT |
| ---: | ---: | --- | ---: | ---: | ---: |
| 8,192 | 1.0 | balanced | 570.3 | 1,580.5 | 473.0 ms |
| 8,192 | 0.8 | throughput | 581.1 | 1,570.9 | 475.9 ms |
| 16,384 | 1.0 | balanced | 497.6 | 1,401.3 | 472.4 ms |

The fastest serial configuration won only 8 of 15 cases and lost some
aggregate throughput. With matched scheduler and alpha, the 16K build
lost 12.8% serially and 11.3% in aggregate. The 8K build used full kernel
search (`audit`). The 16K build used `--autotune-effort off` after a tuning
attempt ran out of GPU memory. Kernel selection, build tooling and storage
also differed. This comparison cannot isolate the effect of block size.
The 16K throughput runs at alpha 0.6 and 0.8 were never measured.

## Reasoning and required tool calls

For [48 matched reasoning pairs](benchmarks/reasoning.csv), we repeated
16 short tasks three times, alternating request order with matched seeds
and a 1,536-token cap. `reasoning_effort=low` finished first in 35 pairs.
Median complete response time fell from 201.5 to 184.0 ms, total output
from 3,927 to 3,234 tokens including reasoning, and exact matches from
48 to 47. Shorter answers can explain part of the latency difference.

A successful HTTP status can precede an incomplete streamed tool call.
Assemble the argument fragments, check the selected name, validate the
arguments and require the expected finish reason. In six isolated runs,
72 simple required or named calls and 36 additional strict closed-schema
checks passed. A conflicting instruction with a named tool, an optional
field and thinking disabled failed in three of six trials. That combination
did not use strict decoding. It reproduces a symptom without establishing
the cause of earlier failures.

The [gateway comparison](benchmarks/tools.csv) rotated three policies on
18 matched cases per setting. Every result was checked without executing
a function. Times include the complete HTTP exchange.

| Median latency | Automatic policy | Explicit `strict=false` | `strict=false` and thinking off |
| --- | ---: | ---: | ---: |
| 32 connections | 235.1 ms | 89.9 ms | 117.7 ms |
| Default restored | 250.5 ms | 122.5 ms | 87.4 ms |

The gateway applied strict decoding and direct output only to eligible
required or named calls with closed schemas and simple required arguments,
respecting explicit client settings. All 108 timed calls passed. An earlier
post-restart check timed out after 25 seconds before receiving a response.
Keep cold failures separate from steady-state latency. Opting out drops
the schema constraint, so these timings alone cannot justify changing
validation policy or establish a lower failure rate.

# Mammoth-1 on one RTX PRO 6000 Blackwell GPU

**Measurement notes, December 13, 2026.** Mammoth returns decisions.
Measure latency per request and count decisions per request. For independent
questions about the same text, first try **grouping them in one request**.
For a single short choice, a server change reduced median HTTPS time from
**177.5 to 94.3 ms**. Uncertain cases took longer.

## Group independent questions

Send the [synthetic example](four-questions.json) to `POST /v1/systemone`
on a compatible server. It supplies one `state` and four named `questions`.
Read each `answers.<name>.choice`. The expected choices in order are
`billing`, `de`, `now` and `email`. To reproduce the split baseline,
keep the state constant and send each question separately in sequence.

| Input | Texts | Four separate calls | One call with four questions |
| --- | ---: | ---: | ---: |
| Short | 8 | 684.4 ms | 181.6 ms |
| Longer | 4 | 1,464.7 ms | 394.1 ms |

These [paired medians](benchmarks/grouping.csv) precede the single-question
optimization. The server shared the text prefill across questions. The
client opened a fresh HTTPS connection for each request and alternated which
method ran first. One warmup pair per length was excluded. All 48 choices
matched the intended answers in both modes. Connection reuse can change
the savings. Questions that depend on earlier answers need separate steps.

After the server change, four short texts still favored grouping at the
median (187.2 versus 380.4 ms for four accelerated calls). The first
grouped call took 1.15 s. These are the `four` rows and the first 16
measured `short` rows in [the later run](benchmarks/choices.csv).
The two experiments use different baselines. Their gains do not add.

## Single choices

The reference implementation processes the text, copies its cached state
and evaluates the question. With just one branch, the text and question
can share a forward pass. **Preserve the model's bidirectional attention
within each block and the original boundary between blocks.** Tokenizing
both parts together with an unrestricted mask would change the task.

In an [isolated GPU experiment](benchmarks/isolated.csv), removing only
the cache copy saved little. With 32 short binary choices, median internal
time fell from 136.7 to 132.4 ms. One pass took 63.3 ms. All three versions
agreed on all 52 choices, including 12 deliberately ambiguous inputs.
The one-pass probabilities moved by up to 0.6241 percentage points.
This motivated a conservative routing rule for the serving experiment.

1. Run normal validation first. Allow a single `choice` branch with 2–8
   options, `debias=1`, debugging off, and at most 2,048 rendered input
   tokens including the question. Keep other requests on the reference path.
2. Preserve the token split, attention mask, final-position readout and
   temperature calibration. Use the one-pass result when the largest
   calibrated option probability is at least 0.95. This local policy is
   independent of the API's `confidence` field.
3. Below that threshold, recompute with the reference method. On a failed
   startup comparison, non-finite result or handled accelerator exception,
   disable the optimization for the worker lifetime and use the reference
   method. An injected error on the isolated GPU verified recovery on both
   the failing request and the next one.

### HTTPS results with the routing rule

| Group | Requests | Before | After | Recomputed |
| --- | ---: | ---: | ---: | ---: |
| Short, 107–124 tokens | 32 | 177.5 ms | 94.3 ms | 0 |
| Longer, 1,246–1,261 tokens | 8 | 360.8 ms | 289.5 ms | 0 |
| Three to eight options | 12 | 168.3 ms | 98.8 ms | 0 |
| Mixed signals | 12 | 171.1 ms | 226.3 ms | 8 |
| Deliberately ambiguous | 10 | 167.6 ms | 236.9 ms | 10 |
| Four questions, reference path | 4 | 177.5 ms | 187.2 ms | 0 |

[All paired measurements](benchmarks/choices.csv) include five marked
warmups per version, excluded above. Each version received the same
sequential German and English synthetic inputs. Times are medians including
connection setup, transport and access checks. The `engine_ms` columns
isolate processing time. No serving errors occurred in the paired runs.

- **Workload mix matters.** The 74 single-question calls took 14.35 s
  before and 11.20 s after in total, a 22% reduction. Among them, 56
  returned directly and 18 needed a second computation. Those 18 went
  from a median of 168.5 to 234.5 ms. A workload dominated by ambiguous
  cases can regress.
- **Agreement and correctness are separate.** All 90 choices across 78
  requests agreed before and after. Both versions matched all 52
  predefined single-question answers. Blank `correct` cells indicate
  cases outside that labeled set.
- **Check thresholds in the same process.** Replaying all 78 requests with
  `debug=true` forced the reference path. All choices agreed. The maximum
  probability shift was 0.1006 percentage points for direct returns and
  zero for rechecks and grouped requests. Across the restart, the largest
  shift was 1.1459 points, also seen when comparing the two reference runs.
  The cause remains unknown. CSV columns ending in `_pp` use percentage points.
- **Measure first use separately.** With a padded input of exactly 2,048
  tokens, the first accelerated call took 6,334.8 ms and the second took
  451.6 ms. At 2,049 tokens the reference path took 518.4 and 522.4 ms.
  A short startup check did not warm every length. All four choices passed.

## Runtime and scope

One 96 GB GPU per run, one worker, text only. The final isolated test
reported a peak of 57.2 GiB allocated on the GPU. The serving GPU had a
PCIe x16 link and the isolated GPU an x8 link. Each comparison used the
same GPU for both sides.

- [Mammoth-1 checkpoint](https://huggingface.co/baselabs/mammoth-1/tree/858aab610d4d124315ebf72d2f36c5e7341f758f)
  with its `serve.patch` applied to OneJev revision
  `81ce62f1597c91e46767d4d02d6ac2e18534fe94`.
- Python 3.11, PyTorch 2.8.0, CUDA 12.8, Triton 3.4. The Python base image
  was `python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34`.
- BF16 backbone, FP32 head, `slot_lm` readout, `batched` fork mode and
  `qev-labels-v2` prompts. Configured limits were 16,384 tokens per branch
  and 32,768 per request. The 2,048-token cutoff applies only to routing.

Grouping uses the existing API. The guarded single-pass behavior came from
a local serving wrapper. This note documents the algorithm and measurements.
It does not ship that wrapper or qualify the full context range.

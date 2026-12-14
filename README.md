# LLM inference recipes
[![CI](https://github.com/ressl/llm-inference-recipes/actions/workflows/checks.yml/badge.svg)](https://github.com/ressl/llm-inference-recipes/actions/workflows/checks.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3776AB)

Use the pinned recipe to reproduce a multi-GPU inference setup. The
[measurement notes](#measurement-notes) cover prompt reuse, stream throughput
and decision latency on additional hardware configurations.

**First recipe:** DeepSeek V4.1 Flash on six RTX PRO 6000 Blackwell GPUs.
With the FP4 cache, this system handled two independent one-million-token
contexts or four 512K contexts. The [measurement log](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/benchmarks/fp4-cache.md)
describes the recall and overlapping-decode checks. Start there if you are
comparing hardware, or open the [recipe](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/README.md) for the pinned configuration.

[Start here](#start-here) · [Benchmark method](docs/benchmarking.md) · [CPU-only checks](#local-checks) · [Contribute a recipe](CONTRIBUTING.md)

[Agent guide](https://github.com/ressl/llm-inference-recipes/blob/main/AGENTS.md) · [Documentation index](https://ressl.github.io/llm-inference-recipes/llms.txt)

**Research** · [Changelog](CHANGELOG.md) · [Checks](https://github.com/ressl/llm-inference-recipes/actions/workflows/project.yml)

## Compare two cache configurations

Start with the [FP4 measurements](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/benchmarks/fp4-cache.md). Compare capacity at the same per-worker memory budget, then check which concurrency and recall tests passed before choosing a configuration.

## Recipes

| Model | Hardware | Backend | Measured result |
| --- | --- | --- | --- |
| [DeepSeek V4.1 Flash](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/README.md) | 6 × RTX PRO 6000 Blackwell 96 GB, PCIe x16 | Patched, pinned vLLM; TP2 × PP3 | Native FP4 cache: 2 × full 1M or 4 × 512K contexts with overlapping decode; 1M per-request limit, shared cache pool |

The September 16 [FP4 profile and measurements](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/benchmarks/fp4-cache.md)
increase cache capacity from **1.16M to 2.10M tokens (+80%)** at the same
1.8 GiB per-worker budget. Two independent full 1M contexts and four independent
512K contexts passed recall and overlapping-decode tests. Context sizes include
input and output. The profile retains native vision with a 16-image request
limit and runs **without DSpark**. Public build/CPU checks are separate from
the deployed runtime's six-GPU full-model qualification.

Weights and Engram stay on the GPUs. The earlier profiles and measurements
remain available: [concurrency](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/benchmarks/concurrency.md),
[native vision](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/benchmarks/vision.md)
and [single-request tuning](recipes/deepseek-v4.1-flash/6x-rtx-pro-6000-blackwell/benchmarks/README.md).
Results are from one six-GPU system, not a throughput or quality guarantee.

An optional [DSpark pipeline-parallel fork](https://github.com/ressl/vllm/blob/dspark-pipeline-parallel/docs/features/speculative_decoding/dspark_pipeline_parallel.md)
passed the documented tests on September 14. With 1K input and 1K output, it
measured 286 decode tokens/s for one stream and 726 aggregate output tokens/s
at 24 requests. On September 16 it was disabled after the operator reported
suspected intermittent issues. A DSpark-specific root cause has **not** been
established. Those speed measurements remain historical, not a long-term
stability guarantee. The FP4 adapter rejects speculation; FP4 plus DSpark
has not been qualified.

## Measurement notes

The December 12–13, 2026 experiments include per-run data and methods.
They use different workloads and local runtime components. Compare each
change with its own baseline.

| Model and hardware | Question | Observed result |
| --- | --- | --- |
| [DeepSeek V4.1 Flash · 4 × RTX PRO 6000 Blackwell](recipes/deepseek-v4.1-flash/4x-rtx-pro-6000-blackwell/README.md) | What helped on Hyperflare? | An exact 128K prompt repeat cut median time to first content from 2,406 to 60 ms. The CUDA override showed no consistent gain. |
| [Mammoth-1 · 1 × RTX PRO 6000 Blackwell](recipes/mammoth-1/1x-rtx-pro-6000-blackwell/README.md) | Should a client group questions? | Four short questions sharing a text took 182 ms together versus 684 ms separately on the original server. A guarded single pass later cut short single-choice latency from 178 to 94 ms. |

## Start here

1. Open the model recipe and check its hardware, memory and topology requirements.
2. Download its pinned checkpoint, build its runtime, and supply your own paths
   and GPU UUIDs to the launcher.
3. Run the acceptance checks, then repeat the benchmark on an otherwise idle
   server. Keep your results with the exact configuration you used.

The repository ships source and instructions. Model weights and prebuilt GPU
runtime images are not included. Public CI runs CPU checks; GPU qualification
is a separate, explicit operation described by each recipe.

## Shared guides

- [PCIe topology and P2P](docs/pcie-p2p.md)
- [CUDA graphs](docs/cuda-graphs.md)
- [Benchmark protocol](docs/benchmarking.md)
- [Adding a recipe](CONTRIBUTING.md) and [recipe template](docs/recipe-template.md)
- [Security reporting](SECURITY.md)

## Local checks

Python 3.12, with no third-party Python dependencies:

```sh
python3 -m unittest discover -s tests -v
python3 ci/check_repository.py
```

Runtime-specific tests import the pinned vLLM/PyTorch environment and live next
to the recipe. They are intentionally separate from these portable CPU checks.

## License and attribution

Original contributions are licensed under [AGPL-3.0-only](LICENSE).
Copied upstream source fragments retain their original licenses, as detailed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Runtime dependencies and model
weights have their own licenses. This is an independent community project.

---

**Robert Ressl** · [ressl.ch](https://ressl.ch) · [@ressl](https://github.com/ressl)

## Support the project

If this helped you, [star the repository](https://github.com/ressl/llm-inference-recipes) to help others find it.
You can also support ongoing work through [GitHub Sponsors](https://github.com/sponsors/ressl)
or [Buy Me a Coffee](https://buymeacoffee.com/ressl). Both are optional.

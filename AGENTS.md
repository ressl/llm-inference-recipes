# Working on LLM Inference Recipes

Use [the recipe template](docs/recipe-template.md) and [measurement protocol](docs/benchmarking.md).
A recipe belongs in `recipes/<model>/<hardware>/`. Keep model-specific settings,
patches and acceptance tests beside the recipe. Put shared tools in `tools/`.

## Evidence and reproducibility

Keep checkpoint revisions, container digests, hardware, context lengths and
concurrency with the measurement. Distinguish baseline, candidate and optional
experiments. Do not extrapolate one GPU layout's results to another.
Use synthetic prompts and exclude private logs or credentials.

## Verification

From the root with Python 3.12, run `python3 -m unittest discover -s tests -v`
and `python3 ci/check_repository.py`. These CPU checks cover repository integrity.
Runtime changes also need the hardware-specific qualification documented in
the recipe. If the hardware is unavailable, report that explicitly.

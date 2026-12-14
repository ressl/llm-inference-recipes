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

## Documentation and releases

Keep the example in [README.md](README.md) and the unreleased section in [CHANGELOG.md](CHANGELOG.md) current. Stage the changed guides, then follow the [index refresh instructions](https://github.com/ressl/.github/blob/9b3abcb83ca5d36ce42f20208f8bea1dc4857e49/project-checks/README.md) to update `llms.txt`. Preserve its curated introduction.

Use a [Semantic Versioning](https://semver.org/) tag such as `v1.2.3` or `v1.2.3-rc.1` for new releases. Attach any packaged files to the draft before publication. Publishing a release starts the source inventory and signed checksum workflow. Run **Release verification** manually to preview the inventory and checksums without publishing. Leave releases to the maintainer.

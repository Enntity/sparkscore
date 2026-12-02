<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contributing

Issues and pull requests are welcome. Please read [AGENTS.md](AGENTS.md)
first: it is short and applies to people too.

- **SparkScore Sparkle (`sparkle/`), harness, install, demo, docs:** a pull
  request here. Run the checks in `.github/workflows/static.yml`
  (`python3 -m unittest discover -s tests`).
- **Glitter core runtime & SDK:** lives in [Enntity/glitter](https://github.com/Enntity/glitter).
  Once merged, SparkScore moves its core pin with `install/repin.sh`.
- **Results:** a new dated directory under `results/` with raw receipts,
  `SHA256SUMS` and a `RESULT.md` that names the build, settings and
  hardware. Never edit an existing one.

By contributing you agree that your contribution is licensed under
Apache-2.0.

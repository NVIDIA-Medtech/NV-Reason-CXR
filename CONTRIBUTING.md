# Contributing to NV-Reason-CXR

Thank you for your interest in contributing to NV-Reason-CXR! This project provides example training
and inference code for the NV-Reason-CXR-3B chest X-ray reasoning model. Contributions that improve
the code, configurations, documentation, or examples are welcome.

## Ways to contribute

- **Report a bug or request a feature:** open an [issue](https://github.com/NVIDIA-Medtech/NV-Reason-CXR/issues)
  describing the problem or proposal. For bugs, include the steps to reproduce, your environment
  (OS, GPU, Python and library versions), and the full error output.
- **Improve documentation:** fix typos, clarify setup steps, or add examples.
- **Submit code changes:** fix bugs or add improvements to the training scripts, reward functions,
  or configurations through a pull request.

For substantial changes, please open an issue first so the approach can be discussed before you invest
significant effort.

## Development setup

1. Fork the repository and clone your fork.
2. Create a branch from `main` for your change:

   ```bash
   git checkout -b my-change main
   ```

3. Set up the environment by following the [Installation](README.md#installation) section of the README.
4. Install the pre-commit hooks:

   ```bash
   pip install pre-commit
   pre-commit install
   ```

## Code style and checks

This repository uses [pre-commit](https://pre-commit.com/) to enforce style. The same checks run in CI
on every pull request, so please make sure they pass locally first:

```bash
pre-commit run --all-files
```

The hooks cover:

- General file hygiene (trailing whitespace, end-of-file newline, YAML and JSON validity, merge
  conflict markers, large files, stray debugger statements).
- Python linting and formatting with [Ruff](https://docs.astral.sh/ruff/), configured in
  `pyproject.toml`.
- Markdown linting with [markdownlint](https://github.com/DavidAnson/markdownlint), configured in
  `.markdownlint.yaml`.

## Pull request guidelines

- Keep each pull request focused on a single change.
- Write clear commit messages that explain what changed and why.
- Update the README and configuration files when your change affects usage.
- Do not commit datasets, model weights, checkpoints, or any patient data. Medical images used in the
  examples must be obtained under the terms of their original data licenses (for example MIMIC-CXR and
  CheXpert), and must never be added to the repository.
- Ensure all CI checks pass before requesting a review.
- Be responsive to review feedback. A maintainer will merge the pull request once it is approved.

## Licensing

The source code in this repository is licensed under the [Apache License 2.0](LICENSE). By contributing,
you agree that your contributions will be licensed under the same license. New source files should
include the following header:

```python
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

The NV-Reason-CXR-3B model weights are distributed separately under their own license. See the
[License section of the README](README.md#license).

## Signing your work

- We require that all contributors "sign off" on their commits. This certifies that the contribution is
  your original work, or that you have the right to submit it under the same license or a compatible
  license.

  - Any contribution which contains commits that are not signed off will not be accepted.

- To sign off on a commit, use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  git commit -s -m "Add cool feature."
  ```

  This appends the following to your commit message:

  ```text
  Signed-off-by: Your Name <your@email.com>
  ```

- Full text of the DCO:

  ```text
  Developer Certificate of Origin
  Version 1.1

  Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

  Everyone is permitted to copy and distribute verbatim copies of this
  license document, but changing it is not allowed.


  Developer's Certificate of Origin 1.1

  By making a contribution to this project, I certify that:

  (a) The contribution was created in whole or in part by me and I
      have the right to submit it under the open source license
      indicated in the file; or

  (b) The contribution is based upon previous work that, to the best
      of my knowledge, is covered under an appropriate open source
      license and I have the right under that license to submit that
      work with modifications, whether created in whole or in part
      by me, under the same open source license (unless I am
      permitted to submit under a different license), as indicated
      in the file; or

  (c) The contribution was provided directly to me by some other
      person who certified (a), (b) or (c) and I have not modified
      it.

  (d) I understand and agree that this project and the contribution
      are public and that a record of the contribution (including all
      personal information I submit with it, including my sign-off) is
      maintained indefinitely and may be redistributed consistent with
      this project or the open source license(s) involved.
  ```

Link to DCO: <https://developercertificate.org/>

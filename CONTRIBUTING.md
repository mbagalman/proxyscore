# Contributing

Bug reports, questions, and pull requests are welcome. For a larger change, please
[open an issue](https://github.com/mbagalman/proxyscore/issues) first so we can agree on the approach.

When you report a bug, include the output of `proxyscore --version`, your Python version, and a small
example that shows the problem. Use made-up data or `make_customer_health()`, never real customer
records.

## Set up

You need Python 3.10 or later. From a clone of the repository, create and activate a virtual
environment, then install the package with its development tools:

```bash
python -m pip install -e ".[dev]"
```

Some tests are skipped unless the optional packages are installed. To run them all:

```bash
python -m pip install -e ".[dev,parquet,survival]"
```

## Check your change

CI runs these on Linux and Windows, so run them before you open a pull request:

```bash
ruff check .
mypy src/proxyscore
pytest -q
```

CI installs the newest versions of NumPy, pandas, and mypy. If a check fails there but passes for you,
try again in a new virtual environment.

## Pull requests

- Add or update tests for any change in behavior.
- Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md) for anything users will notice.
- Update the guides in [docs/](docs/README.md) when behavior changes. New public names and default
  thresholds also belong in the [reference](docs/reference.md); the tests check this.
- Add new guides to the [documentation index](docs/README.md) and to `PUBLIC_DOCS` in
  [tests/test_docs.py](tests/test_docs.py).
- Keep `docs/` for users. Planning notes and ticket IDs go in [dev/](dev/business-readiness-backlog.md).

## Releases

For maintainers:

1. Update the version in [_version.py](src/proxyscore/_version.py), and rename "Unreleased" in the
   changelog to that version and date.
2. Merge to `main` and wait for CI to pass.
3. Optionally, run the Publish workflow by hand to try the release on TestPyPI.
4. Push a tag that matches the version, such as `v0.3.0`. This publishes to PyPI.

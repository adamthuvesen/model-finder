# Architecture

A native client `/goal` runs the agent. The agent reads the experiment directory and calls the
engine's commands. The engine holds no long-lived state of its own.

```text
/goal in Claude Code or Codex
  -> research skill
  -> experiments/<slug>/model/run.py (or your own runner) -> model_finder.api
  -> experiment next | new | candidate new | seal | reseal | complete-check | pull
```

## Layers

`make boundaries` enforces this order, from `engine-layers` in `pyproject.toml`. A module imports only from layers below it.

## A candidate

A candidate is one function: `@candidates.add def name(splits) -> Predict`. `Candidates` in `candidates.py` scores it on
train and validation, builds the result, and hands the engine `score_rows` for later. `run-candidate` validates it, writes
one run record, and updates the leaderboard. Everything else reads those records.

## Change routes

Paths are relative to the repository root. Consult these routes when changing the engine or an experiment.

| Task | File |
| --- | --- |
| New experiment on a CSV | `experiment new <slug> --csv <file>` |
| New candidate | One function in `experiments/<slug>/model/candidates.py`: `experiment candidate new <name>` |
| New result field | One optional field in `CandidateResult`. A required field also needs a value in `scored_candidate` and in `result_fields()` in `tests/conftest.py` |
| New source | `sources/bundles/<name>/source.json` and `SETUP.md`, an extra in `pyproject.toml`, and a `source_type` that is a sqlglot dialect. A non-ADBC driver also needs an adapter class. `experiment sources check` reports what is missing |
| A label or an exploratory reason | `labels.py` |
| Freeze and evaluate | `final_evaluation.py` |
| Reseal, or rebuild the leaderboard | `reseal.py`, `rebuild.py` |
| A name experiment code imports | `api.py`. Consumers import only from there |
| Skills and documents shipped in the wheel | `src/model_finder/skills/`, `contract/` |

## Detailed enforcement and limits

Paths and symbols are relative to the repository root. These checks are defense in depth, not a sandbox;
the operational boundaries in [AGENTS.md](../../AGENTS.md#stop-and-ask) still apply.

| Rule | Enforced by | Limit |
| --- | --- | --- |
| No agent SDK or spawned process | `pyproject.toml::tool.ruff.lint.flake8-tidy-imports.banned-api.subprocess`, `rules/no-agent-runtime.yml::no-agent-runtime`, `rules/no-agent-sdk.yml::no-agent-sdk` | `getattr(os, ...)` passes. Scripts, tests, and the verify skill may start processes, and the extensionless `verify` script is not scanned for SDK imports |
| No network client or static warehouse driver import outside the source adapters | `pyproject.toml::tool.ruff.lint.flake8-tidy-imports.banned-api.socket`, `pyproject.toml::tool.ruff.lint.flake8-tidy-imports.banned-api.adbc_driver_snowflake`, `tests/test_duckdb_boundary.py::test_engine_code_does_not_import_duckdb` | Imports only, of the listed modules. `duckdb` is checked by the AST test in `src/model_finder` alone, because experiments and demos use it for local CSV analysis. `importlib.import_module` passes, which is how `src/model_finder/sources/adapters.py` loads drivers. Other stdlib clients such as `ftplib` and `pyarrow.fs` pass |
| Pulls are read-only, with no override | `src/model_finder/sources/query.py::require_read_only_query`, `src/model_finder/sources/manifest.py::verify_snapshot` | Defence in depth: the warehouse role is the real guard |
| The agent does not read the holdout store | `src/model_finder/cli/agent_rules.py::HOLDOUT_DENY_RULES`, `src/model_finder/cli/setup.py::_write_deny_rules`, `src/model_finder/cli/guard.py::refusal` | Deny rules for Claude Code, the guard hook for Codex and Cursor. Both match names, so a path a script builds passes |
| A consumer's declared claude.ai connector writes are denied | `src/model_finder/cli/agent_rules.py::connector_rules`, `src/model_finder/cli/guard.py::refusal` | A tool the declaration omits stays allowed |
| Candidates receive no holdout rows, and predict never receives the target | `src/model_finder/splits.py::SearchSplits`, `src/model_finder/candidates.py::scored_candidate`, `pyproject.toml::tool.importlinter.contracts.demos-cannot-reach-holdout-store` | A script can still read the store, and a hand-built `FittedCandidate` scores its own rows |
| A holdout read needs a reason after the first | `src/model_finder/ledger.py::claim_for_evaluation`, `src/model_finder/holdout.py::withdraw_selection` | An edited ledger passes, and a new resplit is a new file |
| Edited evidence cannot complete | `src/model_finder/final_evaluation.py::load_verified_final`, `src/model_finder/final_evaluation.py::_require_ledger_chain` | An edited ledger passes |
| A holdout score cannot enter search metrics by name | `src/model_finder/candidate_result.py::SearchMetrics`, `src/model_finder/candidate_result.py::names_holdout` | A neutral name such as `q4_auc` passes |
| A reported gap and interval match the metrics | `src/model_finder/candidate_result.py::_gap_matches_metrics`, `src/model_finder/candidate_result.py::_interval_declares_bootstrap_count` | Only when reported |
| CLI above domain above I/O, and the engine never imports demos | `pyproject.toml::tool.importlinter.contracts.engine-layers`, `pyproject.toml::tool.importlinter.contracts.engine-independent-of-demos` | Imports only |
| No company name in the engine | `tests/test_no_company_names.py::test_no_company_name_in_src_or_tests` | `src/` and `tests/` only, and one name: `menti` or `mentimeter`, in any case, as its own word |
| A verify pass needs a control that observes FAIL | `.agents/skills/verify-model-finder/verify::run_control` | One drive's exit-code check |
| A skipped, xfailed, or xpassed test fails the run | `tests/conftest.py::pytest_sessionfinish` | None |
| Tests do not sleep or read the clock, and every skip or xfail gives a reason | `tests/ruff.toml::lint.flake8-tidy-imports.banned-api`, `tests/test_strict_mode.py::test_every_skip_gives_a_reason` | Only the calls in the banned-api table. A reason held in a variable passes |

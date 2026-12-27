# Model Finder

The native client `/goal` owns the agent and continuation. This repo owns model-search evidence:
search rows, sealed holdout, run records and completion. Consumer code imports only `model_finder.api`.

## Commands

```bash
make setup            # clone or lockfile change
make quick            # changed Python, no tests
make check            # offline gate; first CI job
make slow             # tests/verify and coverage; after make check
make verify           # real CLI offline; ARGS=all, list, control, or drive names
make fix              # ruff lint and format fixes
uv run experiment next
uv run experiment contract commands
```

Before committing, run `make check`; prove behavior through
[verify-model-finder](.agents/skills/verify-model-finder/SKILL.md).
Process or demo tests go in `tests/verify/`; build test results with
`candidate_result()` or `result_fields()` in `tests/conftest.py`.

## Stop and ask

These safety rules have no override in a task. Stop and name the rule before adding any of:

- An agent runner, agent SDK or spawned coding agent. The native goal runs the agent.
- A write to a warehouse or other external system. Pulls stay read-only.
- An edit to a check, rule or contract that would enable either.

Never bypass the holdout guards, read sealed rows directly, expose the target to prediction,
put holdout scores in search metrics, or edit the evidence chain to pass completion.
Selecting on the holdout, reading it twice or skipping it is exploratory, only when a person asks:
`--allow-reread --reason <text>` or `--no-holdout`. Never report an unlabelled holdout number.

## Conventions

- `experiment.md` is a spec. Only a human-requested change starts a new comparison.
- One-shot scripts live in `experiments/<id>/scripts/`; candidates in `experiments/<id>/model/`.
- Experiment-specific code stays out of the engine; never commit company-specific code, secrets,
  `.env`, generated notebooks or local data.
- Keep torch and GBDT libraries in separate processes to avoid macOS OpenMP deadlocks.
- Update `GLOSSARY.md` when changing domain terms, and fix docs that disagree with code.
- Errors use `<file>:<line>: <what is wrong>. Fix: <exact change or command>`.

## Where to look

| Task | Reference |
| --- | --- |
| New experiment or candidate | `experiment new <slug> --csv <file>`; `experiment candidate new <name>` |
| Engine, result fields, sources, labels, freeze/reseal, shipped skills | [Architecture and change routes](.agents/docs/architecture.md#change-routes) |
| Holdout, labels and what evidence proves | `uv run experiment contract evidence`; [evidence limits](docs/evidence.md) |
| Native goal boundary | [Decision record](.agents/docs/decisions/native-goals.md) |

## Enforced Rules

Representative checks (cite defined `path::name` symbols); the
[full enforcement inventory and its limits](.agents/docs/architecture.md#detailed-enforcement-and-limits)
is available when changing guards or contracts.

| Rule | Enforced by |
| --- | --- |
| No agent runtime | `rules/no-agent-runtime.yml::no-agent-runtime`, `rules/no-agent-sdk.yml::no-agent-sdk` |
| Pulls stay read-only | `src/model_finder/sources/query.py::require_read_only_query` |
| No holdout rows in search; no edited final evidence | `src/model_finder/splits.py::SearchSplits`, `src/model_finder/final_evaluation.py::load_verified_final` |
| Verify must observe an expected failure | `.agents/skills/verify-model-finder/verify::run_control` |

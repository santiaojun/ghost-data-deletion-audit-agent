# Ghost Data Deletion Audit Agent

An evidence-grounded Python audit pipeline that reconstructs data deletion status at a specified audit timestamp. Language models interpret ambiguous requests and screenshots; deterministic rules make the final decisions.

## Architecture

```mermaid
flowchart LR
 A[Request] --> B[Intent] --> C[Temporal identity] --> D[Attribution] --> E[State reconstruction] --> F[Policy engine] --> G[Verdict and remediation]
```

The pipeline indexes SQL, JSON, logs, PDFs and screenshots into typed observations with provenance. It resolves historical identifiers, reconstructs per-copy state, evaluates deletion policies and generates cited findings and ordered remediation steps. Per-case immutable context and invariant checks support deterministic processing.

## Setup

Python 3.11:

```bash
python -m venv .venv
python -m pip install -r code/requirements.txt
python code/main.py --help
```

Activate the virtual environment before installing dependencies. Set `ANTHROPIC_API_KEY` locally for uncached model calls; `GEMINI_API_KEY` is optional for model comparisons. Never commit credentials.

## Evaluation

The original development reports recorded 32/32 correct status verdicts on public evaluation samples, zero false COMPLETE verdicts, and a 518-request full run. These historical results have not been independently rerun for this release.

The original challenge dataset, dataset-derived evaluation fixtures, raw reports and internal planning notes are intentionally excluded. Dataset-dependent commands and tests require separately authorized compatible inputs; this repository is a source-code showcase, not a self-contained reproduction of the original benchmark.

## Layout

- `code/audit/`: identity, evidence parsing, state reconstruction, policy, planning and validation.
- `code/audit/llm/`: model clients, cache and usage tracking.
- `code/config/`: model configuration.
- `code/tests/`: original test suite (some tests require excluded inputs).
- `code/evaluation/`: evaluation utilities.

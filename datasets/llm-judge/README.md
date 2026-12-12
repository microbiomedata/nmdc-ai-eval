# Submission Suggestor LLM-Judge Eval

Runs the metadata suggestor on curated submissions and scores its suggestions with an LLM judge.

## Inputs

- The submissions are the [curated cases](../curated-submissions/README.md). Run `just curate-submissions` once to fetch and curate them; that step needs a portal refresh token, and this eval does not. To judge another submission, add its ID to [`curated-submissions/submission-ids.txt`](../curated-submissions/submission-ids.txt) and run it again.
- The evaluation rubric is in [`judge-rubric.yaml`](judge-rubric.yaml).
- Set the credentials for your LLM provider in `.env` or the shell. See the [authentication guide](../../docs/auth.md).

## What the suggestor and the judge are shown

One case is one environmental tab (`soil_data`, `water_data`, ...) of one sample set. For each case the runner calls the suggestor's recommendation pipeline and its env triad pipeline, then asks the judge to grade every suggestion.

- The suggestor is given the case under `withhold_env_triad`: the study and the tab's rows, without the env triad the submitter entered or the GOLD ecosystem path that gives it away. The env triad is among the things graded, so the suggestor has to work it out.
- The judge is given the same two objects and the suggestor's response. The rubric grades against the submission materials, not a gold answer, so the withheld values go to neither model.
- A case leaves behind the names, emails, ORCID iDs and addresses on the portal's forms, so neither model is sent them.

One limit, as of suggestor 1.4.1: its env triad pipeline finds a tab's rows for soil, water, air, sediment and wastewater sludge only (see [the curated cases](../curated-submissions/README.md#what-an-eval-withholds)). For a case of any other package it suggests no env triad, and the judge grades the recommendation pipeline's suggestions alone. The run prints, per case, how many of the suggestions were for the env triad.

## Run

From the repository root:

```bash
just eval-llm-judge
```

Choose the suggestor and judge models or use different inputs:

```bash
just eval-llm-judge --suggestor-provider pnnl --suggestor-model gpt-4o --judge-model gpt-4o-mini
just eval-llm-judge --curated-dir /path/to/cases --rubric-file /path/to/rubric.yaml
just eval-llm-judge --version 1
```

The suggestor provider can be `gcp`, `pnnl`, or `cborg`. If omitted, the runner detects a provider when exactly one provider's credentials are configured. The suggestor model defaults to the provider's default; the judge model defaults to `gpt-5.2`.

## Output

Timestamped JSON files are written to `pipeline-results/00/` by default. Choose a different pipeline version with `--version`; for example, `--version 1` writes to `pipeline-results/01/`. Each file contains run metadata and a `results` array with one entry per case. An entry includes the suggestor response, per-suggestion judge scores and findings, and a derived `mean_score`:

```json
{
  "case_id": "submission-id-1/sample-set-id-1/soil_data",
  "submission_id": "submission-id-1",
  "suggestor_response": {},
  "suggestions": [],
  "mean_score": 3.5
}
```

The mean is calculated from non-null metric scores; completeness is null for abstentions and excluded from the mean. Raw submission documents are not included in the output. The suggestor's reasons quote the submissions, which are not public, so `pipeline-results/` is gitignored.

# Curated submissions

Submission portal submissions whose submitters already filled them out, turned into eval cases. A filled-out submission holds its own answers, so using one in an eval means deciding what a model is shown and what is kept back to score against. One command turns every submission in [`submission-ids.txt`](submission-ids.txt) into cases, and each eval then says what it withholds.

Started in [#156](https://github.com/microbiomedata/nmdc-ai-eval/issues/156).

## Run

Put your portal refresh token in `.env` as `NMDC_DATA_PORTAL_REFRESH_TOKEN` (see [`.env.example`](../../.env.example) and [docs/auth.md](../../docs/auth.md#nmdc-submission-portal)), then:

```bash
just curate-submissions              # fetch what is missing, curate everything
just curate-submissions --refresh    # fetch every submission again first
```

| Path | Holds | Needs a token |
|---|---|---|
| `submission-ids.txt` | the submissions to curate, one ID per line | |
| `raw/<id>.json` | the portal's responses for one submission, verbatim, with where and when they were fetched | yes, to fetch |
| `cases/<id>.json` | the cases curated from that snapshot | no |

A snapshot is fetched once and reused. Curation reads only `raw/`, so after a change to the rules in [`submission_curation.py`](../../src/nmdc_ai_eval/submission_curation.py), rerunning the command recurates offline. `cases/` always mirrors the ID list: take a submission off the list and its cases go on the next run.

## What a case is

One case covers one environmental tab (`soil_data`, `water_data`, ...) of one sample set. That is the unit the portal calls the suggestor with. JGI, EMSL and sequencing tabs describe sample handling and are skipped.

A case holds the tab as its submitter entered it, cut down to what the suggestor reads. Names, emails, ORCID iDs and addresses are left behind.

| Field | Holds |
|---|---|
| `study_form` | The fields of the portal's study form that the suggestor reads: study name, description, notes, DOIs, and the GOLD and NCBI study IDs. |
| `multi_omics_form` | The same for the sample set's multi-omics form: award DOIs, protocols and the JGI study ID. |
| `rows` | The tab's rows, answers included. Each row has an `id`, its position in the tab, which is the id the suggestor gives a row that has none. |

## What an eval withholds

A case holds the answers, so it never goes to a model as it is. An eval takes a view of the case and says what to withhold. The rule: an eval keeps back what it scores, and whatever gives that away.

```python
view = case.view(withhold_env_triad)
view.submission, view.sample_set  # what a suggestor pipeline takes
view.samples                      # the tab's rows, without the withheld columns
view.withheld                     # what was removed from each row, keyed by the row's id
```

`view.submission` and `view.sample_set` are the portal's two objects, which the suggestor's pipelines have taken as arguments since 1.4.0. The rows are inside the sample set (`sample_data.data.<tab>`), and `view.samples` is the same list. `view.withheld` is the eval's reference.

| Rule | Keeps back from every row | For |
|---|---|---|
| `withhold_nothing` | nothing | The recommendation pipeline, which field guidance runs. It reads the study and no rows. |
| `withhold_env_triad` | `env_broad_scale`, `env_local_scale`, `env_medium`, and the GOLD ecosystem path: `ecosystem`, `ecosystem_category`, `ecosystem_type`, `ecosystem_subtype`, `specific_ecosystem` | An eval that scores the env triad. |
| `withhold_env_triad_and_optional_slots` | the same, and every column that is not a required slot | An eval that scores optional slots as well, as one of the agentic path would. No eval uses it yet. |

The GOLD ecosystem path is withheld with the triad and never scored. It describes the same environment in GOLD's vocabulary, so a model that sees it has little of the triad left to work out.

Under `withhold_env_triad` every other column stays visible. That includes weaker hints for the triad (`soil_type`, `cur_vegetation`, `host_body_product`) and the optional slots the submitter filled. They are separate questions on the form, and the portal sends the suggestor a tab's rows as filled so far. To withhold more hints, add to `ENV_TRIAD_HINT_SLOTS` in [`submission_curation.py`](../../src/nmdc_ai_eval/submission_curation.py).

Under `withhold_env_triad_and_optional_slots` a row keeps the slots its interface requires (sample name, collection date, location, depth and so on), apart from the triad. An optional slot left in view and then scored would test whether the model copies what it is shown.

A rule is a function of an interface and a column name that says whether to keep the column back. An eval that scores something else writes its own. One that grades how well a model fills in required slots, for example, would keep those back too.

Two things happen to a value on its way into `withheld`. A term picked from a nested dropdown is stored with leading underscores (`__temperate woodland biome [ENVO:01000221]`); they are dropped. A blank cell is not an answer, so it is left out.

Field guidance keeps nothing back, and its reference is not in `withheld`. The suggestor recommends slots from the study alone and never reads the samples, so the reference is `case.filled_slots`: each optional slot the submitter gave a value for, with the number of rows that have one. Only slots the suggestor can recommend count: required, deprecated and excluded slots never reach its prompt. A test fails if a suggestor release starts to send rows to the model.

One limit, as of suggestor 1.4.1: `get_env_triad_recommendation` looks a package's rows up under `<package name>_data`. That is the portal's own key for soil, water, air, sediment and wastewater sludge. For the other seven packages it is not (`plant-associated_data` against the portal's `plant_associated_data`), so the pipeline finds no rows in such a view and suggests nothing. The LLM judge runs that pipeline, so for a case of one of those seven it grades the recommendation pipeline's suggestions alone.

## Running the evals on curated cases

Each eval that takes a submission or a sample as input reads the cases through `--curated-dir`. The `eval-curated-*` recipes below pass it, and keep every suite and result under this directory. The LLM judge reads the cases here by default and writes to its own gitignored `datasets/llm-judge/pipeline-results/`.

| Eval | Command | Model sees | Scored against |
|---|---|---|---|
| Field guidance | `just eval-curated-field-guidance --provider gcp` | the study, DOIs, protocols and package | `filled_slots` |
| Env triad suite | `just eval-curated-env-triad --max-cases 20 --models gpt-4o-mini` | study form and one row, under `withhold_env_triad` | that row's withheld triad |
| `env_broad_scale` suite | `just eval-curated-ebs` | study text, and the sample's local scale, medium, location and depth | the sample's `env_broad_scale` |
| sampleData suite | `just eval-curated-sampledata` | study name and description | the tab |
| [LLM judge](../llm-judge/README.md) | `just eval-llm-judge` | the study and the tab's rows, under `withhold_env_triad` | no reference: a judge model grades each suggestion against what the suggestor was shown |

The EBS and sampleData suites already chose their own columns from a table of samples. They read each row as the submitter entered it and build their prompts as they do for the committed table.

The field guidance command takes the same flags as `run_pipeline_eval.py` (`--provider`, `--model`, `--no-enrichment`). The env triad suite makes one model call per sample per model, so start with `--max-cases`. A capped run takes one sample from each submission tab in turn, so it covers every submission.

Not covered: the supplement eval is written around one NMDC study and its supplement table, and the trace report reads Langfuse, not submissions.

## Adding a submission

Add its ID to `submission-ids.txt` and run `just curate-submissions`. A line that is not a valid UUID stops the run with its line number. The command prints, per case, how many samples carry a full env triad and how many optional slots are filled, which is how much of the case each eval can score.

## Limits of the reference

What an eval keeps back is a reference to compare a model's output with, not an answer key.

- The answers are the submitter's, not an expert curator's. Compare [`field-guidance/ground_truth.yaml`](../field-guidance/ground_truth.yaml), where two curators picked each expected slot and gave a reason.
- A slot a submitter left blank is not evidence that it should stay blank. Field guidance precision against `filled_slots` therefore reads low; recall is the more trustworthy number.
- A triad can be given at a broader or a more specific level, and the submitter chose one. A suggestion that names the same environment at another level is not necessarily wrong. The `env_broad_scale` suite allows for that: `envo_scorer` gives a broader or a more specific ENVO term partial credit, by how many steps apart the two are. The env triad suite does not: it counts the slots that match the submitter's value exactly, so read its score as agreement with the submitter, not accuracy.
- Triad values are kept as entered. Nothing checks that a CURIE exists in its ontology or carries its label, and not every value is an ENVO term: host-associated samples can carry anatomy terms.
- Samples of one submission mostly share one triad. A per-sample score over all cases is therefore weighted toward the submissions with the most samples, and counts far fewer independent answers than samples.

## Privacy

Submission portal data is not public, and this repository is. A snapshot in `raw/` holds names, emails, ORCID iDs and a shipping address. A case leaves all of that behind, but it still holds the study text and sample rows of a submission that may be unreleased. Everything in the subdirectories here (`raw/`, `cases/`, `suites/`, `results/`) is gitignored for that reason. The eval scripts whose default output is a committed file refuse `--curated-dir` until they are told to write somewhere else.

# Curated submissions

Submission portal submissions whose submitters already filled them out, turned into eval cases. A filled-out submission holds its own answers, so curating one means deciding what a model is shown and what is kept back to score against. One command does it for every submission in [`submission-ids.txt`](submission-ids.txt).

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

| Field | Holds |
|---|---|
| `submission` | The portal's submission object, cut down to the `study_form` fields the suggestor reads: study name, description, notes, DOIs, and the GOLD and NCBI study IDs. |
| `sample_set` | The portal's sample set object, cut down the same way: award DOIs, protocols and the JGI study ID (`multi_omics_form`), the tab's package (`sample_environment_form.packageName`), and the tab's rows with the withheld slots removed (`sample_data.data.<tab>`). Each row has an `id`, its position in the tab, which is the id the suggestor gives a row that has none. |
| `withheld` | What was removed from each row, keyed by that `id`. |
| `filled_slots` | Each optional slot the submitter gave a value for, with the number of samples that have one. |

`submission` and `sample_set` are what the suggestor's pipelines have taken as arguments since 1.4.0, so a case goes to one as it is:

```python
run_recommendation_pipeline(submission_object=case.submission, sample_set_object=case.sample_set, llm_client=client)
```

One limit, as of suggestor 1.4.1: `get_env_triad_recommendation` looks a package's rows up under `<package name>_data`. That is the portal's own key for soil, water, air, sediment and wastewater sludge. For the other seven packages it is not (`plant-associated_data` against the portal's `plant_associated_data`), so the pipeline finds no rows in such a case and suggests nothing.

## What is withheld, and why

| Removed from every sample row | Why | Scored |
|---|---|---|
| `env_broad_scale`, `env_local_scale`, `env_medium` | The values the suggestor is asked for. | yes |
| `ecosystem`, `ecosystem_category`, `ecosystem_type`, `ecosystem_subtype`, `specific_ecosystem` | Hints for the env triad specifically. The GOLD ecosystem path describes the same environment in GOLD's vocabulary, so a model that sees it has little of the triad left to work out. | no |

Every other sample slot stays visible, including weaker hints for the triad (`soil_type`, `cur_vegetation`, `host_body_product`). They are separate questions on the form, and a submitter who asks for triad suggestions may already have answered them. To withhold more, add to `ENV_TRIAD_HINT_SLOTS` in [`submission_curation.py`](../../src/nmdc_ai_eval/submission_curation.py).

Two things are cleaned on the way. A term picked from a nested dropdown is stored with leading underscores (`__temperate woodland biome [ENVO:01000221]`); they are dropped. A blank cell is not an answer, so it is left out of `withheld`.

Field guidance needs nothing removed. The suggestor recommends slots from the study alone and never sees the samples, so the slots the submitter filled are the reference as they stand. Only slots the suggestor can recommend count: required, deprecated and excluded slots never reach its prompt.

## Running the evals on curated cases

Each eval that takes a submission or a sample as input reads the cases through `--curated-dir`. The recipes below pass it, and keep every suite and result under this directory.

| Eval | Command | Model sees | Scored against |
|---|---|---|---|
| Field guidance | `just eval-curated-field-guidance --backend llm --model gpt-4o` | the study, DOIs, protocols and package in `submission` and `sample_set` | `filled_slots` |
| Env triad suite | `just eval-curated-env-triad --max-cases 20 --models gpt-4o-mini` | study form and one row of `samples` | that row's withheld triad |
| `env_broad_scale` suite | `just eval-curated-ebs` | study text, and the sample's local scale, medium, location and depth | withheld `env_broad_scale` |
| sampleData suite | `just eval-curated-sampledata` | study name and description | the tab |

The field guidance command takes the same flags as `run_pipeline_eval.py` (`--provider gcp`, `--sweep`, `--no-enrichment`, `--verify`). The env triad suite makes one model call per sample per model, so start with `--max-cases`. A capped run takes one sample from each submission tab in turn, so it covers every submission.

Not covered: the supplement eval is written around one NMDC study and its supplement table, and the trace report reads Langfuse, not submissions.

## Adding a submission

Add its ID to `submission-ids.txt` and run `just curate-submissions`. A line that is not a valid UUID stops the run with its line number. The command prints, per case, how many samples carry a full env triad and how many optional slots are filled, which is how much of the case each eval can score.

## Limits of the reference

What a case keeps back is a reference to compare a model's output with, not an answer key.

- The answers are the submitter's, not an expert curator's. Compare [`field-guidance/ground_truth.yaml`](../field-guidance/ground_truth.yaml), where two curators picked each expected slot and gave a reason.
- A slot a submitter left blank is not evidence that it should stay blank. Field guidance precision against `filled_slots` therefore reads low; recall is the more trustworthy number.
- A triad can be given at a broader or a more specific level, and the submitter chose one. A suggestion that names the same environment at another level is not necessarily wrong. The `env_broad_scale` suite allows for that: `envo_scorer` gives a broader or a more specific ENVO term partial credit, by how many steps apart the two are. The env triad suite does not: it counts the slots that match the submitter's value exactly, so read its score as agreement with the submitter, not accuracy.
- Triad values are kept as entered. Nothing checks that a CURIE exists in its ontology or carries its label, and not every value is an ENVO term: host-associated samples can carry anatomy terms.
- Samples of one submission mostly share one triad. A per-sample score over all cases is therefore weighted toward the submissions with the most samples, and counts far fewer independent answers than samples.

## Privacy

Submission portal data is not public, and this repository is. A snapshot in `raw/` holds names, emails, ORCID iDs and a shipping address. A case leaves all of that behind, but it still holds the study text and sample rows of a submission that may be unreleased. Everything in the subdirectories here (`raw/`, `cases/`, `suites/`, `results/`) is gitignored for that reason. The eval scripts whose default output is a committed file refuse `--curated-dir` until they are told to write somewhere else.

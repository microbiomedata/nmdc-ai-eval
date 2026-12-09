#!/usr/bin/env python3
"""Generate an evaluation suite YAML for env triad prediction.

Pulls biosamples from NMDC studies via the public API and builds a suite
where each case asks the model to predict ``env_broad_scale``,
``env_local_scale``, and ``env_medium`` for one biosample. Ideals are
built as ``label [CURIE]`` from the curated ``term`` data on the biosample
(e.g. ``"terrestrial biome [ENVO:00000446]"``).

The MIxS schema context — the per-interface definitions of the three env
triad slots — is included once in the template's ``system`` prompt, not
per case. It is built dynamically via the production suggestor's
``SchemaContextBuilder`` so it stays in sync with upstream MIxS changes.

Biosamples missing any of the three env-triad term values are skipped
(they can't produce a scorable ideal). The skipped count is reported.

Usage::

    uv run python datasets/env-triad-prediction/generate_suite.py
    uv run python datasets/env-triad-prediction/generate_suite.py --study-id nmdc:sty-...
    uv run python datasets/env-triad-prediction/generate_suite.py \
        --max-cases 50 --models gpt-4o-mini,cborg/claude-sonnet-4-6
    uv run python datasets/env-triad-prediction/generate_suite.py --env dev   # fallback when prod API returns 502

Or via just::

    just generate-env-triad          # full suite, prod API
    just generate-env-triad dev      # full suite, dev API (api-dev.microbiomedata.org)
    just pilot-env-triad 50 "gpt-4o-mini,cborg/claude-sonnet-4-6" dev

With ``--curated-dir`` the cases come from curated portal submissions
(``datasets/curated-submissions``) instead of the NMDC API.
"""

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import yaml
from nmdc_client import StudySearch
from nmdc_client.config import get_api_base_url
from nmdc_metadata_suggestor_ai_tool.schema_context import SchemaContextBuilder, format_slot

from nmdc_ai_eval.submission_curation import load_cases, withhold_env_triad

HERE = Path(__file__).parent
MODELS_YAML = HERE.parent / "models.yaml"
OUTPUT_YAML = HERE / "env-triad-suite.yaml"
STUDIES_YAML = HERE / "studies.yaml"

ENV_TRIAD_SLOTS = ["env_broad_scale", "env_local_scale", "env_medium"]

SYSTEM_PROMPT_HEAD = """Use the provided information to suggest values for the
following three metadata fields: env_broad_scale, env_local_scale, and env_medium.
- env_broad_scale: the broad environmental category of the sample (e.g. aquatic, terrestrial, host-associated).
- env_local_scale: the more specific local environment of the sample (e.g. sediment, water column, rhizosphere).
- env_medium: the medium in which the sample was collected (e.g. soil, water, air).

Values must be chosen from the enumerations in the NMDC schema and should be
based on the content of the information provided. The value format is
``label [CURIE]`` (e.g. ``terrestrial biome [ENVO:00000446]``).

Output schema:
```json
{
    "metadata_fields": [
        {"field_name": "env_broad_scale", "reason": "...", "value": ""},
        {"field_name": "env_local_scale", "reason": "...", "value": ""},
        {"field_name": "env_medium", "reason": "...", "value": ""}
    ]
}
```

Schema context to choose from:
"""


def build_env_triad_schema_context() -> str:
    """Build the env-triad-specific MIxS schema context string.

    Replicates ``SchemaContextBuilder.format_env_triad_context`` (present
    in newer suggestor versions) using v1.1-compatible primitives. Once
    the suggestor dep is bumped to a version shipping
    ``format_env_triad_context``, this can collapse to a single call.
    """
    builder = SchemaContextBuilder()
    sections: list[str] = []
    for interface_name in builder.list_interfaces():
        schema = builder.get_interface_schema(interface_name)
        triad_slots = [s for s in schema.slots if s.name in ENV_TRIAD_SLOTS]
        if not triad_slots:
            continue
        lines = [f"# {schema.class_name} - Selected Fields"]
        for slot in triad_slots:
            lines.extend(format_slot(slot))
        sections.append("\n".join(lines))
    return "\n\n---\n\n".join(sections)


def build_system_prompt() -> str:
    """Build the full system prompt, with braces escaped for ``str.format``.

    The suite runner formats ``template.system`` with the case parameters
    before calling the selected llm model.
    Any literal ``{`` / ``}`` in the prompt — the JSON schema example,
    regex patterns in the MIxS schema context like ``{7,8}`` — would be
    treated as format placeholders and fail with KeyError. Doubling them
    makes ``str.format`` emit the literal characters.
    """
    raw = SYSTEM_PROMPT_HEAD + build_env_triad_schema_context()
    return raw.replace("{", "{{").replace("}", "}}")


def load_models() -> list[str]:
    with open(MODELS_YAML) as f:
        return yaml.safe_load(f)["models"]


def load_study_ids(studies_yaml: Path) -> list[str]:
    """Read the curated list of study IDs from studies.yaml."""
    with open(studies_yaml) as f:
        config = yaml.safe_load(f)
    return [entry["id"] for entry in config.get("studies", [])]


def get_study_with_biosamples(study_id: str, env: str = "prod") -> dict[str, Any]:
    """Fetch one study and its linked biosamples from the NMDC API.

    ``env`` is passed through to ``StudySearch`` — use ``"dev"`` to hit
    ``api-dev.microbiomedata.org`` when the prod API is unavailable.
    """
    search = StudySearch(api_base_url=get_api_base_url(env=env))
    study = search.get_record_by_id(record_id=study_id)
    biosamples = search.get_linked_instances(
        ids=[study_id],
        types="nmdc:Biosample",
        hydrate=True,
        max_page_size=1999,
    )
    return {"study": study, "biosamples": biosamples}


def format_prompt(biosample: dict, study: dict) -> str:
    """Build the per-case prompt from biosample + study metadata.

    Schema context is intentionally NOT here — that lives in the template's
    system prompt so it's sent once per run, not once per case.
    """
    clean = biosample.copy()
    # Strip the ground-truth env triad fields so the model can't cheat
    for slot in ENV_TRIAD_SLOTS:
        clean.pop(slot, None)
    return (
        f"--- Study Metadata ---{study}\n--- Biosample Metadata ---{clean}\nSuggest env triad values for the biosample"
    )


def _term_to_label_curie(term_value: dict | None) -> str | None:
    """Format a TermValue dict as ``'label [CURIE]'``.

    Returns ``None`` if the term data is missing or incomplete (biosample
    field absent, ``term`` missing, or either ``name``/``id`` empty).
    Callers should skip cases where any env-triad term is ``None`` rather
    than emit an ideal the scorer can't match.
    """
    if not term_value:
        return None
    term = term_value.get("term")
    if not term:
        return None
    name = term.get("name")
    term_id = term.get("id")
    if not name or not term_id:
        return None
    return f"{name} [{term_id}]"


def make_ideal(biosample: dict) -> str | None:
    """Build the ideal answer as JSON, or ``None`` if any env-triad term
    is missing/malformed on the biosample."""
    values: dict[str, str | None] = {slot: _term_to_label_curie(biosample.get(slot)) for slot in ENV_TRIAD_SLOTS}
    if any(v is None for v in values.values()):
        return None
    return ideal_json(values)


def ideal_json(values: dict[str, Any]) -> str:
    """The ideal answer for one sample, in the output schema the prompt asks for."""
    fields = [{"field_name": slot, "reason": "", "value": values[slot]} for slot in ENV_TRIAD_SLOTS]
    return json.dumps({"metadata_fields": fields})


def curated_cases(curated_dir: Path) -> tuple[list[dict[str, Any]], list[tuple[str, int, int]]]:
    """Build one case per sample of each curated submission, and count kept and skipped.

    This eval scores the env triad, so it takes each curated case with the triad and the GOLD
    path withheld from every row. The withheld triad is the ideal. A sample whose submitter left
    any of the three blank is skipped, as a biosample is.

    Cases are dealt out one per submission tab in turn. Samples of one submission mostly share
    a triad, so this is what makes a ``--max-cases`` run cover every submission and not just
    the first one's samples.
    """
    per_tab: list[list[dict[str, Any]]] = []
    counts: list[tuple[str, int, int]] = []  # (id, kept, skipped)
    for curated in load_cases(curated_dir):
        view = curated.view(withhold_env_triad)
        kept = [
            {
                "input": format_prompt(sample, curated.study_form),
                "ideal": ideal_json(triad),
                "tags": ["value_prediction", curated.submission_id],
            }
            for sample in view.samples
            if (triad := view.triad(sample["id"])) is not None
        ]
        per_tab.append(kept)
        counts.append((curated.case_id, len(kept), len(view.samples) - len(kept)))
    dealt = itertools.zip_longest(*per_tab)
    return [case for round_ in dealt for case in round_ if case is not None], counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate env-triad evaluation suite")
    parser.add_argument("--output", type=Path, default=OUTPUT_YAML)
    parser.add_argument(
        "--study-id",
        type=str,
        action="append",
        default=None,
        help=(
            "NMDC study ID. May be repeated. If omitted, reads the curated "
            f"list from {STUDIES_YAML.relative_to(HERE.parent.parent)}."
        ),
    )
    parser.add_argument(
        "--studies-yaml",
        type=Path,
        default=STUDIES_YAML,
        help="Alternate studies.yaml config path (ignored if --study-id is given).",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Cap the number of cases for quick pilot runs. None = all cases.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated model names to override the list from models.yaml "
            "(e.g. 'gpt-4o-mini' or 'gpt-4o-mini,gemini/gemini-2.5-flash'). "
            "Useful with --max-cases for cheap pilot runs."
        ),
    )
    parser.add_argument(
        "--env",
        choices=["prod", "dev"],
        default="prod",
        help=(
            "NMDC API environment to fetch biosamples from. Use 'dev' "
            "(api-dev.microbiomedata.org) when the prod API is unavailable."
        ),
    )
    parser.add_argument(
        "--curated-dir",
        type=Path,
        default=None,
        help=(
            "Read curated submission cases (datasets/curated-submissions/cases) instead of "
            "fetching studies from the NMDC API."
        ),
    )
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",")] if args.models else load_models()

    cases: list[dict[str, Any]] = []
    per_study_counts: list[tuple[str, int, int]] = []  # (id, kept, skipped)

    if args.curated_dir:
        cases, per_study_counts = curated_cases(args.curated_dir)
    else:
        study_ids: list[str] = args.study_id if args.study_id else load_study_ids(args.studies_yaml)
        if args.env != "prod":
            print(f"Note: using NMDC {args.env} API (api-{args.env}.microbiomedata.org)")

        for study_id in study_ids:
            data = get_study_with_biosamples(study_id, env=args.env)
            study = data["study"]
            kept = 0
            skipped = 0
            for biosample in data["biosamples"]:
                ideal = make_ideal(biosample)
                if ideal is None:
                    skipped += 1
                    continue
                cases.append(
                    {
                        "input": format_prompt(biosample, study),
                        "ideal": ideal,
                        "tags": ["value_prediction", study_id],
                    }
                )
                kept += 1
            per_study_counts.append((study_id, kept, skipped))

    if args.max_cases is not None and len(cases) > args.max_cases:
        cases = cases[: args.max_cases]

    suite = {
        "name": "Env Triad Prediction Test Suite",
        "template": "env_triad_prediction",
        "templates": {
            "env_triad_prediction": {
                "system": build_system_prompt(),
                "prompt": "{input}",
                # No `metrics:` — scoring is done by _env_triad_score in
                # run_suite.py, which compares ideal/response per field
                # exactly. Using simple_question here would just add a
                # second LLM call per result whose score we discard, and
                # its parse errors should not discard the model response.
            }
        },
        "matrix": {
            "hyperparameters": {
                "model": models,
                "temperature": [0.0],
            }
        },
        "cases": cases,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        yaml.dump(suite, f, default_flow_style=False, sort_keys=False, width=120, allow_unicode=True)

    total_kept = sum(k for _, k, _ in per_study_counts)
    total_skipped = sum(s for _, _, s in per_study_counts)
    print(f"Generated {total_kept} cases ({total_skipped} skipped) x {len(models)} models -> {args.output}")
    for study_id, kept, skipped in per_study_counts:
        print(f"  {study_id}: {kept} cases ({skipped} skipped)")


if __name__ == "__main__":
    main()

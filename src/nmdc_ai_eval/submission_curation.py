"""Turn a submission fetched from the portal into eval cases.

A submission its submitter has already filled out carries its own answers. Curating it means
deciding what a model is shown and what is kept back to score against. One case covers one
environmental tab of one sample set, which is the unit the portal calls the suggestor with:

* ``submission`` and ``sample_set``: the two objects a suggestor pipeline takes, in the portal's
  own shape. Between them they hold the study text, DOIs and study IDs, the protocols, the tab's
  package, and the tab's rows with the withheld slots removed. That is everything the suggestor
  reads and nothing else: names, emails, ORCID iDs and addresses are left behind.
* ``withheld``: what was removed from each row. The env triad in it is the reference for value
  suggestions, not an answer key: the submitter chose one level of detail, and a broader or a
  more specific term for the same environment is not necessarily wrong.
* ``filled_slots``: the optional slots the submitter gave a value for. Field guidance sees the
  study and never the samples, so this is its reference.

The answers are the submitter's, not an expert curator's. A slot a submitter left blank is not
evidence that it should stay blank, and a triad value they chose can be wrong.

The last section holds one view of a case per eval that reads them.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from nmdc_metadata_suggestor_ai_tool.constants import ENV_TRIAD_SLOTS, INTERFACE_CLASS_SUFFIX
from nmdc_metadata_suggestor_ai_tool.schema_context import SchemaContextBuilder
from nmdc_metadata_suggestor_ai_tool.utils.submission_parser import MixsExtensions
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from nmdc_ai_eval.suggestor_inputs import MULTI_OMICS_FORM_FIELDS, STUDY_FORM_FIELDS, SuggestorInput

# What a model is asked to predict. Removed from every sample row; the values removed are the
# reference its predictions are compared with.
TARGET_SLOTS: tuple[str, ...] = ENV_TRIAD_SLOTS

# Hints for the env triad specifically. The GOLD ecosystem path describes the same environment in
# GOLD's vocabulary, so a model that can see it has little of the triad left to work out. Removed
# along with the triad, and never scored.
ENV_TRIAD_HINT_SLOTS: tuple[str, ...] = (
    "ecosystem",
    "ecosystem_category",
    "ecosystem_type",
    "ecosystem_subtype",
    "specific_ecosystem",
)

WITHHELD_SLOTS = TARGET_SLOTS + ENV_TRIAD_HINT_SLOTS


def sample_data_slot(interface: str) -> str:
    """The key a sample set files an interface's rows under: ``SoilInterface`` -> ``soil_data``."""
    words = re.findall(r"[A-Z][a-z]*", interface.removesuffix(INTERFACE_CLASS_SUFFIX))
    return "_".join(word.lower() for word in words) + "_data"


# The sample tabs the suggestor has an interface for, as ``soil_data`` -> ``SoilInterface``.
# A sample set's other tabs (JGI, EMSL, sequencing) describe handling, not the environment.
ENVIRONMENT_TABS: dict[str, str] = {sample_data_slot(extension.name): extension.name for extension in MixsExtensions}


class CuratedCase(BaseModel):
    """One environmental tab of one sample set: what a model sees, and what was kept back."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    sample_set_id: str
    sample_data_slot: str
    interface: str
    source: str
    fetched_at: str
    submission: dict[str, Any]
    sample_set: dict[str, Any]
    withheld: dict[str, dict[str, str]]
    filled_slots: dict[str, int]

    @property
    def case_id(self) -> str:
        """Unique across cases: a submission can hold the same tab in more than one sample set."""
        return f"{self.submission_id}/{self.sample_set_id}/{self.sample_data_slot}"

    @property
    def study_form(self) -> dict[str, Any]:
        study_form: dict[str, Any] = self.submission["study_form"]
        return study_form

    @property
    def samples(self) -> list[dict[str, Any]]:
        """The tab's rows as a model sees them, where the portal files them in a sample set."""
        rows: list[dict[str, Any]] = self.sample_set["sample_data"]["data"][self.sample_data_slot]
        return rows

    def triad(self, sample_id: str) -> dict[str, str] | None:
        """A sample's withheld env triad, or None when the submitter left any of it blank."""
        withheld = self.withheld[sample_id]
        if any(slot not in withheld for slot in TARGET_SLOTS):
            return None
        return {slot: withheld[slot] for slot in TARGET_SLOTS}


def is_filled(value: Any) -> bool:
    """Whether a submitter put anything in a cell. Blank strings and empty lists do not count."""
    if isinstance(value, str):
        return bool(value.strip())
    return value not in (None, [], {})


@functools.cache
def suggestable_slots(interface: str) -> frozenset[str]:
    """The slots the suggestor can recommend for an interface.

    Its own filter decides. Required, deprecated and excluded slots never reach its prompt, so
    they have no place in the reference either.
    """
    builder = SchemaContextBuilder()
    schema = builder.filter_slots(builder.get_interface_schema(interface))
    return frozenset(slot.name for slot in schema.slots)


def _clean(value: Any) -> str:
    """A cell as text, without the leading underscores the portal's nested dropdowns leave.

    ``__temperate woodland biome [ENVO:01000221]`` is how the portal stores a term picked two
    levels down. The underscores are layout, not part of the term.
    """
    return str(value).strip().lstrip("_").strip()


def _withhold(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Split a sample row into what a model may see and the values kept back from it."""
    visible = {slot: value for slot, value in row.items() if slot not in WITHHELD_SLOTS}
    withheld = {slot: _clean(row[slot]) for slot in WITHHELD_SLOTS if is_filled(row.get(slot))}
    return visible, withheld


def _only(form: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """A portal form cut down to the fields the suggestor reads.

    This is what keeps the PI, the contributors and the shipping address out of a case.
    """
    return {field: form[field] for field in fields if field in form}


def _count_filled(rows: list[dict[str, Any]], slots: frozenset[str]) -> dict[str, int]:
    """How many rows give each of ``slots`` a value. Slots no row fills are left out."""
    counts = Counter(slot for row in rows for slot, value in row.items() if slot in slots and is_filled(value))
    return dict(sorted(counts.items()))


def curate(snapshot: dict[str, Any]) -> list[CuratedCase]:
    """Split one portal snapshot into a case per environmental tab that has sample rows."""
    submission = snapshot["submission"]
    cases: list[CuratedCase] = []
    for sample_set in snapshot["sample_sets"]:
        for slot, rows in sample_set["sample_data"]["data"].items():
            interface = ENVIRONMENT_TABS.get(slot)
            if interface is None or not rows:
                continue
            # A row's position is its id, which is the id the suggestor gives a row that has none.
            split_rows = {str(index): _withhold(row) for index, row in enumerate(rows)}
            visible_rows = [{"id": sample_id, **visible} for sample_id, (visible, _) in split_rows.items()]
            cases.append(
                CuratedCase(
                    submission_id=submission["id"],
                    sample_set_id=sample_set["id"],
                    sample_data_slot=slot,
                    interface=interface,
                    source=snapshot["source"],
                    fetched_at=snapshot["fetched_at"],
                    submission={"study_form": _only(submission["study_form"], STUDY_FORM_FIELDS)},
                    # A sample set can hold several packages. The case is one tab, so it names one.
                    sample_set={
                        "multi_omics_form": _only(sample_set["multi_omics_form"], MULTI_OMICS_FORM_FIELDS),
                        "sample_environment_form": {"packageName": [MixsExtensions[interface].value]},
                        "sample_data": {"data": {slot: visible_rows}},
                    },
                    withheld={sample_id: withheld for sample_id, (_, withheld) in split_rows.items()},
                    filled_slots=_count_filled(rows, suggestable_slots(interface)),
                )
            )
    return cases


_CASES = TypeAdapter(list[CuratedCase])


def save_cases(cases: list[CuratedCase], path: Path) -> None:
    """Write one submission's cases as a JSON list."""
    path.write_bytes(_CASES.dump_json(cases, indent=2) + b"\n")


def load_cases(directory: Path) -> list[CuratedCase]:
    """Every case in a directory written by ``just curate-submissions``."""
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No curated cases in {directory}. Run `just curate-submissions` first.")
    try:
        return [case for path in paths for case in _CASES.validate_json(path.read_bytes())]
    except ValidationError as exc:
        # Cases are rebuilt from raw/ on every run, so a file that no longer fits is a stale one.
        raise ValueError(
            f"The cases in {directory} do not match the current curation rules. Rerun `just curate-submissions`."
        ) from exc


# --- One view of a case per eval that reads them ---

# The columns of datasets/submission-metadata-prediction/eval_input_target_pairs.tsv, in order.
_STUDY_COLUMNS = {"study_name": "studyName", "description": "description", "notes": "notes"}
_SAMPLE_COLUMNS = (
    "env_broad_scale",
    "env_local_scale",
    "env_medium",
    "geo_loc_name",
    "depth",
    "ecosystem",
    "ecosystem_type",
    "ecosystem_subtype",
    "ecosystem_category",
    "specific_ecosystem",
    "analysis_type",
)


def _cell(value: Any) -> str:
    """A value as a table cell: nothing for a blank, pipes between the items of a list."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    return str(value)


def flat_rows(cases: Iterable[CuratedCase]) -> list[dict[str, str]]:
    """Every sample as a row of ``eval_input_target_pairs.tsv``, with its withheld values put back.

    The EBS and sampleData suite generators read that table and choose for themselves which
    columns reach the prompt, so they get each row as the submitter entered it.
    """
    rows: list[dict[str, str]] = []
    for case in cases:
        study = {column: _cell(case.study_form.get(field)) for column, field in _STUDY_COLUMNS.items()}
        for sample in case.samples:
            entered = {**sample, **case.withheld[sample["id"]]}
            rows.append(
                {
                    **study,
                    "sampleData": case.sample_data_slot,
                    **{column: _cell(entered.get(column)) for column in _SAMPLE_COLUMNS},
                }
            )
    return rows


def field_guidance_inputs(cases: Iterable[CuratedCase]) -> tuple[list[dict[str, Any]], dict[str, SuggestorInput]]:
    """Cases as the field guidance eval takes its input.

    Returns ground truth entries shaped like ``datasets/field-guidance/ground_truth.yaml``, and
    what the suggestor is given for each, keyed by the entry's ``submission_id``. A case whose
    submitter filled no optional slot has nothing to score against and is left out.
    """
    entries: list[dict[str, Any]] = []
    inputs: dict[str, SuggestorInput] = {}
    for case in cases:
        if not case.filled_slots:
            continue
        entries.append(
            {
                "submission_id": case.case_id,
                "study_name": _cell(case.study_form.get("studyName")),
                "package": MixsExtensions[case.interface].value,
                "expected_slots": [{"field_name": slot} for slot in case.filled_slots],
            }
        )
        inputs[case.case_id] = SuggestorInput(case.submission, case.sample_set)
    return entries, inputs

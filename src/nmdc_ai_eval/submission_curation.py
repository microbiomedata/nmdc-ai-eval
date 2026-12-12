"""Turn a submission fetched from the portal into eval cases.

A submission its submitter has already filled out carries its own answers. Using it in an eval
means deciding what a model is shown and what is kept back to score against. That takes two
steps:

* ``curate`` cuts a portal snapshot into cases. One case covers one environmental tab of one
  sample set, which is the unit the portal calls the suggestor with. A case holds the tab as its
  submitter entered it, cut down to what the suggestor reads: names, emails, ORCID iDs and
  addresses are left behind.
* Each eval takes its own view of a case (``CuratedCase.view``). The eval says what it
  withholds: the slots it scores, and any slot that gives those away. The view holds the
  ``submission`` and ``sample_set`` a suggestor pipeline takes, with those slots removed from
  every row, and the values removed, which are the eval's reference.

The answers are the submitter's, not an expert curator's. A slot a submitter left blank is not
evidence that it should stay blank, and a triad value they chose can be wrong.

The last section holds what each eval that reads cases takes from them.
"""

from __future__ import annotations

import copy
import functools
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nmdc_metadata_suggestor_ai_tool.constants import ENV_TRIAD_SLOTS, INTERFACE_CLASS_SUFFIX
from nmdc_metadata_suggestor_ai_tool.schema_context import SchemaContextBuilder
from nmdc_metadata_suggestor_ai_tool.utils.submission_parser import MixsExtensions
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from nmdc_ai_eval.suggestor_inputs import MULTI_OMICS_FORM_FIELDS, STUDY_FORM_FIELDS, SuggestorInput

# The env triad: the values the suggestor is asked for. An eval that scores them withholds them,
# and the values withheld are the reference its predictions are compared with.
TARGET_SLOTS: tuple[str, ...] = ENV_TRIAD_SLOTS

# Hints for the env triad specifically. The GOLD ecosystem path describes the same environment in
# GOLD's vocabulary, so a model that can see it has little of the triad left to work out. Withheld
# whenever the triad is, and never scored.
ENV_TRIAD_HINT_SLOTS: tuple[str, ...] = (
    "ecosystem",
    "ecosystem_category",
    "ecosystem_type",
    "ecosystem_subtype",
    "specific_ecosystem",
)


def sample_data_slot(interface: str) -> str:
    """The key a sample set files an interface's rows under: ``SoilInterface`` -> ``soil_data``."""
    words = re.findall(r"[A-Z][a-z]*", interface.removesuffix(INTERFACE_CLASS_SUFFIX))
    return "_".join(word.lower() for word in words) + "_data"


# The sample tabs the suggestor has an interface for, as ``soil_data`` -> ``SoilInterface``.
# A sample set's other tabs (JGI, EMSL, sequencing) describe handling, not the environment.
ENVIRONMENT_TABS: dict[str, str] = {sample_data_slot(extension.name): extension.name for extension in MixsExtensions}


@functools.cache
def required_slots(interface: str) -> frozenset[str]:
    """The slots an interface requires of every sample. The env triad is among them."""
    schema = SchemaContextBuilder().get_interface_schema(interface)
    return frozenset(slot.name for slot in schema.slots if slot.required)


@functools.cache
def suggestable_slots(interface: str) -> frozenset[str]:
    """The slots the suggestor can recommend for an interface.

    Its own filter decides. Required, deprecated and excluded slots never reach its prompt, so
    they have no place in the reference either.
    """
    builder = SchemaContextBuilder()
    schema = builder.filter_slots(builder.get_interface_schema(interface))
    return frozenset(slot.name for slot in schema.slots)


# --- What an eval withholds ---

# One eval's rule for what a model does not get to see: given an interface and the name of a
# column in one of its rows, whether to keep that column back. An eval keeps back what it scores,
# and whatever gives that away. The three rules below cover the suggestor's three paths. An eval
# that scores something else writes its own, for example one that also keeps back the required
# slots it grades.
Withholding = Callable[[str, str], bool]


def withhold_nothing(interface: str, slot: str) -> bool:
    """For an eval whose model reads no sample rows.

    The suggestor's recommendation pipeline is one: it reads the study, so field guidance has
    nothing to keep back from it.
    """
    return False


def withhold_env_triad(interface: str, slot: str) -> bool:
    """For an eval that scores the env triad: the triad, and the GOLD path that gives it away.

    Every other column stays, optional slots the submitter filled included. The portal sends the
    suggestor a tab's rows as filled so far, so that is what its env triad pipeline works from.
    """
    return slot in TARGET_SLOTS or slot in ENV_TRIAD_HINT_SLOTS


def withhold_env_triad_and_optional_slots(interface: str, slot: str) -> bool:
    """For an eval that scores optional slots as well as the triad, as one of the agentic path would.

    An optional slot left in view and then scored tests whether the model copies what it is
    shown. Rows keep the slots their interface requires (name, date, location, depth and so on),
    apart from the triad, and nothing else.
    """
    return withhold_env_triad(interface, slot) or slot not in required_slots(interface)


def is_filled(value: Any) -> bool:
    """Whether a submitter put anything in a cell. Blank strings and empty lists do not count."""
    if isinstance(value, str):
        return bool(value.strip())
    return value not in (None, [], {})


def _clean(value: Any) -> str:
    """A cell as text, without the leading underscores the portal's nested dropdowns leave.

    ``__temperate woodland biome [ENVO:01000221]`` is how the portal stores a term picked two
    levels down. The underscores are layout, not part of the term.
    """
    return str(value).strip().lstrip("_").strip()


@dataclass(frozen=True)
class CaseView:
    """A case as one eval shows it to a model, and what that eval kept back.

    ``submission`` and ``sample_set`` are the two objects a suggestor pipeline takes, in the
    portal's own shape. ``samples`` is the tab's rows as they sit inside the sample set.

    ``withheld`` is what was removed from each row, keyed by the row's ``id``. It is the eval's
    reference, not an answer key: the submitter chose one level of detail for the env triad, and
    a broader or a more specific term for the same environment is not necessarily wrong.
    """

    submission: dict[str, Any]
    sample_set: dict[str, Any]
    samples: list[dict[str, Any]]
    withheld: dict[str, dict[str, str]]

    def triad(self, sample_id: str) -> dict[str, str] | None:
        """A sample's withheld env triad, or None when the submitter left any of it blank.

        Also None for every sample of a view that does not withhold the triad.
        """
        withheld = self.withheld[sample_id]
        if any(slot not in withheld for slot in TARGET_SLOTS):
            return None
        return {slot: withheld[slot] for slot in TARGET_SLOTS}


class CuratedCase(BaseModel):
    """One environmental tab of one sample set, as its submitter entered it.

    A case holds the submitter's answers, so it does not go to a model as it is. An eval takes a
    ``view`` of it, which is the only way to get the objects a suggestor pipeline takes.
    """

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    sample_set_id: str
    sample_data_slot: str
    interface: str
    source: str
    fetched_at: str
    study_form: dict[str, Any]
    multi_omics_form: dict[str, Any]
    rows: list[dict[str, Any]]

    @property
    def case_id(self) -> str:
        """Unique across cases: a submission can hold the same tab in more than one sample set."""
        return f"{self.submission_id}/{self.sample_set_id}/{self.sample_data_slot}"

    @property
    def filled_slots(self) -> dict[str, int]:
        """Each optional slot the submitter gave a value for, with the number of rows that have one.

        Field guidance sees the study and never the samples, so this is its reference. Only slots
        the suggestor can recommend count.
        """
        return _count_filled(self.rows, suggestable_slots(self.interface))

    def view(self, withholding: Withholding) -> CaseView:
        """This case as an eval shows it to a model, and what that eval keeps back to score against.

        The view is a copy, so an eval can change what it shows without changing the case.
        """
        samples: list[dict[str, Any]] = []
        withheld: dict[str, dict[str, str]] = {}
        for row in copy.deepcopy(self.rows):
            kept_back = {slot for slot in row if slot != "id" and withholding(self.interface, slot)}
            samples.append({slot: value for slot, value in row.items() if slot not in kept_back})
            # A blank cell is not an answer, so it is not part of the reference.
            withheld[row["id"]] = {
                slot: _clean(value) for slot, value in row.items() if slot in kept_back and is_filled(value)
            }
        return CaseView(
            submission={"study_form": copy.deepcopy(self.study_form)},
            # A sample set can hold several packages. The case is one tab, so it names one.
            sample_set={
                "multi_omics_form": copy.deepcopy(self.multi_omics_form),
                "sample_environment_form": {"packageName": [MixsExtensions[self.interface].value]},
                "sample_data": {"data": {self.sample_data_slot: samples}},
            },
            samples=samples,
            withheld=withheld,
        )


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
    """Cut one portal snapshot into a case per environmental tab that has sample rows."""
    submission = snapshot["submission"]
    cases: list[CuratedCase] = []
    for sample_set in snapshot["sample_sets"]:
        for slot, rows in sample_set["sample_data"]["data"].items():
            interface = ENVIRONMENT_TABS.get(slot)
            if interface is None or not rows:
                continue
            cases.append(
                CuratedCase(
                    submission_id=submission["id"],
                    sample_set_id=sample_set["id"],
                    sample_data_slot=slot,
                    interface=interface,
                    source=snapshot["source"],
                    fetched_at=snapshot["fetched_at"],
                    study_form=_only(submission["study_form"], STUDY_FORM_FIELDS),
                    multi_omics_form=_only(sample_set["multi_omics_form"], MULTI_OMICS_FORM_FIELDS),
                    # A row's position is its id, which is the id the suggestor gives a row that has none.
                    rows=[{"id": str(index), **row} for index, row in enumerate(rows)],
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


# --- What each eval that reads cases takes from them ---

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
    """Every sample as a row of ``eval_input_target_pairs.tsv``, with the values the submitter entered.

    The EBS and sampleData suite generators read that table and choose for themselves which
    columns reach the prompt, so they get the env triad and the GOLD path too. Those are taken
    from the env triad view's ``withheld``, where the dropdown underscores are already gone.
    """
    rows: list[dict[str, str]] = []
    for case in cases:
        study = {column: _cell(case.study_form.get(field)) for column, field in _STUDY_COLUMNS.items()}
        view = case.view(withhold_env_triad)
        for sample in view.samples:
            entered = {**sample, **view.withheld[sample["id"]]}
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
        filled_slots = case.filled_slots
        if not filled_slots:
            continue
        entries.append(
            {
                "submission_id": case.case_id,
                "study_name": _cell(case.study_form.get("studyName")),
                "package": MixsExtensions[case.interface].value,
                "expected_slots": [{"field_name": slot} for slot in filled_slots],
            }
        )
        view = case.view(withhold_nothing)
        inputs[case.case_id] = SuggestorInput(view.submission, view.sample_set)
    return entries, inputs

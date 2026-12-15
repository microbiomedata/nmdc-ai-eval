"""The phyllosphere study as a supplement-driven env triad test case (issue 143).

Study ``nmdc:sty-11-e4yb9z58``, "Seasonal activities of the phyllosphere
microbiome of perennial crops", 192 biosamples. Its publication DOI serves
twelve supplements through Europe PMC, and one of them
(``41467_2023_36515_MOESM4_ESM.csv``) is a per-sample table carrying the
authors' own env triad. Its award DOI resolves to a funding record with nothing
to fetch. That pair is why the study was chosen: one DOI yields files, the other
yields nothing, and the files carry values the model can be scored against.

Everything specific to this case lives here: the identifiers, the fixture
loaders, the submission and sample set objects the pipeline needs, and the two
references. ``run_supplement_eval.py`` beside it calls the model and scores
the arms.

Snapshot provenance: ``README.md`` in this directory.
"""

import csv
import io
import json
from pathlib import Path
from typing import Any

from nmdc_metadata_suggestor_ai_tool.constants import ENV_TRIAD_SLOTS
from nmdc_metadata_suggestor_ai_tool.models.supplement import SupplementFile

from nmdc_ai_eval.env_triad_scoring import (
    Reference,
    reference_from_biosamples,
    reference_from_rows,
    rekey_reference,
)
from nmdc_ai_eval.suggestor_inputs import SuggestorInput

STUDY_ID = "nmdc:sty-11-e4yb9z58"
PUBLICATION_DOI = "10.1038/s41467-023-36515-y"
AWARD_DOI = "10.46936/10.25585/60000818"
INTERFACE = "plant-associated"
SUPPLEMENT_REFERENCE_FILE = "41467_2023_36515_MOESM4_ESM.csv"
SUPPLEMENT_SAMPLE_COLUMN = "sample_name"

DATA = Path(__file__).resolve().parent / "data"
STUDY_FIXTURE = DATA / "phyllosphere_study.json"
BIOSAMPLES_FIXTURE = DATA / "phyllosphere_biosamples.json"


def load_study(path: Path = STUDY_FIXTURE) -> dict[str, Any]:
    """The study record as the NMDC API returned it on 2026-09-11."""
    with path.open() as f:
        study: dict[str, Any] = json.load(f)
        return study


def load_biosamples(path: Path = BIOSAMPLES_FIXTURE) -> list[dict[str, Any]]:
    """The 192 biosample records, in the API's order, triads still attached."""
    with path.open() as f:
        resources: list[dict[str, Any]] = json.load(f)["resources"]
        return resources


def suggestor_inputs_for(
    study: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    notes: str | None = None,
) -> SuggestorInput:
    """Submission and sample set objects in the portal shape suggestor 1.4+ expects.

    Going through the pipeline's submission path makes it fetch the publication
    abstract itself, exactly as it would for a real submission, and exercises
    the award DOI routing the ticket asks about. ``notes`` carries optional
    free-text study context (such as formatted supplementary tables), since
    suggestor 1.4.0 removed the pipeline's ``study_context`` parameter.
    """
    study_form: dict[str, Any] = {
        "studyName": study["name"],
        "description": study["description"],
        "publicationDois": [{"value": PUBLICATION_DOI, "provider": None}],
    }
    if notes:
        study_form["notes"] = notes
    return SuggestorInput(
        submission={"study_form": study_form},
        sample_set={
            "multi_omics_form": {"awardDois": [{"value": AWARD_DOI, "provider": "jgi"}]},
            "sample_environment_form": {"packageName": [INTERFACE]},
            # Suggestor 1.4.1's get_samples() looks up f"{interface_value}_data"
            # ("plant-associated_data") rather than the portal's "plant_associated_data".
            "sample_data": {"data": {f"{INTERFACE}_data": list(samples)}},
        },
    )


def strip_triad(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copies of *samples* with the env triad removed, so the model must supply it."""
    stripped = []
    for sample in samples:
        copy = dict(sample)
        for slot in ENV_TRIAD_SLOTS:
            copy.pop(slot, None)
        stripped.append(copy)
    return stripped


def nmdc_reference(samples: list[dict[str, Any]]) -> Reference:
    """The triad currently stored in NMDC, keyed by biosample id."""
    return reference_from_biosamples(samples)


def supplement_reference(files: list[SupplementFile], samples: list[dict[str, Any]]) -> tuple[Reference, list[str]]:
    """The authors' triad from the supplement table, keyed by biosample id.

    The table keys on ``sample_name``, which equals the biosample ``name`` (and
    ``samp_name``). Returns the reference and the ids of samples with no row.

    Raises:
        ValueError: when the table is not among *files* or was not inlined.
    """
    table = next((f for f in files if f.filename == SUPPLEMENT_REFERENCE_FILE), None)
    if table is None or not table.text:
        raise ValueError(f"{SUPPLEMENT_REFERENCE_FILE} was not among the retrieved supplements")
    rows = list(csv.DictReader(io.StringIO(table.text)))
    by_name = reference_from_rows(rows, id_column=SUPPLEMENT_SAMPLE_COLUMN)
    name_to_id = {str(sample.get("name") or sample.get("samp_name")): str(sample["id"]) for sample in samples}
    reference = rekey_reference(by_name, name_to_id)
    unmatched = [str(sample["id"]) for sample in samples if str(sample["id"]) not in reference]
    return reference, unmatched

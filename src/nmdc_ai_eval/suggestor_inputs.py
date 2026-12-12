"""What the suggestor's pipelines take as input.

Since suggestor 1.4.0 a pipeline takes two objects in the submission portal's own shape, where it
used to take one ``metadata_submission`` document:

* ``submission``, read for its ``study_form``.
* ``sample_set``, read for its ``multi_omics_form``, its ``sample_environment_form.packageName``
  and the sample rows under ``sample_data.data``.

The field names below are the parts of the two forms the suggestor reads (its
``get_submission_fields`` and ``get_sample_set_fields``). An eval that trims its own input uses
them to carry what the suggestor reads and nothing else.
"""

from typing import Any, NamedTuple

STUDY_FORM_FIELDS = (
    "studyName",
    "description",
    "notes",
    "dataDois",
    "publicationDois",
    "GOLDStudyId",
    "NCBIBioProjectId",
)

# Each section maps a protocol's role to its name, description and DOI.
PROTOCOL_SECTIONS = (
    "mpProtocols",
    "mbProtocols",
    "mbGcProtocols",
    "lipProtocols",
    "nomProtocols",
    "nomLcProtocols",
)
MULTI_OMICS_FORM_FIELDS = ("JGIStudyId", "awardDois", *PROTOCOL_SECTIONS)


class SuggestorInput(NamedTuple):
    """The ``submission_object`` and ``sample_set_object`` a suggestor pipeline is called with."""

    submission: dict[str, Any]
    sample_set: dict[str, Any]


def from_legacy_document(document: dict[str, Any]) -> SuggestorInput:
    """Split a ``metadata_submission`` document, the shape before 1.4.0, into the two objects.

    The field guidance submissions in MongoDB are stored this way: one document per submission,
    sample rows included.

    Raises:
        ValueError: when the document has no ``metadata_submission``. Splitting it anyway would
            hand the suggestor an empty study, and an eval would score that without complaint.
    """
    if "metadata_submission" not in document:
        raise ValueError(
            f"Submission {document.get('id')} has no metadata_submission, so it is not a pre-1.4 document."
        )
    legacy = document["metadata_submission"]
    return SuggestorInput(
        submission={"study_form": legacy.get("studyForm", {})},
        sample_set={
            "multi_omics_form": legacy.get("multiOmicsForm", {}),
            "sample_environment_form": {"packageName": legacy.get("packageName", [])},
            "sample_data": {"data": legacy.get("sampleData", {})},
        },
    )

"""Tests for splitting a pre-1.4 submission document into what the suggestor now takes."""

from typing import Any

import pytest
from nmdc_metadata_suggestor_ai_tool.utils.submission_parser import get_samples, get_submission_fields

from nmdc_ai_eval.suggestor_inputs import from_legacy_document

SOIL_ROWS = [{"samp_name": "plot-1", "ph": "6.5"}, {"samp_name": "plot-2"}]

# One submission as MongoDB's nmdc_submissions holds it. Made up.
LEGACY_DOCUMENT: dict[str, Any] = {
    "_id": "mongo-object-id",
    "id": "11111111-1111-4111-8111-111111111111",
    "metadata_submission": {
        "studyForm": {
            "studyName": "Fertilizer and the soil microbiome",
            "piEmail": "pat@example.org",
            "description": "Nitrogen fertilizer was applied to replicated field plots.",
            "notes": "Sampled in June.",
            "dataDois": [{"value": "10.1234/data", "provider": "ess-dive"}],
            "publicationDois": [{"value": "10.1234/paper", "provider": None}],
            "GOLDStudyId": "Gs0000001",
        },
        "multiOmicsForm": {
            "JGIStudyId": "500001",
            "awardDois": [{"value": "10.46936/award", "provider": "emsl"}],
            "mpProtocols": {
                "sampleProtocol": {
                    "name": "Protein extraction",
                    "description": "Bead beating, then precipitation.",
                    "doi": "10.17504/protocols.io.example",
                }
            },
        },
        "packageName": ["soil"],
        "templates": ["soil"],
        "sampleData": {"soil_data": SOIL_ROWS},
    },
}


def test_the_suggestor_reads_everything_it_used_to_from_a_split_document() -> None:
    submission, sample_set = from_legacy_document(LEGACY_DOCUMENT)

    parsed = get_submission_fields(submission_object=submission, sample_set_object=sample_set)
    expected = {
        "description": "Nitrogen fertilizer was applied to replicated field plots.",
        "notes": "Sampled in June.",
        "study_name": "Fertilizer and the soil microbiome",
        "dois": [
            {"value": "10.1234/data", "provider": "ess-dive"},
            {"value": "10.1234/paper", "provider": None},
            {"value": "10.46936/award", "provider": "emsl"},
            {"value": "10.17504/protocols.io.example", "provider": None},
        ],
        "gold_study_id": "Gs0000001",
        "jgi_study_id": "500001",
        "protocol_descs": ["Bead beating, then precipitation."],
        "protocol_names": ["Protein extraction"],
        "mixs_extensions": ["SoilInterface"],
    }
    # These are the nine fields the pre-1.4 parser returned. Later versions may add to them.
    assert {field: parsed[field] for field in expected} == expected
    assert get_samples(sample_set, "soil") == SOIL_ROWS


def test_a_form_the_document_lacks_reaches_the_suggestor_as_an_empty_one() -> None:
    submission, sample_set = from_legacy_document({"metadata_submission": {"studyForm": {"studyName": "Old"}}})

    parsed = get_submission_fields(submission_object=submission, sample_set_object=sample_set)
    assert parsed["study_name"] == "Old"
    assert (parsed["dois"], parsed["mixs_extensions"]) == ([], [])
    assert get_samples(sample_set, "soil") == []


def test_a_document_in_another_shape_is_refused_rather_than_read_as_an_empty_study() -> None:
    """What the portal returns today: the study form at the top level and no metadata_submission."""
    current_shape = {"id": "11111111-1111-4111-8111-111111111111", "study_form": {"studyName": "New"}}

    with pytest.raises(ValueError, match="11111111-1111-4111-8111-111111111111 has no metadata_submission"):
        from_legacy_document(current_shape)

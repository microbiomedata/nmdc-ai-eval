"""Tests for the phyllosphere test case: the snapshot, suggestor inputs, references, and arm runner."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nmdc_metadata_suggestor_ai_tool.models.supplement import SupplementFile, SupplementKind
from nmdc_metadata_suggestor_ai_tool.utils import build_submission_context as suggestor_submission_context
from nmdc_metadata_suggestor_ai_tool.utils.submission_parser import get_samples, get_submission_fields

sys.path.insert(0, str(Path(__file__).parent.parent / "datasets" / "supplement-triad"))
import phyllosphere  # noqa: E402
import run_supplement_eval  # noqa: E402


def test_snapshot_loads_with_192_biosamples_of_the_study() -> None:
    study = phyllosphere.load_study()
    samples = phyllosphere.load_biosamples()
    assert study["id"] == phyllosphere.STUDY_ID
    assert len(samples) == 192
    assert all(phyllosphere.STUDY_ID in s["associated_studies"] for s in samples)
    dois = {d["doi_value"] for d in study["associated_dois"]}
    assert dois == {f"doi:{phyllosphere.PUBLICATION_DOI}", f"doi:{phyllosphere.AWARD_DOI}"}


def test_suggestor_inputs_parse_to_both_dois_the_interface_and_samples() -> None:
    study = phyllosphere.load_study()
    stripped = phyllosphere.strip_triad(phyllosphere.load_biosamples()[:2])
    inputs = phyllosphere.suggestor_inputs_for(study, stripped)

    parsed = get_submission_fields(submission_object=inputs.submission, sample_set_object=inputs.sample_set)
    assert parsed["mixs_extensions"] == ["PlantAssociatedInterface"]
    assert [d["value"] for d in parsed["dois"]] == [
        phyllosphere.PUBLICATION_DOI,
        phyllosphere.AWARD_DOI,
    ]
    assert parsed["study_name"].startswith("Seasonal activities")
    assert parsed["notes"] is None
    assert get_samples(inputs.sample_set, phyllosphere.INTERFACE) == stripped


def test_suggestor_inputs_carry_supplement_notes_when_given() -> None:
    study = phyllosphere.load_study()
    inputs = phyllosphere.suggestor_inputs_for(study, [], notes="Supplementary file MOESM4_ESM.csv")

    parsed = get_submission_fields(submission_object=inputs.submission, sample_set_object=inputs.sample_set)
    assert parsed["notes"] == "Supplementary file MOESM4_ESM.csv"


def test_run_arm_runs_suggestor_pipeline_with_and_without_supplement_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    study = phyllosphere.load_study()
    stripped = phyllosphere.strip_triad(phyllosphere.load_biosamples()[:2])
    sample_id = str(stripped[0]["id"])

    canned_answer = json.dumps(
        {
            "metadata_fields": [
                {
                    "id": sample_id,
                    "field_name": "env_broad_scale",
                    "value": "terrestrial biome [ENVO:00000446]",
                    "reason": "field-grown perennial crops",
                }
            ]
        }
    )
    sent_by_call: list[list[Any]] = []

    def generate_content(*, model: str, contents: list[Any], config: Any) -> SimpleNamespace:
        sent_by_call.append(list(contents))
        return SimpleNamespace(text=canned_answer, usage_metadata=None)

    fake_client: Any = SimpleNamespace(
        access_provider="gcp",
        model="not-a-real-model",
        client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )

    asked_dois: list[str] = []

    def fake_doi_lookup(doi: str, **_: Any) -> SimpleNamespace:
        asked_dois.append(doi)
        return SimpleNamespace(context=f"Abstract of {doi}.", publication_urls=[])

    monkeypatch.setattr(suggestor_submission_context, "get_doi_description_or_abstract", fake_doi_lookup)

    pub_inputs = phyllosphere.suggestor_inputs_for(study, stripped)
    pub_out, _, pub_errors = run_supplement_eval.run_arm(
        "publication", fake_client, pub_inputs.submission, pub_inputs.sample_set, chunk_size=2
    )
    supp_marker = "Supplementary file 41467_2023_36515_MOESM4_ESM.csv"
    supp_inputs = phyllosphere.suggestor_inputs_for(study, stripped, notes=supp_marker)
    supp_out, _, supp_errors = run_supplement_eval.run_arm(
        "publication+supplements",
        fake_client,
        supp_inputs.submission,
        supp_inputs.sample_set,
        chunk_size=2,
    )

    assert pub_errors == []
    assert supp_errors == []
    assert len(sent_by_call) == 2
    assert [f.id for f in pub_out.metadata_fields] == [sample_id]
    assert [f.id for f in supp_out.metadata_fields] == [sample_id]
    assert asked_dois == [
        phyllosphere.PUBLICATION_DOI,
        phyllosphere.AWARD_DOI,
        phyllosphere.PUBLICATION_DOI,
        phyllosphere.AWARD_DOI,
    ]

    pub_prompt = "\n".join(str(m) for m in sent_by_call[0])
    supp_prompt = "\n".join(str(m) for m in sent_by_call[1])
    for s in stripped:
        assert str(s["id"]) in pub_prompt
        assert str(s["id"]) in supp_prompt
    assert supp_marker not in pub_prompt
    assert supp_marker in supp_prompt


def test_strip_triad_removes_only_the_three_slots_and_leaves_the_input_alone() -> None:
    samples = phyllosphere.load_biosamples()[:2]
    stripped = phyllosphere.strip_triad(samples)
    for original, copy in zip(samples, stripped, strict=True):
        assert not {"env_broad_scale", "env_local_scale", "env_medium"} & copy.keys()
        assert copy["id"] == original["id"]
        assert "env_medium" in original


def test_nmdc_reference_carries_the_stored_curies_as_is() -> None:
    reference = phyllosphere.nmdc_reference(phyllosphere.load_biosamples())
    assert len(reference) == 192
    first = next(iter(reference.values()))
    # Stored as written in NMDC, label/CURIE mismatch included; scoring is on the CURIE.
    assert first["env_broad_scale"][0].curie == "ENVO:01001442"


def supplement_table(rows: str) -> SupplementFile:
    header = "sample_name,env_broad_scale,env_local_scale,env_medium\n"
    return SupplementFile(
        filename=phyllosphere.SUPPLEMENT_REFERENCE_FILE,
        kind=SupplementKind.TABULAR,
        text=header + rows,
    )


def test_supplement_reference_joins_sample_name_to_biosample_id() -> None:
    samples = phyllosphere.load_biosamples()[:3]
    table = supplement_table(
        f"{samples[0]['name']},Terrestrial Biome [ENVO_00000446],Area of cropland [ENVO_01000892],"
        "agricultural soil [ENVO_00002259] | plant matter [ENVO_01001121]\n"
        f"{samples[1]['name']},Terrestrial Biome [ENVO_00000446],,\n"
        "NOT_A_SAMPLE,x [ENVO_00000001],,\n"
    )
    reference, unmatched = phyllosphere.supplement_reference([table], samples)
    assert set(reference) == {samples[0]["id"], samples[1]["id"]}
    assert unmatched == [samples[2]["id"]]
    medium = reference[samples[0]["id"]]["env_medium"]
    assert [t.curie for t in medium] == ["ENVO:00002259", "ENVO:01001121"]
    assert reference[samples[1]["id"]]["env_medium"] == []


def test_supplement_reference_requires_the_inlined_table() -> None:
    other = SupplementFile(filename="other.csv", kind=SupplementKind.TABULAR, text="a,b\n")
    with pytest.raises(ValueError, match=phyllosphere.SUPPLEMENT_REFERENCE_FILE):
        phyllosphere.supplement_reference([other], [])

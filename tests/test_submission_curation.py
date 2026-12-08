"""Tests for curating a portal snapshot into eval cases. No network and no model calls."""

import csv
import json
from pathlib import Path

import pytest
from nmdc_metadata_suggestor_ai_tool.schema_context import get_schema_view
from nmdc_metadata_suggestor_ai_tool.utils.submission_parser import (
    MixsExtensions,
    get_samples,
    get_submission_fields,
)

from nmdc_ai_eval.submission_curation import (
    ENVIRONMENT_TABS,
    WITHHELD_SLOTS,
    CuratedCase,
    curate,
    field_guidance_inputs,
    flat_rows,
    is_filled,
    load_cases,
    sample_data_slot,
    save_cases,
)
from tests.portal_snapshot import PERSONAL_DETAILS, SOIL_SET_ID, SUBMISSION_ID, WATER_SET_ID, snapshot

EVAL_TABLE = (
    Path(__file__).parent.parent / "datasets" / "submission-metadata-prediction" / "eval_input_target_pairs.tsv"
)


@pytest.fixture(scope="module")
def cases() -> list[CuratedCase]:
    return curate(snapshot())


@pytest.fixture(scope="module")
def soil(cases: list[CuratedCase]) -> CuratedCase:
    return cases[0]


def test_sample_data_slot_follows_the_portal_naming() -> None:
    assert sample_data_slot("SoilInterface") == "soil_data"
    assert sample_data_slot("HcrFluidsSwabsInterface") == "hcr_fluids_swabs_data"


def test_environment_tabs_agree_with_the_submission_schema() -> None:
    """The tab key is derived from the interface name; the schema is where the portal's keys come from."""
    interfaces = {extension.name for extension in MixsExtensions}
    in_schema = {
        slot.name: slot.range
        for slot in get_schema_view().class_induced_slots("SampleData")
        if slot.range in interfaces
    }
    assert in_schema  # the schema still files rows under SampleData
    assert {tab: ENVIRONMENT_TABS[tab] for tab in in_schema} == in_schema


def test_is_filled_treats_blank_text_and_empty_lists_as_empty() -> None:
    assert [is_filled(value) for value in ("", "  ", None, [], "soil", 0, ["x"])] == [
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]


def test_one_case_per_environmental_tab_that_has_rows(cases: list[CuratedCase]) -> None:
    """The JGI tab is not environmental and the sediment tab is empty, so neither becomes a case."""
    assert [(case.sample_set_id, case.sample_data_slot, case.interface) for case in cases] == [
        (SOIL_SET_ID, "soil_data", "SoilInterface"),
        (WATER_SET_ID, "water_data", "WaterInterface"),
    ]
    assert cases[0].case_id == f"{SUBMISSION_ID}/{SOIL_SET_ID}/soil_data"
    assert {case.source for case in cases} == {"https://example.invalid"}


def test_a_case_holds_a_submission_and_a_sample_set_in_the_portals_shape(cases: list[CuratedCase]) -> None:
    soil, water = cases
    assert set(soil.submission) == {"study_form"}
    assert set(soil.sample_set) == {"multi_omics_form", "sample_environment_form", "sample_data"}
    assert soil.sample_set["sample_data"] == {"data": {"soil_data": soil.samples}}
    # The water sample set lists two packages; its water case names the one it covers.
    assert water.sample_set["sample_environment_form"] == {"packageName": ["water"]}


def test_samples_keep_their_position_as_id_and_lose_the_withheld_slots(soil: CuratedCase) -> None:
    assert [sample["id"] for sample in soil.samples] == ["0", "1"]
    for sample in soil.samples:
        assert not set(WITHHELD_SLOTS) & sample.keys()
    assert soil.samples[0]["samp_name"] == "plot-1"
    assert soil.samples[0]["ph"] == "6.5"


def test_withheld_values_lose_dropdown_underscores_and_blank_cells_are_not_answers(soil: CuratedCase) -> None:
    assert soil.withheld["0"] == {
        "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "env_medium": "farm soil [ENVO:00005749]",
        "ecosystem": "Environmental",
        "ecosystem_category": "Terrestrial",
    }
    assert "env_medium" not in soil.withheld["1"]


def test_triad_is_none_when_the_submitter_left_any_of_it_blank(soil: CuratedCase) -> None:
    assert soil.triad("0") == {
        "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "env_medium": "farm soil [ENVO:00005749]",
    }
    assert soil.triad("1") is None


def test_filled_slots_counts_only_slots_the_suggestor_can_recommend(soil: CuratedCase) -> None:
    """depth is required, ecosystem is excluded and not_a_schema_slot is unknown: none can be suggested."""
    assert soil.filled_slots == {"ph": 1, "tot_nitro_content": 2}


def test_a_case_carries_nothing_that_identifies_a_person(cases: list[CuratedCase]) -> None:
    for case in cases:
        text = case.model_dump_json()
        assert [detail for detail in PERSONAL_DETAILS if detail in text] == []


def test_the_suggestor_parses_a_case_exactly_as_it_parses_the_whole_submission(soil: CuratedCase) -> None:
    """A case keeps only the fields the suggestor reads. If it starts reading another, this fails."""
    raw = snapshot()
    parsed = get_submission_fields(soil.submission, soil.sample_set)
    assert parsed == get_submission_fields(raw["submission"], raw["sample_sets"][0])
    assert parsed["mixs_extensions"] == ["SoilInterface"]
    assert (parsed["gold_study_id"], parsed["ncbi_bio_project"], parsed["jgi_study_id"]) == (
        "Gs0000001",
        "PRJNA000001",
        "500001",
    )
    assert [doi["value"] for doi in parsed["dois"]] == [
        "10.1234/data",
        "10.1234/paper",
        "10.46936/award",
        "10.17504/protocols.io.example",
    ]
    assert parsed["protocol_names"] == ["Protein extraction"]


def test_the_suggestor_finds_a_soil_cases_rows_in_its_sample_set(soil: CuratedCase) -> None:
    assert get_samples(soil.sample_set, "soil") == soil.samples


def test_cases_survive_a_round_trip_through_files(cases: list[CuratedCase], tmp_path: Path) -> None:
    save_cases(cases[:1], tmp_path / "a.json")
    save_cases(cases[1:], tmp_path / "b.json")
    assert load_cases(tmp_path) == cases


def test_load_cases_says_how_to_make_them(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="just curate-submissions"):
        load_cases(tmp_path)


def test_load_cases_says_to_recurate_when_a_file_was_written_under_other_rules(
    soil: CuratedCase, tmp_path: Path
) -> None:
    """A case from before the suggestor took a submission and a sample set held the study as one object."""
    stale = soil.model_dump(exclude={"submission", "sample_set"}) | {"submission_object": {}, "samples": []}
    (tmp_path / "stale.json").write_text(json.dumps([stale]))
    with pytest.raises(ValueError, match="Rerun `just curate-submissions`"):
        load_cases(tmp_path)


def test_flat_rows_have_the_eval_table_columns_and_the_values_the_submitter_entered(
    cases: list[CuratedCase],
) -> None:
    with EVAL_TABLE.open(newline="") as table:
        columns = next(csv.reader(table, delimiter="\t"))
    rows = flat_rows(cases)
    assert [list(row) for row in rows] == [columns] * 3
    assert rows[0] == {
        "study_name": "Fertilizer and the soil microbiome",
        "description": "Nitrogen fertilizer was applied to replicated field plots.",
        "notes": "Sampled in June.",
        "sampleData": "soil_data",
        "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "env_medium": "farm soil [ENVO:00005749]",
        "geo_loc_name": "USA: Michigan, Delton",
        "depth": "0 - 0.1",
        "ecosystem": "Environmental",
        "ecosystem_type": "",
        "ecosystem_subtype": "",
        "ecosystem_category": "Terrestrial",
        "specific_ecosystem": "",
        "analysis_type": "metagenomics",
    }
    assert rows[1]["env_medium"] == ""
    assert rows[1]["analysis_type"] == "metagenomics|metatranscriptomics"
    assert rows[2]["sampleData"] == "water_data"


def test_field_guidance_inputs_pair_the_filled_slots_with_the_study_and_skip_cases_without_any(
    cases: list[CuratedCase], soil: CuratedCase
) -> None:
    """The water case's submitter filled only required slots, so there is nothing to score it on."""
    entries, inputs = field_guidance_inputs(cases)
    assert entries == [
        {
            "submission_id": soil.case_id,
            "study_name": "Fertilizer and the soil microbiome",
            "package": "soil",
            "expected_slots": [{"field_name": "ph"}, {"field_name": "tot_nitro_content"}],
        }
    ]
    assert inputs == {soil.case_id: (soil.submission, soil.sample_set)}

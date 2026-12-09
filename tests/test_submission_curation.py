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
    ENV_TRIAD_HINT_SLOTS,
    ENVIRONMENT_TABS,
    TARGET_SLOTS,
    CuratedCase,
    Withholding,
    curate,
    field_guidance_inputs,
    flat_rows,
    is_filled,
    load_cases,
    required_slots,
    sample_data_slot,
    save_cases,
    withhold_env_triad,
    withhold_env_triad_and_optional_slots,
    withhold_nothing,
)
from tests.portal_snapshot import PERSONAL_DETAILS, SOIL_SET_ID, SUBMISSION_ID, WATER_SET_ID, snapshot

EVAL_TABLE = (
    Path(__file__).parent.parent / "datasets" / "submission-metadata-prediction" / "eval_input_target_pairs.tsv"
)

RULES = [withhold_nothing, withhold_env_triad, withhold_env_triad_and_optional_slots]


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


# --- A case ---


def test_one_case_per_environmental_tab_that_has_rows(cases: list[CuratedCase]) -> None:
    """The JGI tab is not environmental and the sediment tab is empty, so neither becomes a case."""
    assert [(case.sample_set_id, case.sample_data_slot, case.interface) for case in cases] == [
        (SOIL_SET_ID, "soil_data", "SoilInterface"),
        (WATER_SET_ID, "water_data", "WaterInterface"),
    ]
    assert cases[0].case_id == f"{SUBMISSION_ID}/{SOIL_SET_ID}/soil_data"
    assert {case.source for case in cases} == {"https://example.invalid"}


def test_a_case_holds_its_rows_as_the_submitter_entered_them_with_their_position_as_id(soil: CuratedCase) -> None:
    entered = snapshot()["sample_sets"][0]["sample_data"]["data"]["soil_data"]
    assert soil.rows == [{"id": "0", **entered[0]}, {"id": "1", **entered[1]}]
    # Nothing is withheld yet and nothing is cleaned: the answers and the dropdown underscores are there.
    assert soil.rows[0]["env_broad_scale"] == "__temperate woodland biome [ENVO:01000221]"


def test_a_case_cannot_reach_a_pipeline_without_a_view() -> None:
    """A case has no ``submission`` or ``sample_set`` of its own to pass on with the answers in."""
    assert set(CuratedCase.model_fields) == {
        "submission_id",
        "sample_set_id",
        "sample_data_slot",
        "interface",
        "source",
        "fetched_at",
        "study_form",
        "multi_omics_form",
        "rows",
    }


def test_filled_slots_counts_only_slots_the_suggestor_can_recommend(soil: CuratedCase) -> None:
    """depth is required, ecosystem is excluded and not_a_schema_slot is unknown: none can be suggested."""
    assert soil.filled_slots == {"ph": 1, "tot_nitro_content": 2}


def test_a_case_carries_nothing_that_identifies_a_person(cases: list[CuratedCase]) -> None:
    for case in cases:
        text = case.model_dump_json()
        assert [detail for detail in PERSONAL_DETAILS if detail in text] == []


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
    """A case from when every eval shared one withholding held its rows with the triad already gone."""
    stale = soil.model_dump(exclude={"study_form", "multi_omics_form", "rows"}) | {
        "submission": {},
        "sample_set": {},
        "withheld": {},
        "filled_slots": {},
    }
    (tmp_path / "stale.json").write_text(json.dumps([stale]))
    with pytest.raises(ValueError, match="Rerun `just curate-submissions`"):
        load_cases(tmp_path)


# --- What an eval withholds ---


def test_a_view_holds_a_submission_and_a_sample_set_in_the_portals_shape(cases: list[CuratedCase]) -> None:
    soil_view, water_view = (case.view(withhold_env_triad) for case in cases)
    assert set(soil_view.submission) == {"study_form"}
    assert set(soil_view.sample_set) == {"multi_omics_form", "sample_environment_form", "sample_data"}
    assert soil_view.sample_set["sample_data"] == {"data": {"soil_data": soil_view.samples}}
    # The water sample set lists two packages; its water case names the one it covers.
    assert water_view.sample_set["sample_environment_form"] == {"packageName": ["water"]}


def test_withholding_nothing_shows_every_row_as_entered_and_leaves_no_reference(soil: CuratedCase) -> None:
    view = soil.view(withhold_nothing)
    assert view.samples == soil.rows
    assert view.withheld == {"0": {}, "1": {}}
    assert view.triad("0") is None


def test_withholding_the_env_triad_removes_it_and_the_gold_path_and_leaves_the_rest(soil: CuratedCase) -> None:
    view = soil.view(withhold_env_triad)
    assert [sample["id"] for sample in view.samples] == ["0", "1"]
    for sample in view.samples:
        assert not set(TARGET_SLOTS + ENV_TRIAD_HINT_SLOTS) & sample.keys()
    # An optional slot the submitter filled stays: the env triad eval does not score it.
    assert view.samples[0]["samp_name"] == "plot-1"
    assert view.samples[0]["ph"] == "6.5"


def test_withheld_values_lose_dropdown_underscores_and_blank_cells_are_not_answers(soil: CuratedCase) -> None:
    view = soil.view(withhold_env_triad)
    assert view.withheld["0"] == {
        "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "env_medium": "farm soil [ENVO:00005749]",
        "ecosystem": "Environmental",
        "ecosystem_category": "Terrestrial",
    }
    assert "env_medium" not in view.withheld["1"]


def test_triad_is_none_when_the_submitter_left_any_of_it_blank(soil: CuratedCase) -> None:
    view = soil.view(withhold_env_triad)
    assert view.triad("0") == {
        "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "env_medium": "farm soil [ENVO:00005749]",
    }
    assert view.triad("1") is None


def test_soil_requires_the_triad_and_where_and_when_but_no_measurement() -> None:
    required = required_slots("SoilInterface")
    assert {*TARGET_SLOTS, "samp_name", "collection_date", "geo_loc_name", "lat_lon", "depth"} <= required
    assert not {"ph", "tot_nitro_content", *ENV_TRIAD_HINT_SLOTS} & required


def test_withholding_optional_slots_too_leaves_a_row_its_required_columns_and_nothing_else(
    soil: CuratedCase,
) -> None:
    """What an eval of the agentic path shows: the agent could otherwise copy the values it is scored on."""
    view = soil.view(withhold_env_triad_and_optional_slots)
    assert view.samples == [
        {
            "id": "0",
            "samp_name": "plot-1",
            "geo_loc_name": "USA: Michigan, Delton",
            "depth": "0 - 0.1",
            "analysis_type": ["metagenomics"],
        },
        {
            "id": "1",
            "samp_name": "plot-2",
            "geo_loc_name": "USA: Michigan, Delton",
            "depth": "0 - 0.1",
            "analysis_type": ["metagenomics", "metatranscriptomics"],
        },
    ]
    # The reference gains the optional slots, and a column the schema does not know goes with them.
    assert view.withheld["0"] == {
        "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "env_medium": "farm soil [ENVO:00005749]",
        "ecosystem": "Environmental",
        "ecosystem_category": "Terrestrial",
        "ph": "6.5",
        "tot_nitro_content": "1.2 mg/kg",
        "not_a_schema_slot": "x",
    }
    assert view.withheld["1"] == {
        "env_broad_scale": "terrestrial biome [ENVO:00000446]",
        "env_local_scale": "agricultural field [ENVO:00000114]",
        "tot_nitro_content": "1.4 mg/kg",
    }
    assert view.triad("0") == soil.view(withhold_env_triad).triad("0")


def test_an_eval_can_write_its_own_rule_and_keep_back_a_required_slot(soil: CuratedCase) -> None:
    """An eval that graded how well a model fills in depth would not show it depth."""

    def withhold_depth(interface: str, slot: str) -> bool:
        return slot == "depth"

    view = soil.view(withhold_depth)
    assert ["depth" in sample for sample in view.samples] == [False, False]
    assert view.withheld == {"0": {"depth": "0 - 0.1"}, "1": {"depth": "0 - 0.1"}}
    assert view.samples[0]["env_medium"] == "farm soil [ENVO:00005749]"


def test_changing_a_view_changes_neither_the_case_nor_the_next_view(soil: CuratedCase) -> None:
    """Evals share the cases. One that adds to what it shows must not change what another sees."""
    view = soil.view(withhold_env_triad)
    view.submission["study_form"]["notes"] = "Text one eval added."
    view.sample_set["multi_omics_form"].clear()
    view.samples[0]["analysis_type"].append("metabolomics")

    again = soil.view(withhold_env_triad)
    assert again.submission["study_form"]["notes"] == "Sampled in June."
    assert again.sample_set["multi_omics_form"]["JGIStudyId"] == "500001"
    assert again.samples[0]["analysis_type"] == ["metagenomics"]


def test_a_row_keeps_its_id_whatever_is_withheld(soil: CuratedCase) -> None:
    """The id is what ties a model's suggestion for a row to that row's reference."""
    view = soil.view(lambda interface, slot: True)
    assert view.samples == [{"id": "0"}, {"id": "1"}]
    assert set(view.withheld) == {"0", "1"}


@pytest.mark.parametrize("withholding", RULES)
def test_the_suggestor_parses_a_view_exactly_as_it_parses_the_whole_submission(
    soil: CuratedCase, withholding: Withholding
) -> None:
    """A case keeps only the fields the suggestor reads. If it starts reading another, this fails."""
    raw = snapshot()
    view = soil.view(withholding)
    parsed = get_submission_fields(view.submission, view.sample_set)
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


@pytest.mark.parametrize("withholding", RULES)
def test_the_suggestor_finds_a_soil_views_rows_in_its_sample_set(soil: CuratedCase, withholding: Withholding) -> None:
    view = soil.view(withholding)
    assert get_samples(view.sample_set, "soil") == view.samples


# --- What each eval takes from the cases ---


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
    # Field guidance withholds nothing: the recommendation pipeline reads the study and no rows.
    view = soil.view(withhold_nothing)
    assert inputs == {soil.case_id: (view.submission, view.sample_set)}

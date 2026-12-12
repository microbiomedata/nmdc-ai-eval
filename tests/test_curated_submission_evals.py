"""Tests that the curate command and each eval's ``--curated-dir`` work on curated cases.

No network and no model calls: the portal is stubbed, and the tests that reach the suggestor
run its real pipeline with a canned model answer and canned DOI lookups.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from nmdc_metadata_suggestor_ai_tool import llm_client as suggestor_llm_client
from nmdc_metadata_suggestor_ai_tool.utils import build_submission_context as suggestor_submission_context

from nmdc_ai_eval.submission_api import SubmissionApiClient, SubmissionApiError
from nmdc_ai_eval.submission_curation import curate, field_guidance_inputs, load_cases, save_cases
from nmdc_ai_eval.suite import Suite
from tests.portal_snapshot import SUBMISSION_ID, snapshot

DATASETS = Path(__file__).parent.parent / "datasets"
EBS_GENERATOR = DATASETS / "ebs-prediction" / "generate_suite.py"
SAMPLEDATA_GENERATOR = DATASETS / "submission-metadata-prediction" / "generate_suite.py"
ENV_TRIAD_GENERATOR = DATASETS / "env-triad-prediction" / "generate_suite.py"
FIELD_GUIDANCE_RUNNER = DATASETS / "field-guidance" / "run_pipeline_eval.py"

LISTED_ID = "210a0035-c339-4090-be2a-e3bd99321103"
OTHER_LISTED_ID = "181d0ef7-e798-4342-ae50-0ef090577b77"
DELISTED_ID = "12f7cb12-1242-451e-9a29-4abeae0533ba"


def load_script(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script: Path, *args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True)


@pytest.fixture(scope="module")
def curated_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("curated") / "cases"
    directory.mkdir()
    save_cases(curate(snapshot()), directory / f"{SUBMISSION_ID}.json")
    return directory


# --- The curate command ---


@pytest.fixture
def curate_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """curate.py pointed at a temporary raw/ and cases/, listing two submissions."""
    script = load_script(DATASETS / "curated-submissions" / "curate.py")
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(f"{LISTED_ID}\n{OTHER_LISTED_ID}\n")
    monkeypatch.setattr(script, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(script, "CASES_DIR", tmp_path / "cases")
    # Never the portal in .env: a test that forgets to stub it reaches a host that does not exist.
    monkeypatch.setattr(
        script, "client_from_env", lambda debug=False: SubmissionApiClient("https://example.invalid", "token")
    )
    monkeypatch.setattr(sys, "argv", ["curate.py", "--ids-file", str(ids_file)])
    return script


def stub_portal(script: ModuleType, monkeypatch: pytest.MonkeyPatch, unreadable: tuple[str, ...] = ()) -> list[str]:
    """Replace the portal with one that serves the made-up snapshot; return the list of fetches."""
    fetched: list[str] = []

    class FakeClient:
        base_url = "https://example.invalid"

        def fetch_snapshot(self, submission_id: str) -> dict[str, Any]:
            if submission_id in unreadable:
                raise SubmissionApiError("NMDC API request failed with HTTP 403.")
            fetched.append(submission_id)
            return snapshot()

    monkeypatch.setattr(script, "client_from_env", lambda debug=False: FakeClient())
    return fetched


def test_curate_fetches_only_what_raw_lacks_and_keeps_cases_in_step_with_the_list(
    curate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir, cases_dir = curate_script.RAW_DIR, curate_script.CASES_DIR
    raw_dir.mkdir()
    cases_dir.mkdir()
    (raw_dir / f"{LISTED_ID}.json").write_text(json.dumps(snapshot()))
    (cases_dir / f"{DELISTED_ID}.json").write_text("[]")
    fetched = stub_portal(curate_script, monkeypatch)

    curate_script.main()

    assert fetched == [OTHER_LISTED_ID]
    assert sorted(path.stem for path in cases_dir.glob("*.json")) == sorted([LISTED_ID, OTHER_LISTED_ID])
    assert len(load_cases(cases_dir)) == 4  # two cases from each of the two snapshots


def test_curate_reports_a_submission_it_cannot_read_and_still_curates_the_rest(
    curate_script: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub_portal(curate_script, monkeypatch, unreadable=(OTHER_LISTED_ID,))

    with pytest.raises(SystemExit, match="could not be fetched"):
        curate_script.main()

    assert f"{OTHER_LISTED_ID}  FAILED: NMDC API request failed with HTTP 403" in capsys.readouterr().out
    assert [path.stem for path in curate_script.CASES_DIR.glob("*.json")] == [LISTED_ID]


def test_curate_without_a_token_says_what_to_set(curate_script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_token(debug: bool = False) -> None:
        raise ValueError("NMDC_DATA_PORTAL_REFRESH_TOKEN is not set.")

    monkeypatch.setattr(curate_script, "client_from_env", no_token)

    with pytest.raises(SystemExit, match="NMDC_DATA_PORTAL_REFRESH_TOKEN is not set"):
        curate_script.main()


# --- Suite generators ---


def test_ebs_suite_from_curated_cases_asks_for_the_withheld_broad_scale(curated_dir: Path, tmp_path: Path) -> None:
    result = run(EBS_GENERATOR, "--curated-dir", curated_dir, "--min-pool", 1, "--output-dir", tmp_path)
    assert result.returncode == 0, result.stderr

    suite = Suite.load(tmp_path / "ebs-suite.yaml")
    by_ideal = {case.ideal: case.input for case in suite.cases}
    assert set(by_ideal) == {
        "temperate woodland biome [ENVO:01000221]",
        "terrestrial biome [ENVO:00000446]",
        "freshwater lake biome [ENVO:01000252]",
    }
    # The other two triad slots are this eval's predictors, so they are shown; the answer is not.
    woodland_prompt = by_ideal["temperate woodland biome [ENVO:01000221]"]
    assert "env_local_scale: agricultural field [ENVO:00000114]" in woodland_prompt
    assert "temperate woodland biome" not in woodland_prompt.split("Allowed env_broad_scale values")[0]


def test_sampledata_suite_from_curated_cases_has_one_case_per_study_and_tab(curated_dir: Path, tmp_path: Path) -> None:
    result = run(SAMPLEDATA_GENERATOR, "--curated-dir", curated_dir, "--min-pool", 1, "--output-dir", tmp_path)
    assert result.returncode == 0, result.stderr

    suite = Suite.load(tmp_path / "sampledata-suite.yaml")
    assert sorted(str(case.ideal) for case in suite.cases) == ["soil_data", "water_data"]


@pytest.mark.parametrize("generator", [EBS_GENERATOR, SAMPLEDATA_GENERATOR])
def test_suite_generators_refuse_to_write_curated_text_into_the_committed_suite(
    generator: Path, curated_dir: Path
) -> None:
    result = run(generator, "--curated-dir", curated_dir)
    assert result.returncode == 2
    assert "--curated-dir needs --output-dir" in result.stderr


def test_env_triad_suite_from_curated_cases_skips_samples_without_a_full_triad(
    curated_dir: Path, tmp_path: Path
) -> None:
    output = tmp_path / "suites" / "env-triad-suite.yaml"
    result = run(ENV_TRIAD_GENERATOR, "--curated-dir", curated_dir, "--output", output, "--models", "gpt-4o-mini")
    assert result.returncode == 0, result.stderr

    suite = Suite.load(output)
    ideals = [
        {field["field_name"]: field["value"] for field in json.loads(str(case.ideal))["metadata_fields"]}
        for case in suite.cases
    ]
    # plot-2 has no env_medium, so only plot-1 and lake-1 can be scored.
    assert ideals == [
        {
            "env_broad_scale": "temperate woodland biome [ENVO:01000221]",
            "env_local_scale": "agricultural field [ENVO:00000114]",
            "env_medium": "farm soil [ENVO:00005749]",
        },
        {
            "env_broad_scale": "freshwater lake biome [ENVO:01000252]",
            "env_local_scale": "lake [ENVO:00000020]",
            "env_medium": "fresh water [ENVO:00002011]",
        },
    ]
    plot_1 = suite.cases[0].input
    assert "plot-1" in plot_1 and "Nitrogen fertilizer" in plot_1
    for withheld in ("ENVO:01000221", "ENVO:00000114", "ENVO:00005749", "Terrestrial"):
        assert withheld not in plot_1


def test_a_capped_env_triad_suite_draws_from_every_tab_before_taking_a_second_sample(tmp_path: Path) -> None:
    both_plots_scorable = snapshot()
    both_plots_scorable["sample_sets"][0]["sample_data"]["data"]["soil_data"][1]["env_medium"] = "soil [ENVO:00001998]"
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    save_cases(curate(both_plots_scorable), cases_dir / f"{SUBMISSION_ID}.json")
    output = tmp_path / "suites" / "env-triad-suite.yaml"

    result = run(ENV_TRIAD_GENERATOR, "--curated-dir", cases_dir, "--output", output, "--max-cases", 2)
    assert result.returncode == 0, result.stderr

    # The soil tab comes first and has two scorable samples. The cap of two still reaches the water tab.
    prompts = [str(case.input) for case in Suite.load(output).cases]
    assert [name for prompt in prompts for name in ("plot-1", "plot-2", "lake-1") if name in prompt] == [
        "plot-1",
        "lake-1",
    ]


# --- Field guidance ---


def test_field_guidance_refuses_to_write_curated_results_into_the_committed_results(curated_dir: Path) -> None:
    result = run(FIELD_GUIDANCE_RUNNER, "--backend", "llm", "--model", "gpt-4o-mini", "--curated-dir", curated_dir)
    assert result.returncode == 2
    assert "--curated-dir needs --results-dir" in result.stderr


CANNED_ANSWER = json.dumps(
    {
        "metadata_fields": [
            {"field_name": "ph", "reason": "'replicated field plots' (description)"},
            {"field_name": "cur_land_use", "reason": "'field plots' (description)"},
        ]
    }
)


@pytest.fixture
def conversations(monkeypatch: pytest.MonkeyPatch) -> list[list[Any]]:
    """Put a canned answer where the model is; return the messages each call would have sent it.

    The suggestor's ``LLMClient`` is swapped for one whose Vertex client answers from
    ``CANNED_ANSWER``. Its parser, schema context and conversation manager run as they are, so a
    case that the installed suggestor cannot read shows up here as an empty conversation.
    """
    sent: list[list[Any]] = []

    def generate_content(*, model: str, contents: list[Any], config: Any) -> SimpleNamespace:
        sent.append(list(contents))
        return SimpleNamespace(text=CANNED_ANSWER, usage_metadata=None)

    class CannedVertexClient:
        access_provider = "gcp"

        def __init__(self, access_provider: str | None = None, model: str | None = None) -> None:
            self.model = model
            self.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    monkeypatch.setattr(suggestor_llm_client, "LLMClient", CannedVertexClient)
    return sent


@pytest.fixture
def doi_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer the suggestor's DOI lookups without the network; return the DOIs it asked for."""
    asked: list[str] = []

    def lookup(doi: str, **_: Any) -> SimpleNamespace:
        asked.append(doi)
        return SimpleNamespace(context=f"Abstract of {doi}.", publication_urls=[])

    monkeypatch.setattr(suggestor_submission_context, "get_doi_description_or_abstract", lookup)
    return asked


def run_field_guidance(curated_dir: Path, *, enrichment: bool) -> dict[str, Any]:
    """The runner's own loop on the curated cases, through the suggestor's pipeline backend."""
    runner = load_script(FIELD_GUIDANCE_RUNNER)
    ground_truth, inputs = field_guidance_inputs(load_cases(curated_dir))
    run_data: dict[str, Any] = runner.run_one_model(
        backend="pipeline",
        provider="gcp",
        model="not-a-real-model",
        ground_truth=ground_truth,
        find_inputs=inputs.get,
        exclude_from_precision=set(),
        enrichment=enrichment,
    )
    return run_data


def test_field_guidance_scores_the_suggestor_against_the_slots_the_submitter_filled(
    curated_dir: Path, conversations: list[list[Any]], doi_lookups: list[str]
) -> None:
    run_data = run_field_guidance(curated_dir, enrichment=True)

    (result,) = run_data["results"]
    assert result["expected_slots"] == ["ph", "tot_nitro_content"]
    assert result["predicted_slots"] == ["cur_land_use", "ph"]
    assert result["scores"]["precision"] == 0.5
    assert result["scores"]["recall"] == 0.5


def test_the_suggestor_reads_the_study_the_dois_and_the_package_from_a_curated_case(
    curated_dir: Path, conversations: list[list[Any]], doi_lookups: list[str]
) -> None:
    run_field_guidance(curated_dir, enrichment=True)

    (conversation,) = conversations
    study, *abstracts, schema = conversation
    assert study == (
        "Submission description: Nitrogen fertilizer was applied to replicated field plots.\n"
        "Notes: Sampled in June.\n"
        "Study name: Fertilizer and the soil microbiome\n"
        "Protocol descriptions: Bead beating, then precipitation.\n"
        "Protocol names: Protein extraction"
    )
    # Data, publication, award and protocol DOI, each looked up and its abstract passed on.
    assert doi_lookups == ["10.1234/data", "10.1234/paper", "10.46936/award", "10.17504/protocols.io.example"]
    assert len(abstracts) == 4
    assert "# SoilInterface" in schema and "tot_nitro_content" in schema


def test_field_guidance_sends_the_model_nothing_from_the_sample_rows(
    curated_dir: Path, conversations: list[list[Any]], doi_lookups: list[str]
) -> None:
    """Field guidance withholds nothing, which holds only while the pipeline reads no rows.

    The rows it is handed carry the slots it is scored on. If a suggestor release starts to send
    rows to the model, this fails, and field guidance needs a withholding of its own.
    """
    run_field_guidance(curated_dir, enrichment=True)

    (conversation,) = conversations
    sent = "\n".join(str(message) for message in conversation)
    # A sample's name, a required column, and an optional slot the eval scores.
    for entered in ("plot-1", "USA: Michigan, Delton", "1.2 mg/kg"):
        assert entered not in sent


def test_field_guidance_without_enrichment_looks_up_no_doi(
    curated_dir: Path, conversations: list[list[Any]], doi_lookups: list[str]
) -> None:
    run_data = run_field_guidance(curated_dir, enrichment=False)

    assert [result["predicted_slots"] for result in run_data["results"]] == [["cur_land_use", "ph"]]
    assert doi_lookups == []
    (conversation,) = conversations
    assert len(conversation) == 2  # the study and the schema, with no abstract between them

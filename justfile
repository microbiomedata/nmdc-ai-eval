# List all commands
_default:
    @just --list

# --- QC (no evals, no API calls) ---

# Fix and check everything
all: fix check

# Auto-fix lint and format issues
fix:
    uv run ruff check --fix src/ tests/ datasets/
    uv run ruff format src/ tests/ datasets/

# Run all checks via pre-commit (single source of truth)
check:
    uv run pre-commit run --all-files

# Run tests (excludes API tests)
test:
    uv run pytest -v -m "not api"

# Run tests with coverage report
coverage:
    uv run pytest -m "not api" --cov=nmdc_ai_eval --cov-report=term-missing

# Audit installed deps for known vulnerabilities (advisory; also runs weekly in CI)
audit:
    # PYSEC-2026-3447 is a MANIFEST.in exclusion bypass during setuptools sdist builds on
    # macOS. This repo builds with hatchling, has no MANIFEST.in and publishes no sdist.
    # It is unavoidable while oaklib pins setuptools<82; see INCATools/ontology-access-kit#852.
    uv run pip-audit --ignore-vuln CVE-2025-69872 --ignore-vuln CVE-2026-4539 --ignore-vuln PYSEC-2026-3447

# Verify API auth works for all providers (1 cheap call each)
verify-auth:
    uv run python scripts/verify_auth.py

# Make cborg/* model names work in suite runs: merge config/cborg-models.yaml into llm's
# extra-openai-models.yaml and store CBORG_API_KEY from .env as llm's `cborg` key. Safe to rerun.
setup-cborg:
    uv run python scripts/setup_cborg.py

# Probe which model names our Vertex SA+project can actually reach
probe-vertex-garden:
    uv run python scripts/probe_vertex_garden.py

# Probe cost tiers across OpenAI / Anthropic / Google (`--channel=llm|cborg`)
probe-tiers *args="":
    uv run python scripts/probe_model_tiers.py {{ args }}

# --- Setup ---

# Install dependencies and pre-commit hooks
setup:
    uv sync
    uv run pre-commit install
    @echo ""
    @echo "Set API keys as env vars (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY)"
    @echo "or configure the llm key store: uv run llm keys set openai"

# --- Suite Generation ---

# Regenerate sampleData suite YAML
generate-sampledata per_category="10" min_pool="5":
    uv run python datasets/submission-metadata-prediction/generate_suite.py --per-category {{ per_category }} --min-pool {{ min_pool }}

# Regenerate EBS suite YAML
generate-ebs per_category="10" min_pool="10":
    uv run python datasets/ebs-prediction/generate_suite.py --per-category {{ per_category }} --min-pool {{ min_pool }}

# Regenerate field-guidance suite YAML (requires nmdc_data_dev MongoDB)
generate-field-guidance:
    uv run python datasets/field-guidance/generate_suite.py

# Regenerate env-triad suite YAML (hits NMDC public API). Pass env=dev to use api-dev if prod is down.
generate-env-triad env="prod":
    uv run python datasets/env-triad-prediction/generate_suite.py --env {{ env }}

# Regenerate TSV-based suite YAMLs (no external dependencies)
generate: generate-sampledata generate-ebs

# Regenerate all suite YAMLs (field-guidance requires nmdc_data_dev MongoDB)
generate-all: generate generate-field-guidance generate-env-triad

# --- Eval Runs (require API keys) ---

# Run a single eval suite. Optional: scorer_model="gpt-4o-mini" to pin the scoring model.
run suite_path scorer_model="":
    uv run python -m nmdc_ai_eval.run_suite {{ suite_path }} {{ if scorer_model != "" { "--scorer-model " + scorer_model } else { "" } }}

# Run sampleData eval
run-sampledata:
    just run datasets/submission-metadata-prediction/sampledata-suite.yaml

# Run EBS eval
run-ebs:
    just run datasets/ebs-prediction/ebs-suite.yaml

# Report on production traces from Langfuse: run health plus reference-free value checks. No model calls.
score-traces *args="":
    uv run python -m nmdc_ai_eval.trace_report {{ args }}

# Score EBS results with ontology-aware metrics
score-ebs:
    uv run python -m nmdc_ai_eval.envo_scorer datasets/ebs-prediction/ebs-suite-output/results.tsv

# Run field-guidance eval (no DOI/PDF, uses models.yaml list)
run-field-guidance:
    just run datasets/field-guidance/field-guidance-suite.yaml

# Run env-triad eval
run-env-triad:
    just run datasets/env-triad-prediction/env-triad-suite.yaml

# Field guidance eval: models × enrichment × verification → summary
full-eval *args="":
    uv run python datasets/field-guidance/run_full_eval.py {{ args }}

# Compare all field-guidance eval results
compare-pipeline-results *args="":
    uv run python datasets/field-guidance/compare_pipeline_results.py {{ args }}

# Env triad with vs. without supplements on the phyllosphere study (runs the suggestor pipeline; needs Vertex creds)
eval-supplement-triad *args="":
    uv run python datasets/supplement-triad/run_supplement_eval.py {{ args }}

# Run the suggestor on the curated submissions and score its responses with the configured LLM judge (run `just curate-submissions` first)
eval-llm-judge *args="":
    uv run python datasets/llm-judge/run_eval.py {{ args }}

# End-to-end value prediction evals (no DOI/PDF)
eval-sampledata: clean-sampledata-outputs generate-sampledata run-sampledata
eval-ebs: clean-ebs-outputs generate-ebs run-ebs score-ebs
eval-env-triad: clean-env-triad-outputs generate-env-triad run-env-triad

# Smoke test: N cases x model(s). Defaults: 3 cases x gpt-4o-mini (~$0.001). env=dev for fallback API.
# Example: just pilot-env-triad 50 "gpt-4o-mini,cborg/claude-sonnet-4-6" dev
pilot-env-triad max_cases="3" model="gpt-4o-mini" env="prod": clean-env-triad-outputs
    uv run python datasets/env-triad-prediction/generate_suite.py --max-cases {{ max_cases }} --models {{ model }} --env {{ env }}
    just run-env-triad

# --- Curated submissions (filled-out portal submissions as eval cases; see datasets/curated-submissions) ---

curated := "datasets/curated-submissions"

# Fetch the submissions in submission-ids.txt and cut each into eval cases, one per environmental tab (needs NMDC_DATA_PORTAL_REFRESH_TOKEN)
curate-submissions *args="":
    uv run python {{ curated }}/curate.py {{ args }}

# Field guidance on curated submissions. Example: just eval-curated-field-guidance --provider gcp
eval-curated-field-guidance *args="":
    uv run python datasets/field-guidance/run_pipeline_eval.py --curated-dir {{ curated }}/cases --results-dir {{ curated }}/results/field-guidance {{ args }}

# env_broad_scale suite on curated submissions: generate + run + ontology score
eval-curated-ebs:
    uv run python datasets/ebs-prediction/generate_suite.py --curated-dir {{ curated }}/cases --min-pool 1 --output-dir {{ curated }}/suites
    just run {{ curated }}/suites/ebs-suite.yaml
    uv run python -m nmdc_ai_eval.envo_scorer {{ curated }}/suites/ebs-suite-output/results.tsv

# sampleData suite on curated submissions: generate + run
eval-curated-sampledata:
    uv run python datasets/submission-metadata-prediction/generate_suite.py --curated-dir {{ curated }}/cases --min-pool 1 --output-dir {{ curated }}/suites
    just run {{ curated }}/suites/sampledata-suite.yaml

# Env triad suite on curated submissions: generate + run. Example: just eval-curated-env-triad --max-cases 20 --models gpt-4o-mini
eval-curated-env-triad *args="":
    uv run python datasets/env-triad-prediction/generate_suite.py --curated-dir {{ curated }}/cases --output {{ curated }}/suites/env-triad-suite.yaml {{ args }}
    just run {{ curated }}/suites/env-triad-suite.yaml

# --- Cleanup ---

clean-cache:
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    rm -rf .pytest_cache .mypy_cache

clean-suites:
    rm -f datasets/submission-metadata-prediction/sampledata-suite.yaml
    rm -f datasets/ebs-prediction/ebs-suite.yaml
    rm -f datasets/field-guidance/field-guidance-suite.yaml
    rm -f datasets/env-triad-prediction/env-triad-suite.yaml

clean-sampledata-outputs:
    rm -rf datasets/submission-metadata-prediction/sampledata-suite-output/

clean-ebs-outputs:
    rm -rf datasets/ebs-prediction/ebs-suite-output/
    rm -f datasets/ebs-prediction/results_envo_scored.tsv

clean-field-guidance-outputs:
    rm -rf datasets/field-guidance/field-guidance-suite-output/
    rm -rf datasets/field-guidance/pipeline-results/

clean-env-triad-outputs:
    rm -rf datasets/env-triad-prediction/env-triad-suite-output/

clean-supplement-triad-outputs:
    rm -rf datasets/supplement-triad/pipeline-results/

# Removes suites and results only. The fetched snapshots (raw/) and curated cases (cases/) stay.
clean-curated-outputs:
    rm -rf {{ curated }}/suites/ {{ curated }}/results/

clean-outputs: clean-sampledata-outputs clean-ebs-outputs clean-field-guidance-outputs clean-env-triad-outputs clean-supplement-triad-outputs clean-curated-outputs

clean-all: clean-cache clean-suites clean-outputs

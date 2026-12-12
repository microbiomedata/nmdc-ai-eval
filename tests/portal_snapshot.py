"""A made-up portal snapshot in the shape ``SubmissionApiClient.fetch_snapshot`` returns.

One submission with two sample sets. The first holds a soil tab and a JGI tab; the second a
water tab and an empty sediment tab. Every name, email, ORCID iD and address in it is listed in
``PERSONAL_DETAILS`` so a test can assert that none of them survives curation.
"""

from typing import Any

SUBMISSION_ID = "11111111-1111-4111-8111-111111111111"
SOIL_SET_ID = "22222222-2222-4222-8222-222222222222"
WATER_SET_ID = "33333333-3333-4333-8333-333333333333"

PERSONAL_DETAILS = (
    "Ada Author",
    "ada@example.org",
    "0000-0000-0000-0001",
    "Pat Investigator",
    "pat@example.org",
    "0000-0000-0000-0002",
    "Casey Contributor",
    "0000-0000-0000-0003",
    "Sam Shipper",
    "1 Lab Way",
    "signature=abc123",
)


def snapshot() -> dict[str, Any]:
    return {
        "source": "https://example.invalid",
        "fetched_at": "2026-11-20T00:00:00+00:00",
        "submission": {
            "id": SUBMISSION_ID,
            "author": {"orcid": "0000-0000-0000-0001", "name": "Ada Author", "email": "ada@example.org"},
            "author_orcid": "0000-0000-0000-0001",
            "study_name": "Fertilizer and the soil microbiome",
            "pi_image_url": "https://example.invalid/pi.png?signature=abc123",
            "study_form": {
                "studyName": "Fertilizer and the soil microbiome",
                "piName": "Pat Investigator",
                "piEmail": "pat@example.org",
                "piOrcid": "0000-0000-0000-0002",
                "description": "Nitrogen fertilizer was applied to replicated field plots.",
                "notes": "Sampled in June.",
                "fundingSources": ["DOE"],
                "dataDois": [{"value": "10.1234/data", "provider": "ess-dive"}],
                "publicationDois": [{"value": "10.1234/paper", "provider": None}],
                "linkOutWebpage": ["https://example.invalid/lab"],
                "contributors": [
                    {"name": "Casey Contributor", "orcid": "0000-0000-0000-0003", "roles": ["Investigation"]}
                ],
                "alternativeNames": ["Plots study"],
                "GOLDStudyId": "Gs0000001",
                "NCBIBioProjectId": "PRJNA000001",
            },
            "sample_sets": [
                {"id": SOIL_SET_ID, "name": "Plots", "templates": ["soil", "jgi_mg"]},
                {"id": WATER_SET_ID, "name": "Lake", "templates": ["water", "sediment"]},
            ],
        },
        "sample_sets": [
            {
                "id": SOIL_SET_ID,
                "name": "Plots",
                "templates": ["soil", "jgi_mg"],
                "multi_omics_form": {
                    "JGIStudyId": "500001",
                    "awardDois": [{"value": "10.46936/award", "provider": "emsl"}],
                    "omicsProcessingTypes": ["mg-jgi"],
                    "studyNumber": "60001",
                    "mpProtocols": {
                        "sampleProtocol": {
                            "name": "Protein extraction",
                            "description": "Bead beating, then precipitation.",
                            "doi": "10.17504/protocols.io.example",
                            "url": None,
                        }
                    },
                },
                "sample_environment_form": {"packageName": ["soil"]},
                "sender_shipping_info_form": {"shipper": {"name": "Sam Shipper", "line1": "1 Lab Way"}},
                "sample_data": {
                    "data": {
                        "soil_data": [
                            {
                                "samp_name": "plot-1",
                                "env_broad_scale": "__temperate woodland biome [ENVO:01000221]",
                                "env_local_scale": "____agricultural field [ENVO:00000114]",
                                "env_medium": "farm soil [ENVO:00005749]",
                                "ecosystem": "Environmental",
                                "ecosystem_category": "Terrestrial",
                                "geo_loc_name": "USA: Michigan, Delton",
                                "depth": "0 - 0.1",
                                "analysis_type": ["metagenomics"],
                                "ph": "6.5",
                                "tot_nitro_content": "1.2 mg/kg",
                                "not_a_schema_slot": "x",
                            },
                            {
                                "samp_name": "plot-2",
                                "env_broad_scale": "terrestrial biome [ENVO:00000446]",
                                "env_local_scale": "agricultural field [ENVO:00000114]",
                                "env_medium": "",
                                "geo_loc_name": "USA: Michigan, Delton",
                                "depth": "0 - 0.1",
                                "analysis_type": ["metagenomics", "metatranscriptomics"],
                                "ph": "",
                                "tot_nitro_content": "1.4 mg/kg",
                            },
                        ],
                        "jgi_mg_data": [{"samp_name": "plot-1", "dna_concentration": "10"}],
                    },
                    "validation": None,
                },
            },
            {
                "id": WATER_SET_ID,
                "name": "Lake",
                "templates": ["water", "sediment"],
                "multi_omics_form": {"JGIStudyId": "", "omicsProcessingTypes": [], "studyNumber": ""},
                "sample_environment_form": {"packageName": ["water", "sediment"]},
                "sender_shipping_info_form": {"shipper": {"name": "Sam Shipper", "line1": "1 Lab Way"}},
                "sample_data": {
                    "data": {
                        "water_data": [
                            {
                                "samp_name": "lake-1",
                                "env_broad_scale": "freshwater lake biome [ENVO:01000252]",
                                "env_local_scale": "lake [ENVO:00000020]",
                                "env_medium": "fresh water [ENVO:00002011]",
                                "geo_loc_name": "USA: Michigan, Gull Lake",
                                "depth": "1",
                                "analysis_type": ["metagenomics"],
                            }
                        ],
                        "sediment_data": [],
                    },
                    "validation": None,
                },
            },
        ],
    }

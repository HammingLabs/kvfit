//! Integration tests verifying that all checked-in Hugging Face `config.json`
//! fixtures parse cleanly and match expected top-level architecture metadata.

use kvfit_core::inspect_config_header;

struct FixtureExpectation {
    filename: &'static str,
    model_type: &'static str,
    architecture: &'static str,
    uses_text_config: bool,
    json: &'static str,
}

const FIXTURES: &[FixtureExpectation] = &[
    FixtureExpectation {
        filename: "llama-3.1-8b-instruct.json",
        model_type: "llama",
        architecture: "LlamaForCausalLM",
        uses_text_config: false,
        json: include_str!("../../../fixtures/configs/llama-3.1-8b-instruct.json"),
    },
    FixtureExpectation {
        filename: "llama-3.3-70b-instruct.json",
        model_type: "llama",
        architecture: "LlamaForCausalLM",
        uses_text_config: false,
        json: include_str!("../../../fixtures/configs/llama-3.3-70b-instruct.json"),
    },
    FixtureExpectation {
        filename: "qwen3-32b.json",
        model_type: "qwen3",
        architecture: "Qwen3ForCausalLM",
        uses_text_config: false,
        json: include_str!("../../../fixtures/configs/qwen3-32b.json"),
    },
    FixtureExpectation {
        filename: "qwen3-30b-a3b.json",
        model_type: "qwen3_moe",
        architecture: "Qwen3MoeForCausalLM",
        uses_text_config: false,
        json: include_str!("../../../fixtures/configs/qwen3-30b-a3b.json"),
    },
    FixtureExpectation {
        filename: "gemma-3-27b-it.json",
        model_type: "gemma3",
        architecture: "Gemma3ForConditionalGeneration",
        uses_text_config: true,
        json: include_str!("../../../fixtures/configs/gemma-3-27b-it.json"),
    },
    FixtureExpectation {
        filename: "deepseek-v3.json",
        model_type: "deepseek_v3",
        architecture: "DeepseekV3ForCausalLM",
        uses_text_config: false,
        json: include_str!("../../../fixtures/configs/deepseek-v3.json"),
    },
    FixtureExpectation {
        filename: "mistral-7b-v0.1.json",
        model_type: "mistral",
        architecture: "MistralForCausalLM",
        uses_text_config: false,
        json: include_str!("../../../fixtures/configs/mistral-7b-v0.1.json"),
    },
];

#[test]
fn all_checked_in_hf_fixtures_parse_as_valid_configs() {
    for fixture in FIXTURES {
        let header = inspect_config_header(fixture.json)
            .unwrap_or_else(|err| panic!("fixture {} failed to parse: {err}", fixture.filename));
        assert_eq!(
            header.model_type, fixture.model_type,
            "unexpected model_type for {}",
            fixture.filename
        );
        assert!(
            header
                .architectures
                .iter()
                .any(|arch| arch == fixture.architecture),
            "expected architecture {} in {} (found {:?})",
            fixture.architecture,
            fixture.filename,
            header.architectures
        );
        assert_eq!(
            header.uses_text_config, fixture.uses_text_config,
            "unexpected text_config wrapper flag for {}",
            fixture.filename
        );
    }
}

#[test]
fn fixtures_readme_records_every_checked_in_config() {
    let readme = include_str!("../../../fixtures/README.md");
    for fixture in FIXTURES {
        assert!(
            readme.contains(fixture.filename),
            "fixtures/README.md must document {}",
            fixture.filename
        );
    }
}

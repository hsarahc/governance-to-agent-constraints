## Data Source and Preparation

### Data acquisition

The study uses publicly available 2022 Home Mortgage Disclosure Act (HMDA) data obtained through the FFIEC/CFPB HMDA Data Browser.

The original dataset was downloaded using the following filters:

- **Activity year:** 2022
- **Geographic coverage:** Nationwide
- **Action taken:** Loan originated (1) and application denied (3)
- **Loan purpose:** Home purchase (1)

Download the dataset from the [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/data/2022?category=nationwide&actions_taken=1,3&loan_purposes=1).

Place the downloaded ZIP archive in the following location:

`data/raw/actions_taken_1-3_year_2022_loan_purposes_1.zip`

Manual extraction is not required.

### Data preparation

Execute the following notebooks in sequence:

1. `notebooks/data_preparation/create_master_v1.ipynb`
2. `notebooks/data_preparation/create_partitions_v1.ipynb`

The first notebook applies the additional population restrictions, selects the relevant variables and generates the master dataset. The second notebook creates the experimental partitions and population-adjustment weights.

Application identifiers are derived from the original dataset row indices. Reproducing the original experimental samples therefore requires the same source dataset and row ordering.

The generated master dataset and partition manifest are treated as frozen experimental artifacts and should not be overwritten when reproducing the reported evaluation results.

### Experimental configuration and provenance

The experimental configuration is identified as `qwen3_1.7b_v1`. Following pilot evaluation, the prompt components, structured-output schema and retry policy were frozen for the final experiment.

The final experiment was conducted in two stages:

| Run | Applications | Originated | Denied |
|---|---:|---:|---:|
| Initial final evaluation | 1,000 | 500 | 500 |
| Final extension | 200 | 100 | 100 |
| Total | 1,200 | 600 | 600 |

Each application was evaluated under all four experimental conditions, resulting in 4,800 assessments.

Run manifests document the configuration identifier, model identifier, SHA-256 hashes of the experimental prompt components, output schema and retry policy, and the respective application sample hash.

The manifests record identical component hashes across the second pilot run and both final inference runs. The extension manifest additionally records the hash of the initial final sample as the excluded sample.

The original assessment logs, application identifiers and run manifests are retained to support experimental verification and reproduction.

### Reproducibility

The repository distinguishes between reproducing the reported evaluation results from stored assessments and rerunning the complete inference experiment.

Versioned configurations, fixed random seeds, independent evaluation references and retained assessment records support reproducibility. However, identical configuration settings do not necessarily guarantee identical LLM-generated responses across repeated inference runs or different computational environments.

The original inference outputs should therefore be preserved when reproducing the empirical findings reported in the thesis.

## LLM-Based Assessment System

The experimental assessment system evaluates mortgage applications against a predefined six-rule credit policy using a locally deployed large language model. The system is designed for experimental decision support rather than autonomous mortgage lending.

### Prompt construction

The experimental prompts are assembled from four versioned components located in [`prompts/`](prompts/):

- [`common_task_v1.txt`](prompts/common_task_v1.txt): Common assessment objective, input definitions, policy aggregation hierarchy and assessment constraints.
- [`credit_policy_v1.txt`](prompts/credit_policy_v1.txt): Six predefined mortgage credit-policy rules.
- [`framework_A_v1.txt`](prompts/framework_A_v1.txt): Governance constraints concerning transparency, explanation grounding and decision traceability.
- [`framework_B_v1.txt`](prompts/framework_B_v1.txt): Governance constraints concerning information sufficiency, escalation and human-review instructions.

The common assessment task and credit policy remain unchanged across all four experimental conditions. The governance modules are added according to the assigned condition.

### Structured output and validation

All experimental conditions use the same JSON output schema, defined in [`outputs/output_schema_v1.json`](outputs/output_schema_v1.json).

The schema provides a common machine-readable representation of the overall recommendation, supporting evidence, rule-level assessments, limitations and human-review information. Governance-related fields may contain null or empty values where permitted by the schema.

Structural validation is performed independently of substantive assessment correctness and governance compliance. A structurally valid response may therefore contain incorrect policy assessments or fail to satisfy individual governance requirements.

The complete field definitions and validation conventions are documented in the [output schema specification](docs/output_schema_specification.md).

### Inference and logging

Inference is performed locally through the OpenAI-compatible LM Studio API. Model settings and retry procedures are documented in [`configs/`](configs/).

The inference implementation handles application loading, prompt construction, model communication, structured-output validation and assessment logging. Original inference attempts and run metadata are retained to support subsequent evaluation and experimental reproducibility.

Retries are permitted for predefined technical failures but not for incorrect recommendations, substantive assessment errors or governance failures.

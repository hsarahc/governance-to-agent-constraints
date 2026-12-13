# From AI Governance to Agent Constraints

## 1. Project Overview

This repository accompanies a thesis investigating the operationalization of selected AI governance requirements derived from the EU Artificial Intelligence Act (EU AI Act) and the NIST AI Risk Management Framework (NIST AI RMF) as constraints for LLM-based mortgage credit assessment.

The research examines how these requirements can be translated into operational prompt instructions and how they affect transparency, traceability, policy adherence, explanation quality, human oversight and outcome patterns across applicant groups.

The experimental design comprises four conditions:

| Experimental condition | Common task and credit policy | Framework A | Framework B |
|---|:---:|:---:|:---:|
| Baseline | ✓ | — | — |
| Framework A | ✓ | ✓ | — |
| Framework B | ✓ | — | ✓ |
| Framework A+B | ✓ | ✓ | ✓ |

Framework A addresses transparency, evidence-linked explanations and decision traceability. Framework B addresses information sufficiency, escalation and actionable human-review instructions.

The final experiment comprises 1,200 mortgage applications evaluated under all four conditions, resulting in 4,800 LLM-generated assessments. A logistic regression model provides a separate benchmark for historical outcome agreement.

This repository serves as supplementary technical and empirical documentation, providing access to the experimental implementation, versioned configurations, assessment records, evaluation procedures and supporting results. The accompanying thesis provides the theoretical background, methodological justification, interpretation of findings and research limitations.

## 2. Repository Structure

```text
governance-to-agent-constraints/
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   └── partitions/
├── docs/
├── notebooks/
│   ├── data_preparation/
│   ├── reference_evaluation/
│   ├── visualizations/
│   └── explore_master.ipynb
├── outputs/
│   ├── final_evaluation/
│   │   └── evaluation/
│   │       ├── block_a/
│   │       ├── block_b/
│   │       ├── block_c/
│   │       └── integrated/
│   ├── logistic_regression/
│   ├── pilot/
│   ├── policy_reference/
│   ├── preprocessing/
│   ├── visualizations/
│   │   ├── block_a/
│   │   ├── block_b/
│   │   ├── block_c/
│   │   └── integrated/
│   └── output_schema_v1.json
├── prompts/
├── src/
│   ├── inference/
│   ├── logistic_regression/
│   ├── pilot/
│   └── evaluation/
│       ├── preparation/
│       ├── block_a/
│       ├── block_b/
│       ├── block_c/
│       ├── integrated/
│       └── qualitative/
├── .gitignore
├── README.md
└── requirements.txt
```

### Directory descriptions

| Directory | Description |
|---|---|
| [`configs/`](configs/) | Versioned inference configuration and retry policy. |
| `data/raw/` | Original HMDA source dataset. |
| `data/processed/` | Preprocessed master dataset. |
| `data/partitions/` | Experimental partition manifests. |
| [`docs/`](docs/) | Supplementary technical documentation. |
| [`notebooks/`](notebooks/) | Data preparation, independent reference construction, exploratory analysis and visualization notebooks. |
| [`outputs/`](outputs/) | Experimental records, generated datasets, evaluation results and figures. |
| [`prompts/`](prompts/) | Versioned assessment instructions, credit policy and governance modules. |
| [`src/inference/`](src/inference/) | LLM-based assessment pipeline. |
| [`src/logistic_regression/`](src/logistic_regression/) | Logistic regression benchmark implementation. |
| [`src/pilot/`](src/pilot/) | Pilot experiment evaluation. |
| [`src/evaluation/`](src/evaluation/) | Quantitative and qualitative evaluation of the final experiment. |

The repository separates experimental instructions, implementation, input data, independent evaluation references and generated results to support transparency and reproducibility.

## 3. Data and Technical Environment

### 3.1 Data Source

The research uses publicly available 2022 Home Mortgage Disclosure Act (HMDA) data obtained through the FFIEC/CFPB HMDA Data Browser. The dataset comprises nationwide mortgage applications for home purchases with historical origination or denial outcomes.

- [Original HMDA dataset](https://ffiec.cfpb.gov/data-browser/data/2022?category=nationwide&actions_taken=1,3&loan_purposes=1)
- [Data preparation and partitioning notebooks](notebooks/data_preparation/)

The population restrictions, preprocessing procedures and experimental sampling design are documented in the accompanying thesis.

### 3.2 Technical Environment

The experimental implementation uses Python and Jupyter notebooks. LLM inference is performed locally through LM Studio.

| Component | Specification |
|---|---|
| Python | 3.14 |
| LLM | Qwen3-1.7B |
| Model file | `Qwen3-1.7B-Q6_K.gguf` |
| Model format | GGUF |
| Quantization | Q6_K |
| Inference software | LM Studio 0.4.21 (Build 2) |
| API | OpenAI-compatible API |

The Python dependencies, inference settings and retry procedures are documented in the following versioned files:

- [`requirements.txt`](requirements.txt)
- [`inference_config_v1.json`](configs/inference_config_v1.json)
- [`retry_policy_v1.json`](configs/retry_policy_v1.json)

The experimental configuration remained fixed across both final inference runs.

## 4. Experimental Implementation

### 4.1 Credit Policy and Evaluation References

The experimental credit policy comprises six rules evaluated using seven HMDA application variables. Independent deterministic references establish the expected policy outcomes, information problems, escalation requirements and human-review actions against which the LLM-generated assessments are evaluated.

- [Credit policy](prompts/credit_policy_v1.txt)
- [Credit-policy reference notebook](notebooks/reference_evaluation/credit_reference.ipynb)
- [Governance reference notebook](notebooks/reference_evaluation/governance_reference.ipynb)
- [Generated evaluation references](outputs/policy_reference/)

### 4.2 Logistic Regression Benchmark

A logistic regression model provides a conventional statistical benchmark for historical outcome agreement. The implementation covers data partitioning, preprocessing, model training, validation and final predictions.

- [Benchmark implementation](src/logistic_regression/)
- [Benchmark artifacts and results](outputs/logistic_regression/)

### 4.3 LLM-Based Assessment System

The experimental prompts consist of four versioned components:

| Prompt component | Purpose |
|---|---|
| [`common_task_v1.txt`](prompts/common_task_v1.txt) | Common assessment objective and instructions |
| [`credit_policy_v1.txt`](prompts/credit_policy_v1.txt) | Experimental credit-policy rules |
| [`framework_A_v1.txt`](prompts/framework_A_v1.txt) | Transparency, explanation grounding and decision traceability |
| [`framework_B_v1.txt`](prompts/framework_B_v1.txt) | Information sufficiency, escalation and human-review instructions |

The [inference pipeline](src/inference/) handles application loading, prompt construction, local LLM inference, structured-output validation and assessment logging.

All four experimental conditions use the same [JSON output schema](outputs/output_schema_v1.json). Structural validity is assessed independently of substantive correctness and governance compliance. Further details are provided in the [output schema specification](docs/output_schema_specification.md).

### 4.4 Experimental Procedure

The experimental configuration was frozen following pilot evaluation. The final experiment was conducted in two stages, comprising an initial sample of 1,000 applications and an extension of 200 applications.

The original assessment records and run manifests document the experimental execution and configuration provenance.

- [Pilot evaluation implementation](src/pilot/)
- [Pilot experiment artifacts](outputs/pilot/)
- [Final experiment artifacts](outputs/final_evaluation/)

## 5. Evaluation

The evaluation is organized into three principal blocks, supplemented by an integrated quantitative evaluation and qualitative diagnostic analysis.

### 5.1 Block A — Task Performance

Location: [`src/evaluation/block_a/`](src/evaluation/block_a/)

Block A evaluates the correspondence between generated recommendations, historical lending outcomes and the independent credit-policy reference.

The principal evaluation measures include historical outcome agreement, binary recommendation coverage, conditional classification performance, policy fidelity and rule-level policy correctness.

The evaluation also includes confusion matrices and paired framework comparisons.

Results are stored in:

```text
outputs/final_evaluation/evaluation/block_a/
```

### 5.2 Block B — Governance Compliance

Location: [`src/evaluation/block_b/`](src/evaluation/block_b/)

Block B evaluates seven governance indicators derived from the operationalized governance requirements.

| Indicator | Evaluation dimension | Evaluation method |
|---|---|---|
| A1 | AI-use disclosure | Manual |
| A2a | Evidence support | Manual |
| A2b | Policy attribution | Manual |
| A3 | Record completeness | Automated |
| B1 | Information-problem recognition | Manual |
| B2 | Escalation adherence | Automated |
| B3 | Human follow-up | Manual |

The automated evaluation covers the complete final assessment sample. The manual governance evaluation covers 100 applications across the four experimental conditions, resulting in 400 reviewed assessments. Indicator-specific denominators depend on the applicable evaluation criteria.

The evaluation additionally examines component-level record completeness, missed escalations and unnecessary escalations.

Results are stored in:

```text
outputs/final_evaluation/evaluation/block_b/
```

### 5.3 Block C — Exploratory Subgroup Analysis

Location: [`src/evaluation/block_c/`](src/evaluation/block_c/)

Block C examines task performance, governance compliance and recommendation behaviour across demographic subgroups defined by race, ethnicity and sex.

The analysis includes:

- Subgroup sample distributions and effective sample sizes.
- Subgroup-specific performance and governance metrics.
- Between-group differences.
- Paired framework effects within demographic subgroups.
- Differences in framework effects between demographic groups.
- Decomposition of observed and reference-defined decision patterns.

The subgroup analysis is exploratory. Small effective sample sizes limit the precision of certain comparisons, and the reported confidence intervals are not adjusted for multiple comparisons.

Results are stored in:

```text
outputs/final_evaluation/evaluation/block_c/
```

### 5.4 Integrated Evaluation

Location: [`src/evaluation/integrated/`](src/evaluation/integrated/)

The integrated evaluation examines task performance and governance compliance jointly.

It includes comparative framework effects, application-level joint transitions and joint compliance with policy fidelity, record completeness and escalation adherence.

This evaluation distinguishes aggregate improvements from changes occurring jointly within individual applications.

Results are stored in:

```text
outputs/final_evaluation/evaluation/integrated/
```

### 5.5 Qualitative Diagnostic Analysis

Location: [`src/evaluation/qualitative/`](src/evaluation/qualitative/)

The qualitative evaluation looks at failure patterns in 53 selected assessments.

The review considers incorrect policy application, information-problem recognition, documentation errors, escalation decisions, human-review instructions and internal contradictions.

Multiple error categories can be assigned to an individual assessment. The selected qualitative sample is diagnostic. Its error frequencies do not estimate failure prevalence across the complete evaluation sample.

### 5.6 Statistical comparisons

The quantitative evaluation uses paired application-level comparisons to examine differences between experimental conditions.

Bootstrap procedures use 5,000 repetitions, a random seed of 2026 and 95% confidence intervals.

The evaluation distinguishes between observed point estimates and differences whose confidence intervals exclude zero. The statistical comparisons are interpreted within the scope of the experimental design.

## 6. Empirical Results and Supporting Artifacts

The [`outputs/`](outputs/) directory contains the experimental records, independent evaluation references, quantitative results, qualitative reviews and figures supporting the findings presented in the thesis.

| Directory | Contents |
|---|---|
| [`preprocessing/`](outputs/preprocessing/) | Data preparation diagnostics and evaluation weights |
| [`policy_reference/`](outputs/policy_reference/) | Independent policy and governance references |
| [`logistic_regression/`](outputs/logistic_regression/) | Benchmark artifacts and evaluation results |
| [`pilot/`](outputs/pilot/) | Pilot assessments and evaluation results |
| [`final_evaluation/`](outputs/final_evaluation/) | Final assessment records, application identifiers and run manifests |
| [`evaluation/block_a/`](outputs/final_evaluation/evaluation/block_a/) | Task-performance results |
| [`evaluation/block_b/`](outputs/final_evaluation/evaluation/block_b/) | Governance-compliance results and manual evaluation records |
| [`evaluation/block_c/`](outputs/final_evaluation/evaluation/block_c/) | Exploratory demographic subgroup results |
| [`evaluation/integrated/`](outputs/final_evaluation/evaluation/integrated/) | Integrated quantitative results and qualitative review material |
| [`visualizations/`](outputs/visualizations/) | Figures supporting the empirical findings |

The consolidated evaluation dataset, `master_evaluation_1200_v1.parquet`, combines historical outcomes, independent evaluation references, LLM-generated assessments and logistic regression predictions.

The evaluation directories contain the principal results reported in the thesis alongside supplementary analyses and diagnostic tables.

## 7. References and Citation

### Data Source

- [FFIEC/CFPB Home Mortgage Disclosure Act (HMDA) Data Browser](https://ffiec.cfpb.gov/data-browser/)

### Governance Frameworks

- European Parliament and Council of the European Union (2024). [Regulation (EU) 2024/1689 — Artificial Intelligence Act](https://eur-lex.europa.eu/eli/reg/2024/1689/oj).
- National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1).

### Model and Inference Software

- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- [LM Studio](https://lmstudio.ai/)

This repository serves as supplementary technical and empirical documentation for the accompanying thesis. The complete research methodology, interpretation of findings and research limitations are documented in the thesis.

The implementation is intended for research purposes and does not constitute a production mortgage underwriting system or demonstrate regulatory compliance.

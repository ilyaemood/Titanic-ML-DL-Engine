# Titanic-ML-DL-Engine

**V19.8.15-development** is an experimental, single-file machine-learning system developed around the **Kaggle Titanic — Machine Learning from Disaster** survival-prediction task.

It combines a heterogeneous model portfolio, teacher-to-student learning, automated feature discovery, leakage-aware validation, experiment tracking, and optional streaming-oriented components. The project is intended as an engineering and research platform for tabular ML—not as a claim that every optional subsystem is production-ready or that a particular leaderboard score is guaranteed.

> **Release status:** Development / audited single-file bundle  
> **Primary task:** Predict the `Survived` target from Titanic passenger data  
> **Application domain:** Tabular classification and experimental AutoML  
> **Main entry point:** `V19_8_15_ONEFILE_AUDITED.py`

---

## Table of Contents

- [Project Overview](#project-overview)
- [Design Goals](#design-goals)
- [High-Level Architecture](#high-level-architecture)
- [Main Algorithmic Workflow](#main-algorithmic-workflow)
- [Teacher Model Portfolio](#teacher-model-portfolio)
- [Student Model and Knowledge Distillation](#student-model-and-knowledge-distillation)
- [Autonomous AI Feature Engineer](#autonomous-ai-feature-engineer)
- [Typed Feature DSL and Safe Compiler](#typed-feature-dsl-and-safe-compiler)
- [Advanced Feature Families](#advanced-feature-families)
- [Feature Experience Memory and Lifecycle](#feature-experience-memory-and-lifecycle)
- [Data-Leakage Prevention](#data-leakage-prevention)
- [Statistical Evaluation and Promotion Policy](#statistical-evaluation-and-promotion-policy)
- [Online Learning, Drift, and Serving](#online-learning-drift-and-serving)
- [Kinship Rule Engine](#kinship-rule-engine)
- [Single-File Bundle and Internal Components](#single-file-bundle-and-internal-components)
- [Installation and Usage](#installation-and-usage)
- [Compute Profiles and 4 GB RAM Guidance](#compute-profiles-and-4-gb-ram-guidance)
- [Datasets and Outputs](#datasets-and-outputs)
- [Test Evidence and Reported Results](#test-evidence-and-reported-results)
- [Known Limitations](#known-limitations)
- [Development Roadmap](#development-roadmap)
- [Research References](#research-references)
- [License and Contributions](#license-and-contributions)

---

## Project Overview

V19 is an experimental AutoML framework for tabular data. It coordinates several learning and evaluation paths in one application:

1. Train a heterogeneous set of independent models, referred to as **Teachers**.
2. Generate out-of-fold predictions and diagnostic signals from eligible Teachers.
3. Train a **Student** model using the original supervised data and, when enabled, leakage-safe Teacher signals.
4. Generate candidate features automatically and evaluate them using nested, fold-aware procedures.
5. Store evidence about successful and unsuccessful feature candidates in an experience database.
6. Compare models using predictive performance, probability quality, stability, and computational cost—not accuracy alone.
7. Preserve experiment state through logs, checkpoints, and resumable workflows where supported.
8. Provide optional interfaces for streams, delayed labels, drift monitoring, and controlled model deployment.
9. Keep model or feature promotion conservative: a successful local experiment does not automatically authorize a production or Champion change.

The audited bundle contains an embedded Titanic dataset for demonstration and startup validation. The application also exposes a CSV input path for other tabular datasets. That general input path does **not** establish that the system generalizes to every dataset. Each new task needs its own target definition, split protocol, feature-availability rules, and independent benchmarks.

### Release Status

This is an **auditable development release**, not a claim of production readiness or fully autonomous AutoML. Several subsystems are implemented and have targeted tests. However, a complete end-to-end Master run, broad multi-dataset generalization, live online operation, and independent promotion evidence still require additional validation.

---

## Design Goals

- **Measured improvement over unnecessary complexity:** a new feature or Teacher should be retained only when it provides repeatable out-of-sample value.
- **Separate proposal from approval:** generators propose hypotheses; the compiler, evaluator, and independent validation process decide whether evidence supports them.
- **Protect evaluation data:** outer validation and final holdout data must not be used to generate or tune the candidate being evaluated against them.
- **Reproducibility:** record seeds, data and code hashes, configuration, reports, and checkpoints wherever available.
- **Robust evaluation:** accuracy is insufficient on its own. LogLoss, Brier score, calibration, balanced accuracy, AUC, group stability, and computational cost also matter.
- **Conservative promotion:** a Champion should change only after independent evidence and explicit authorization.
- **Bounded experimentation:** search space, candidate count, and compute budget should be controlled and observable.

---

## High-Level Architecture

```mermaid
flowchart TD
    A[CSV / Embedded Dataset] --> B[Data Validation and Schema Profiling]
    B --> C[Grouped or Chronological Split]
    C --> D[Teacher Portfolio]
    C --> E[AI Feature Engineer]
    D --> F[OOF Teacher Predictions and Diagnostics]
    E --> G[Typed Feature Candidates]
    G --> H[Nested Leakage-Safe Evaluation]
    H --> I[Feature Evidence and Experience Memory]
    F --> J[Teacher Interface / Student]
    I --> K[Approved Candidate Features for Challenger]
    K --> J
    J --> L[Ensemble / Challenger Evaluation]
    D --> L
    L --> M[Metrics, Calibration, and Robustness Gates]
    M --> N{Independent Evidence Sufficient?}
    N -->|No| O[Keep Current Champion / Record Challenger]
    N -->|Yes, with Authorization| P[Controlled Promotion]
    O --> Q[Checkpoint, Journal, and Dashboard]
    P --> Q
```

### Main Layers

| Layer | Responsibility |
|---|---|
| Data and Schema | Load data, validate the target, inspect column roles and types, and check identifiers and feature availability. |
| Split and Evaluation | Create protected holdouts, grouped OOF splits, chronological OOF splits, and nested validation workflows. |
| Teacher Portfolio | Train heterogeneous models, search permitted hyperparameters, and produce out-of-fold predictions. |
| Student | Learn from the supervised target and eligible, cross-fitted Teacher signals. |
| Feature Engineer | Propose, compile, evaluate, and track new features. |
| Advanced Features | Provide historical, text, symbolic, relational, graph, and kinship-oriented paths. |
| Experiment Control | Manage search budgets, resource scheduling, checkpoints, resumption, and reports. |
| Online Layer | Provide optional event and delayed-label interfaces, replay, drift monitoring, shadow, and canary paths when connected to real infrastructure. |

---

## Main Algorithmic Workflow

At a conceptual level, a run follows this sequence:

1. **Validate the input.** Inspect the CSV, target column, data types, missing values, identifiers, and duplicate records.
2. **Identify the experiment.** Record a run ID, data and code hashes, compute profile, and configuration.
3. **Create protected splits.** Keep the final holdout outside the development loop. Use group-aware splitting for dependent observations and chronological splitting for time-dependent data.
4. **Build a baseline.** Establish a simple, reproducible reference before adding model or feature complexity.
5. **Train Teachers with OOF predictions.** Fit Teachers on permitted training folds and collect predictions for rows that were not used to fit the corresponding model.
6. **Train the Student.** Use the original supervised data and eligible OOF Teacher signals. Teacher adapters can be enabled for additional model-specific diagnostics.
7. **Discover features.** Generate candidate features within the development data and evaluate them through nested, fold-aware procedures.
8. **Evaluate challengers.** Assess eligible changes as candidates. A successful experiment is not automatically a Champion promotion.
9. **Analyze errors and stability.** Record classification metrics, probability calibration, fold variation, group behavior, compute cost, and drift indicators where applicable.
10. **Save state and reports.** Persist run state, artifacts, checkpoints, and logs for inspection or supported resumption.
11. **Apply the promotion gate.** If the independent evidence is insufficient, keep the current Champion unchanged.

The exact order and availability of stages can depend on the selected profile and execution path. This is the conceptual workflow, not a guarantee that every subsystem runs in every CLI or GUI session.

### What Happens During a Titanic Run

For the bundled Titanic workflow, the default data source is the embedded, SHA-256-verified **891-row, 12-column labeled training dataset**. The target is `Survived`. The runner then:

1. Checks the data and target, records data/code fingerprints, and creates a run directory.
2. Builds a grouped holdout (the Titanic workflow uses ticket/family-related grouping logic) and records whether that holdout has already been consumed.
3. Runs fold-based Teacher training and captures out-of-fold predictions and diagnostics.
4. Runs the configured feature-discovery path within the permitted training folds; generated candidates are compiled and evaluated under nested validation rules.
5. Trains and evaluates the Student/ensemble paths that are enabled by the selected run configuration.
6. Compares candidates with baselines and Teachers using predictive, calibration, stability, and cost metrics.
7. Writes reports, checkpoints, and a run manifest. Promotion remains locked unless the independent evidence and authorization requirements are met.

The `smoke`, `diagnostic`, `balanced`, and `research` profiles change the compute/search budget. They do not change the fundamental requirement that evaluation data must remain outside candidate generation and fitting.

### Important: Training Data vs. Kaggle Test Data

The current command-line interface accepts `--data` as an **external labeled training CSV**. It does not expose a separate `--test test.csv` argument in this release, and the audited CLI does not currently document a direct `submission.csv` export command. Therefore, this release can train and evaluate the Titanic survival models, but do not assume that running it automatically creates a Kaggle competition submission from the separate unlabeled `test.csv`. A dedicated, schema-compatible inference/export workflow is a separate development task.

---

## Teacher Model Portfolio

The base portfolio contains **11 heterogeneous Teacher models** with different inductive biases:

| Teacher | Model family | Main idea |
|---|---|---|
| Logistic Regression | Linear discriminative | Regularized linear decision boundary. |
| Linear Discriminant Analysis | Generative linear | Class-conditional modeling with a covariance structure. |
| RBF SVM | Kernel model | Nonlinear decision boundary in a kernel-induced feature space. |
| K-Nearest Neighbors | Instance-based | Local prediction from nearby observations. |
| Gaussian Naive Bayes | Probabilistic generative | Gaussian feature likelihoods with conditional-independence assumptions. |
| Random Forest | Bagged trees | Aggregation of bootstrap-trained decision trees. |
| Extra Trees | Extremely randomized trees | Additional randomization in tree construction. |
| CatBoost D5 | Gradient boosting | Boosted trees with support for categorical features. |
| HistGradientBoosting | Gradient boosting | Histogram-based gradient-boosted trees. |
| AdaBoost | Adaptive boosting | Sequential combination of weak learners. |
| MLP Classifier | Feed-forward neural network | Nonlinear multilayer mapping. |

Additional Teacher configurations may be created as candidate or shadow variants. Many such variants are alternative configurations of existing model families; they should not automatically be described as entirely new algorithm families.

### Tuning and Comparison

Each Teacher uses an appropriate preprocessing and tuning path within the permitted training folds. Search size depends on the selected compute profile. Models are not ranked by accuracy alone: probability quality, calibration, fold stability, and runtime cost also inform evaluation.

### Teacher Lifecycle

Teacher states include concepts such as `Shadow`, `Probation`, `Active`, `Degraded`, and `Quarantined`. The purpose is to avoid admitting a new or unreliable Teacher into Student training without evidence. State transitions depend on recorded evidence and configured rules. Fully autonomous retirement, recovery, and regime-change handling should not be assumed complete in this release.

---

## Student Model and Knowledge Distillation

The Student is not intended to be merely an average of Teacher outputs. The architecture includes an independent supervised path, multi-Teacher signals, dynamic gating, error estimation, and residual-correction components.

### Input Signals

- Original preprocessed features.
- Out-of-fold Teacher probabilities.
- Model-specific adapter signals, accompanied by masks when a signal is unavailable.
- Estimates of Teacher reliability and observed error.
- Teacher status and quality information in execution paths where those signals are enabled.

The versioned `v19_teacher_interface_v1` adapter can expose up to 26 signals per row and per Teacher, plus masks. The actual number of available signals depends on the model and its adapter. A model must not fabricate a value for information it cannot provide.

### Reliability-Weighted Knowledge Distillation

In the distillation path, the Student learns from softened outputs of eligible Teachers. Teacher influence depends on reliability, Student gates, observed error, and estimated risk.

A conceptual objective is:

\[
\mathcal{L}_{student} = \mathcal{L}_{supervised} + \lambda_{KD}\,\mathcal{L}_{reliability\text{-}weighted\ KD}
\]

The implemented KD path uses a Bernoulli KL-divergence term between softened Teacher and Student probabilities, with the usual temperature-squared compensation. Teachers whose observed error exceeds the configured threshold are excluded from KD. If no Teacher remains eligible, the KD contribution becomes zero and the supervised Student path can still train.

This design does **not** prove that the Student outperforms the best Teacher. That claim requires paired comparisons across multiple seeds and folds, followed by independent evaluation.

### OOF and Student Leakage Prevention

Teacher signals used to train the Student should be out-of-fold predictions. A Teacher prediction for a row that the same Teacher used during fitting can be overly optimistic and can contaminate the Student's training signal.

The `Teacher Interface Student` CLI path is optional; it is not enabled by default in every GUI or run path.

---

## Autonomous AI Feature Engineer

The Feature Engineer core is organized around a controlled candidate lifecycle:

```mermaid
flowchart LR
    A[Profile Schema] --> B[Plan Hypotheses]
    B --> C[Retrieve Experience]
    C --> D[Generate Candidates]
    D --> E[Typed Compile and Validate]
    E --> F[Fold-Local Evaluation]
    F --> G[Statistical Audit]
    G --> H[Reflect and Rank]
    H --> I[Persist Evidence]
    I --> J[Refine Search]
    J --> D
```

### Main Components

- `DataSchemaProfiler`: inspects data types, quality, cardinality, missingness, and column patterns.
- `SemanticColumnMapper`: assigns semantic roles to columns to help form more meaningful hypotheses.
- `TemporalAvailabilityMapper`: checks temporal availability contracts and feature-availability assumptions.
- `FeatureProgram`: represents a feature with its operations, parents, type, semantic intent, and provenance.
- `TypedFeatureCompiler`: validates types, parent columns, AST structure, and operators.
- `HybridCandidateGenerator`: generates candidates using bounded grammar and rules.
- `SupervisedRuleCandidateGenerator`: creates supervised combinations of numeric and categorical rules.
- `BoundedEvolutionaryCandidateGenerator`: performs constrained mutations of feature programs.
- Symbolic GP: searches for expressions using a restricted grammar and typed AST.
- `IndependentFeatureEvaluator`: evaluates candidates through fold-local procedures.
- `FeatureExperienceMemory`: stores search history and evaluation evidence.
- `OpenAICompatibleFeatureProvider` (optional): may provide metadata or hypotheses when configured; availability depends on the environment and settings.

### Four Main Candidate Families in Nested Discovery

1. Supervised rules.
2. Rule grammar.
3. Bounded evolutionary search.
4. Symbolic genetic programming.

Each generator must only receive data permitted for its current fold. The goal is not to create as many columns as possible; it is to identify transformations that add stable, genuinely available predictive information.

---

## Typed Feature DSL and Safe Compiler

A feature is represented as a typed program rather than arbitrary Python source code. Its main contract includes:

- Stable feature ID and name.
- An allowed operator.
- Parent columns.
- Input and output types.
- Formula and semantic intent.
- Feature-availability policy.
- Version and generating component.
- AST and operation parameters.
- Provenance and evaluation evidence.

### Representative Operators

| Family | Example operations |
|---|---|
| Unary numeric | `log1p_abs`, `signed_log1p`, `sqrt_abs`, `square` |
| Binary numeric | `product`, `absdiff`, `protected_div`, `relative_diff` |
| Categorical | `category_is` |
| Numeric and categorical | `numeric_by_category` |
| Text | `text_length`, `text_word_count`, `text_digit_count`, `text_alpha_ratio`, `text_number_extract` |
| Text and numeric | `text_number_delta` |
| Row-level text | `row_text_token_count`, `row_text_unique_ratio` |
| Text similarity | `text_token_jaccard` |
| Datetime | `datetime_year`, `datetime_month`, `datetime_dayofweek`, `datetime_hour` |
| Cyclical time | Sine/cosine mappings for month, weekday, and hour |
| Calendar | `datetime_is_weekend` |

### Safety and Correctness Contracts

- Operators must be on an explicit whitelist.
- Parent count and types must match the operator signature.
- Target, outcome, prohibited identifiers, and post-outcome columns cannot be used as ordinary feature inputs.
- A temporal feature cannot compile without a valid availability contract.
- A supplied AST must match the canonical feature program.
- Names and parameters are bounded and validated.
- Feature execution uses designated NumPy/Pandas dispatchers; generated Python text is not executed through `eval` or `exec`.
- Non-finite outputs are converted to missing values for fold-local preprocessing.

The current DSL is not an unrestricted general-purpose AST language. Feature-to-feature dependencies, arbitrary multi-stage formulas, and some complex feature families remain limited.

---

## Advanced Feature Families

The `V19_8_ADVANCED_FEATURES.py` module provides additional feature paths.

### 1. Historical and As-Of Features

For event-based and temporal data, supported feature concepts include:

- Historical lags.
- Exponentially weighted moving averages (EWMA).
- Windowed mean, median, standard deviation, minimum, maximum, and sum.
- Event counts and distinct-time counts.
- Time since the previous event.
- Average intervals between events.

Historical features must use only information available at the prediction time. Event time and ingestion/availability time are not interchangeable and are checked through separate temporal contracts.

### 2. Text and Cross-Modal Features

- Text length, word counts, and pattern counts.
- Extraction of explicit numbers from text and comparison with structured values.
- Use of same-row context and column descriptions.
- Text similarity across columns.
- PII redaction in the default text path.

An optional local embedding path uses multilingual E5. Model weights are **not included** in the bundle. If the local model is not enabled, the system may use lexical hashing and should label that fallback clearly—for example, `hashed_lexical_not_semantic`. A lexical hashing fallback is not a semantic embedding.

### 3. Symbolic Feature Discovery

`TypedSymbolicRegressionGenerator` uses a grammar and typed AST to construct and mutate formulas. This is a bounded internal implementation; it is not arbitrary code execution and should not be presented as equivalent to PySR.

### 4. Relational Features

Aggregates can be generated from related tables with explicit keys. For temporal tasks, the contracts should define event time, ingestion time, prediction cutoff, and—when labels are involved—label time. Static aggregation requires explicit opt-in and fold-separation checks.

### 5. Graph Features

Graph summaries can be built from edge tables, node identifiers, and timestamps. Edge limits and temporal cutoffs are intended to prevent accidental access to future information. Generalization on independent real-world graph benchmarks has not been established in this release.

### 6. Resource-Aware Search

`CostAwareResourceBandit` and `MultiPolicyResourceScheduler` allocate search budgets across feature-generator families. Supported policies include `random`, `round_robin`, `ucb`, `thompson`, and `contextual_ucb`.

The scheduler allocates search budget. It is **not**, by itself, a hard operating-system memory or CPU limiter.

---

## Feature Experience Memory and Lifecycle

`FeatureExperienceMemory` stores candidate and search experience in SQLite. Records can include:

- Stable feature and schema signatures.
- Generator family and consumed resources.
- Candidate status and acceptance/rejection reason.
- Fold-level and run-level evidence.
- Runtime cost.
- Previous errors and search history.
- Schema and checkpoint versions.

The feature lifecycle uses staged states. Under the documented contract, `oof_validated` requires completed nested OOF evaluation, at least two outer folds, and positive evidence with a confidence interval. Moving to `active` additionally requires evidence from at least two independent datasets, a rollback test, and explicit promotion authorization.

Experience memory is not unlimited autonomous learning. Historical results can guide future search, but a feature is not automatically authorized for model use merely because it exists in the registry.

---

## Data-Leakage Prevention

Leakage control is a central design requirement in V19.

### Nested Proposal Evaluation

The intended outer-evaluation procedure is:

```mermaid
flowchart TD
    A[Outer Training] --> B[Inner CV]
    B --> C[Inner Train]
    B --> D[Inner Validation]
    C --> E[Generate Candidate]
    E --> F[Compile / Fit Fold-Local State]
    F --> G[Evaluate on Matching Inner Validation]
    G --> H[Select Candidate Within Outer Training]
    H --> I[Refit on Permitted Outer Training]
    I --> J[Evaluate Once on Outer Validation]
```

Key rules:

1. A candidate generator sees only the relevant `Inner Train` data and labels.
2. `Inner Validation` is used only to evaluate the corresponding candidate; it is not passed to the generator.
3. Candidate selection and refinement occur inside the outer training partition.
4. `Outer Validation` is reserved for outer evaluation and must not influence feature construction or tuning.
5. The final holdout remains outside all development decisions.
6. In grouped cross-validation, a group must not appear in both training and validation for the same split.
7. In chronological cross-validation, time order and warm-up rules are respected, and eligible future rows are evaluated according to the defined protocol.
8. Historical features must also satisfy availability-time constraints; an older event timestamp alone is not sufficient proof that data was available at prediction time.

### Null Controls

Random-label controls help estimate false-promotion behavior. If the system repeatedly declares features useful on data with no real signal, the selection procedure or statistical controls cannot be considered reliable.

---

## Statistical Evaluation and Promotion Policy

### Performance Metrics

Depending on the task, evaluation can include:

- Accuracy and balanced accuracy.
- ROC-AUC and PR-AUC.
- Macro-F1.
- LogLoss.
- Brier score.
- Expected Calibration Error (ECE) and calibration quality.
- Computational cost, runtime, and resource use.

Accuracy alone is insufficient for imbalanced data. Model comparisons should be paired on the same splits so that sampling variation is not mistaken for a model improvement.

### Statistical Evidence

Feature discovery includes grouped result aggregation, bootstrap/confidence intervals, and multiple-testing controls such as Benjamini–Hochberg (BH/FDR). A positive result in one fold or for one model is not sufficient evidence for general acceptance.

### Champion / Challenger Policy

- A candidate remains experimental first.
- A previously consumed holdout is not independent promotion evidence.
- Protected metrics must remain within configured degradation limits.
- Promotion evidence should come from independent, predefined evaluation windows.
- Feature discovery and model promotion are separate decisions; promotion requires its own authorization.
- In V19.8.15 development, promotion is not automatic. The reported release evidence sets `promotion_authorized=false`.

---

## Online Learning, Drift, and Serving

The project contains software paths intended for streaming data and delayed labels:

- Append-only JSONL streams.
- HTTP ingress for events and labels.
- Bounded queues and backpressure control.
- Replay buffers.
- `partial_fit` for compatible estimators.
- Performance-degradation and drift monitoring.
- Shadow mode.
- Canary routing for eligible candidates.
- Checkpointing and rollback to protected artifacts.

### Detectors and Monitoring

The available configuration and code paths include PSI and drift-detection families such as Page-Hinkley and DDM. The presence of a detector in code does not prove its false-alarm rate or detection delay in a real environment. Those properties require controlled synthetic streams and, eventually, evaluation on real feeds.

### Live-Infrastructure Status

HTTP/stream and canary paths require an external producer, live traffic, and valid labels. This bundle does not provide a real production feed or generate production traffic by itself. Local tests cover limited queue, resume, and ingress behavior, but soak tests, concurrent-load tests, real delayed-label behavior, and live shadow/canary operation remain necessary.

---

## Kinship Rule Engine

The `V19_8_5_KINSHIP.py` module is a **deterministic rule engine** that derives relationships from structured facts. It is not an NLP model and not a trainable graph-neural network.

### Input Contract

- A people table with stable identifiers and required attributes such as gender.
- A fact table represented as `subject / predicate / object`.
- Queries over pairs of people.
- A family identifier to keep contexts separate.
- For temporal use, event time, ingestion time, query event time, and prediction time fields.

### Example Relationship Types

Depending on the supplied facts and configured ontology, supported relationship types include spouse, father, mother, daughter, son, sister, brother, aunt, uncle, niece, nephew, and multi-step summaries such as grandparent, grandchild, and cousin.

The engine does not infer a relationship from name or surname similarity. Unknown facts must not be converted into a definite relationship. Cultural or legal variations should be represented through an explicit, separate ontology.

### Existing Benchmark Result

The recorded synthetic benchmark contains 16 generated families, 259 people, 419 facts, and 4,556 ordered pairs. The reported Macro-F1 for the standard relationship set on the synthetic held-out set is 1.00.

**Correct interpretation:** this result demonstrates rule-engine consistency on generated families with structured facts. It does not establish relationship extraction from free text, images, real documents, or transfer to other cultural ontologies. UCI Kinship and CLUTRR were not run in this delivery.

---

## Single-File Bundle and Internal Components

The current distribution is packaged as a **single-file Python entry point**:

- One external Python file is the application entry point.
- Two internal archives are embedded in that file.
- The bundle contains 289 unique internal members.
- It includes 39 Python source files and 250 non-Python resources.
- Core modules are loaded into memory through an import loader; permanent source extraction is not required for ordinary imports.

### Main Internal Modules

| Module | Role |
|---|---|
| `V19_7_MASTER_SINGLEFILE` | Core, runner, GUI/CLI, Teacher portfolio, and orchestration. |
| `V19_8_FEATURE_ENGINEER` | Schema profiling, DSL, candidate generation, evaluation, and memory. |
| `V19_8_ADVANCED_FEATURES` | Historical, text, symbolic, relational, and graph features. |
| `V19_8_10_TEACHER_INTERFACE_STUDENT` | Connects Teacher signals to the Student. |
| `V19_8_7_TEACHER_ADAPTERS` | Extracts model-specific Teacher signals. |
| `V19_8_9_TEACHER_INTERFACE_AGGREGATOR` | Aggregates Teacher signals and masks. |
| `V19_8_5_KINSHIP` | Fact-based relationship reasoning. |
| `V19_8_11_RESOURCE_SANDBOX` | Runs selected feature tasks under POSIX resource limits. |
| `V19_8_11_RESOURCE_SCHEDULER` | Allocates search budget across generator families. |

### Bundle Inspection Commands

```bash
python V19_8_15_ONEFILE_AUDITED.py --bundle-info
python V19_8_15_ONEFILE_AUDITED.py --bundle-verify
python V19_8_15_ONEFILE_AUDITED.py --bundle-import-check
python V19_8_15_ONEFILE_AUDITED.py --bundle-resource-list
```

`--bundle-verify` checks archive hashes and CRCs, resource presence, Python-source compilation, and consistency of the embedded data. It does **not** rerun the regression test suite. It reports test evidence stored in the bundle; behavioral validation requires running the relevant tests.

---

## Installation and Usage

### 1. Requirements

The startup-check environment used for this release audit included:

- Python `3.13.5`
- NumPy `2.3.5`
- pandas `2.2.3`
- scikit-learn `1.8.0`
- joblib `1.5.3`
- SciPy `1.17.0`
- PyTorch `2.10.0+cpu`
- threadpoolctl `3.6.0`
- CatBoost `1.2.8`
- psutil `7.2.2`
- Optuna `4.8.0`

These are the versions in the recorded audit environment. Compatibility across all Python versions and operating systems is not guaranteed by this list.


### Required Libraries

The bundle embeds a `requirements.txt` with these dependency constraints:

| Package | Constraint in embedded `requirements.txt` | Main role |
|---|---:|---|
| `numpy` | `>=1.24` | Numeric arrays and low-level feature operations. |
| `pandas` | `>=2.0` | CSV, tabular data, and feature transformations. |
| `scikit-learn` | `>=1.3,<1.11` | Preprocessing, model interfaces, cross-validation, metrics, and classical Teachers. |
| `joblib` | `>=1.3` | Serialization and parallel/job execution utilities. |
| `scipy` | `>=1.10` | Statistical and numerical routines. |
| `torch` | `>=2.0` | Neural Student and distillation components. |
| `threadpoolctl` | `>=3.1` | Control/inspection of native numerical thread pools. |
| `catboost` | `>=1.2.8` | CatBoost Teacher. |
| `psutil` | `>=5.9` | Process and resource telemetry. |
| `optuna` | `>=4.0,<5` | Hyperparameter optimization. |

The version numbers in the earlier environment list are the versions recorded during the release audit; the constraints above are what the embedded installer file actually requests. They are not the same thing as a fully pinned, hash-locked environment.

### Optional Libraries

The bundle also includes `requirements-optional.txt`. Install from it only when you need the corresponding optional path:

| Package | Optional use |
|---|---|
| `sentence-transformers` | Local multilingual semantic embeddings. Model weights must be obtained separately. |
| `openml` | Downloading/running external OpenML benchmark datasets such as OpenML-CC18. |
| `featuretools` | Optional external feature-engineering research adapter. |
| `tsfresh` | Optional time-series feature extraction adapter. |
| `river` | Optional online-learning / streaming reference implementations. |
| `menelaus` | Optional drift-detection reference implementations. |
| `capymoa` | Optional stream-learning benchmark adapter. |

`PySR` is **not** installed by either requirements file. It requires a compatible Julia runtime and should be installed and tested separately. The core symbolic feature generator is a bounded native implementation; it does not require PySR.

### Python and Desktop Requirements

- The recorded audit environment used **Python 3.13.5**. This is the reference environment for this release, not a promise that every Python version or platform has been tested.
- Use a 64-bit Python installation on Windows. The project does not publish a complete cross-version compatibility matrix.
- The desktop GUI uses Python's `tkinter`. On Windows, verify it with `python -m tkinter`. Headless execution (`--headless`) avoids opening the GUI.
- A working C/C++ toolchain is not normally required when pip can install compatible prebuilt wheels for the dependencies. Package installation can still fail if a wheel is unavailable for the selected Python/platform combination.


### Windows 10 — PowerShell Quick Start

For a clean clone or downloaded repository, keep the application file in the repository root and name it exactly `V19_8_15_ONEFILE_AUDITED.py` (the uploaded archive may have an automatic suffix such as `(1)`; remove that suffix when renaming it).

Open PowerShell in that folder and run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python V19_8_15_ONEFILE_AUDITED.py --bundle-export requirements.txt --output requirements.txt
python -m pip install -r requirements.txt
python V19_8_15_ONEFILE_AUDITED.py --startup-check
python V19_8_15_ONEFILE_AUDITED.py --headless --profile smoke
```

If PowerShell blocks virtual-environment activation, use the Python executable inside the environment directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe V19_8_15_ONEFILE_AUDITED.py --startup-check
```

To export the optional dependency list without installing it:

```powershell
python V19_8_15_ONEFILE_AUDITED.py --bundle-export requirements-optional.txt --output requirements-optional.txt
```

Install individual optional packages only when their features are needed. For a 4 GB RAM computer, begin with `smoke` or `diagnostic`; do not start with `balanced` or `research`.

### 2. Export and Install Dependencies

The bundle embeds a `requirements.txt` file. Export it and install the dependencies with:

```bash
python V19_8_15_ONEFILE_AUDITED.py --bundle-export requirements.txt --output requirements.txt
python -m pip install -r requirements.txt
```

Some optional integrations require additional packages and, in the case of local embedding models, separately obtained model weights. See the dependency notes in the exported requirements file.

### 3. Initial Checks

```bash
python V19_8_15_ONEFILE_AUDITED.py --version
python V19_8_15_ONEFILE_AUDITED.py --startup-check
```

`--startup-check` checks the main file, embedded dataset and SQLite database, imports, and writable paths. It does **not** start model training.

### 4. Run Profiles

Lightweight path check:

```bash
python V19_8_15_ONEFILE_AUDITED.py --headless --profile smoke
```

Diagnostic run:

```bash
python V19_8_15_ONEFILE_AUDITED.py --headless --profile diagnostic
```

Balanced run:

```bash
python V19_8_15_ONEFILE_AUDITED.py --headless --profile balanced
```

Research-oriented run:

```bash
python V19_8_15_ONEFILE_AUDITED.py --headless --profile research
```

Use an external CSV:

```bash
python V19_8_15_ONEFILE_AUDITED.py --data path/to/train.csv --headless --profile smoke
```

Enable the Student path with the Teacher interface:

```bash
python V19_8_15_ONEFILE_AUDITED.py --headless --profile smoke --teacher-interface-student
```

Enable the hard resource sandbox on supported POSIX systems:

```bash
python V19_8_15_ONEFILE_AUDITED.py --headless --profile smoke --hard-sandbox
```

### 5. Additional CLI Checks

```bash
python V19_8_15_ONEFILE_AUDITED.py --self-test
python V19_8_15_ONEFILE_AUDITED.py --self-test-stream
python V19_8_15_ONEFILE_AUDITED.py --catboost-clone-check
python V19_8_15_ONEFILE_AUDITED.py --gui-self-test
```

The `--end` workflow orchestrates validation tests and a Master smoke run and is intended to write an `END_RESULT.json` report. **Platform caveat:** portions of the current END workflow rely on POSIX resource-sandbox tests. Do not assume that the full workflow is Windows-compatible merely because the CLI option exists. The packaged `end` / `end.bat` launchers also require review against the current single-file layout; use the Python entry point directly for the commands listed above.

---

## Compute Profiles and 4 GB RAM Guidance

| Profile | Purpose | General configuration |
|---|---|---|
| `smoke` | Lower-budget path validation | Fewer folds and iterations, fewer candidates, while retaining the main Teacher families. |
| `diagnostic` | Faster debugging and isolation of behavior | Limited folds and search; smaller Student network. |
| `balanced` | Default balanced profile | More budget than Smoke/Diagnostic; intended for systems with sufficient resources. |
| `research` | Heavy research evaluation | More folds, seeds, epochs, candidates, search, and bootstrap work. |

The profile is constructed through `RunConfig.for_profile()` and can be customized through `V19_MASTER_CONFIG.json`. An external configuration may override defaults. To reproduce a run, preserve the effective configuration alongside its report.

### Windows 10 with 4 GB RAM

Four gigabytes of RAM is constrained for concurrent execution of all expensive paths. On such a system:

- Run `startup-check` first, followed by `smoke` or `diagnostic`.
- Do not use the `research` profile as the initial configuration.
- Attempt a full `balanced` run only after measuring real memory use and reducing search, fold, and Teacher budgets as needed.
- `maximum_memory_mb = 4096` is **not** a hard operating-system memory cap. It is primarily a monitoring/configuration threshold.
- The available hard sandbox uses POSIX mechanisms such as CPU-time and address-space limits. Windows does not provide an equivalent implementation through this path; the sandbox also does not isolate the filesystem or network.

A successful startup check or small test does not guarantee that full training will finish within 4 GB of RAM. Actual memory consumption depends on the selected profile, libraries, parallelism, dataset, and active subsystems.

---

## Datasets and Outputs

### Embedded Titanic Dataset

The embedded reference dataset contains 891 rows and 12 columns:

`PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`.

The target is `Survived`. The embedded CSV and SQLite snapshot are checked using SHA-256 and should be consistent with one another.

### External CSV Input

Use `--data` to provide another CSV file. The task configuration must correctly identify the target and, when relevant, group IDs, event times, ingestion times, and label times. For data with temporal or group dependencies, a naive random split can produce overoptimistic evaluation.

### Run Outputs

Run artifacts are generally written under:

```text
V19_MASTER_OUTPUT/
```

Depending on the execution path and completed stages, outputs may include:

- Run ID and experiment journal.
- Configuration and manifest.
- Metrics and error reports.
- Checkpoints and model artifacts.
- Feature-discovery reports and registry data.
- Teacher and Student status.
- Stream/HTTP and replay logs.
- HTML dashboard.
- `MASTER_RESULT.json` or `END_RESULT.json` for the relevant workflow.

The presence of an artifact name in the architecture does not mean that every run will create it. The report produced by that specific run is the source of truth.

---

## Test Evidence and Reported Results

### V19.8.15 Bundle Checks

During the audit of the uploaded bundle:

- Internal archive hashes and CRCs were verified.
- 289 internal members were identified.
- All 39 embedded Python source files passed syntax/compile checks.
- Main active modules were imported through the in-memory loader.
- Startup Check passed.
- The embedded Titanic dataset (891 × 12) and SQLite snapshot were reported as integrity- and hash-consistent.

These checks establish bundle integrity and startup-path health; they do not establish final predictive quality.

### Targeted Test Evidence Retained from the V19.8.14 Development Bundle

| Area | Recorded result | Scope of interpretation |
|---|---:|---|
| Feature Discovery regression | 12/12 PASS | Targeted candidate and evaluator tests. |
| Nested proposal leakage | 3/3 PASS | Checks that validation data is not passed into the proposal generator. |
| Null-label controls | 3 completed runs, 0 false promotions | Recorded negative-control result. |
| Chronological nested evaluation | PASS | Temporal fold and coverage path. |
| Runtime consistency | 5/5 PASS | Runtime consistency tests. |
| POSIX resource sandbox | 7/7 PASS | POSIX only, within the tested sandbox scope. |
| Resource scheduler | 2/2 PASS | Budget-allocation policy tests. |
| Teacher adapters | 6/6 PASS | Extraction and shaping of Teacher signals. |
| Teacher OOF end-to-end | 2/2 PASS | Limited OOF execution path. |
| Teacher–Student interface | 5/5 PASS | Targeted interface tests. |
| Teacher full path | PASS | OOF shape `[120, 104]` and deployment shape `[20, 104]` in the test fixture. |
| Advanced Features | 18/18 PASS | Targeted tests for advanced feature paths. |
| Startup / compile / GUI smoke | PASS | Startup checks and GUI smoke in a supported environment. |

These are targeted test results retained from earlier development bundles included in the current package. `--bundle-verify` does **not** rerun them.

### Feature Discovery on Reported Datasets

In the recorded nested runs on four reference datasets:

| Dataset | Rows | Completed outer folds | Features approved for later use |
|---|---:|---:|---:|
| Titanic (grouped by Ticket) | 891 | 3 | 0 |
| Breast Cancer Wisconsin | 569 | 3 | 0 |
| Wine | 178 | 3 | 0 |
| Diabetes Regression | 442 | 3 | 0 |

Some candidates were initially selected in individual folds, but their evidence did not satisfy the full validation requirements. Therefore, none became approved features. This negative result demonstrates conservative gate behavior in those recorded runs; it does not mean the Feature Engineer can never find useful features.

### Synthetic Feature Discovery

In a controlled synthetic test with an injected pattern, the system identified a specific rule through nested OOF evaluation. The reported mean gain was `0.0742`, with an approximate 95% confidence interval of `[0.0636, 0.0839]`.

This is a **synthetic discovery power control**. It must not be presented as an observed Accuracy or LogLoss improvement on real-world data, nor as authorization to promote a Champion.

### Synthetic Kinship Benchmark

The structured synthetic Kinship benchmark reported Macro-F1 of `1.00` for 12 standard relationships. The scope and limitations are described in [Kinship Rule Engine](#kinship-rule-engine).

---

## Known Limitations

The following limitations should remain explicit in project documentation and future reports:

1. A complete, independently verified Master run containing all Teachers, Student, Feature Engineer, checkpointing, and final artifact production has not been established for this release. The recent audit's Smoke run reached the environment time limit.
2. The older full Feature Engineer regression workflow has encountered timeouts in some attempts. Targeted tests are not a substitute for a complete regression run.
3. A full multi-seed, multi-fold 11-Teacher OOF/Student run and paired comparison against the best Teacher are still required.
4. The complete Teacher/KD ablation and corruption matrix has not been finished.
5. No feature was approved for Challenger use in the four reported nested dataset runs.
6. OpenML-CC18 has not been run as a complete benchmark suite.
7. Independent real-world benchmarks for relational/graph features, cross-dataset transfer, and multilingual Persian/Arabic data are incomplete.
8. The multilingual E5 model and its weights are not embedded in the bundle. Without local weights, the text path can use a lexical fallback only.
9. UCI Kinship and CLUTRR were not run in this delivery.
10. A real external producer, labeled feed, delayed-label pipeline, soak/load tests, and live canary traffic have not been supplied.
11. The independent evaluation windows required for promotion are incomplete; promotion remains locked.
12. The POSIX resource sandbox is not complete filesystem/network/credential isolation and does not have an equivalent hard implementation through the current Windows path.
13. `maximum_memory_mb` is not a hard operating-system RAM limit.
14. The `--end` workflow and bundled launchers have platform/layout caveats on Windows; use direct Python CLI commands and validate each relevant path on the target operating system.

---

## Development Roadmap

### Priority P0 — Complete End-to-End Reliability

- Complete a full Master Smoke run with reports and resource measurements.
- Test resume behavior after forced process termination at checkpoint and SQLite boundaries.
- Pin dependency versions and hashes in a clean environment.
- Complete Feature Engineer regression tests with explicit budgets and timeouts.
- Test cancellation, resumption, and parity during long runs.
- Align legacy launchers with the current single-file distribution.

### Priority P1 — Teacher–Student and Feature Quality

- Run all 11 Teachers through complete nested OOF with multiple seeds and folds.
- Perform paired comparisons of the best Teacher, ensemble, Student-only, and distillation variants.
- Complete controlled Teacher ablation and corruption tests.
- Measure Student LogLoss, Brier score, ECE, calibration, latency, RAM, and stability.
- Test feature-memory transfer using leave-one-dataset-out evaluation.
- Run OpenML-CC18 and additional independent datasets.

### Priority P2 — Online, Semantic, and Relational Generalization

- Connect a real producer and test delayed labels, idempotency, replay, and load.
- Define independent temporal windows and measure drift false-positive rate and detection delay.
- Validate Shadow → Canary → Rollback using real traffic and labels.
- Enable local E5 embeddings and evaluate Persian/Arabic text separately.
- Run CLUTRR/UCI Kinship and independent relational/graph benchmarks.
- Improve symbolic simplification and compare against specialized tools independently.

### Promotion and Protection

Until the required independent evidence, rollback tests, robustness criteria, and separate authorization are available, the baseline, holdout, and Champion should remain unchanged.

---

## Research References

These references inform architecture and comparison. Results reported in papers are not experimental results from V19.

1. **OpenFE — Automated Feature Generation with Normalizing Flows**, ICML 2023.  
   https://proceedings.mlr.press/v202/zhang23ay
2. **BOHB — Robust and Efficient Hyperparameter Optimization at Scale**, ICML 2018.  
   https://proceedings.mlr.press/v80/falkner18a.html
3. **OpenML Benchmarking Suites / OpenML-CC18.**  
   https://docs.openml.org/benchmark/
4. **Featuretools — Deep Feature Synthesis and cutoff_time.**  
   https://docs.featuretools.com/en/latest/getting_started/afe.html
5. **Feast — Point-in-time joins.**  
   https://docs.feast.dev/
6. **multilingual-E5 model card.**  
   https://huggingface.co/intfloat/multilingual-e5-base
7. **PySR documentation.**  
   https://pysr.ai/
8. **FAMOSE: A ReAct Approach to Automated Feature Discovery.**  
   https://arxiv.org/abs/2602.17641
9. **TILE: Bridging LLMs and Table Foundation Models for Tabular Learning with Strings.**  
   https://arxiv.org/abs/2610.17065

---

## License and Contributions

Before publishing the repository, add a `LICENSE` file, data-use policy, and contribution guidelines that reflect the actual ownership and licenses of the code and datasets. This README does not make a legal licensing claim on behalf of the project.

When opening an issue, include:

- Exact application version and file hash.
- Operating system and Python version.
- Selected profile and effective configuration.
- Data hash and schema, without exposing personal information.
- Command used and last successfully completed stage.
- Full error and relevant run report.
- Seed and split protocol, when applicable.

---

**V19.8.15-development — Architecture, algorithm, evaluation methodology, and release-status documentation.**

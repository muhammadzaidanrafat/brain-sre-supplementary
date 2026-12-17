# MySRE Evaluation Supplementary

## Purpose and usage rules

This directory contains scripts, datasets, model outputs, and evaluation results for MySRE experiments. This guide describes each script, its CLI arguments, the order for running the pipeline, and its default output locations.

Run commands from the backend-sre/backend-sre repository root with the project Python environment activated, for example:

~~~bash
source .venv/bin/activate
~~~

Before running scripts that use AI, make sure the AI Gateway configuration is available in the backend-sre/backend-sre root .env file. Scripts that use the database also require valid ArcadeDB/PostgreSQL configuration. The harness must be run with MYSRE_EVALUATION_ENV=test. You do not need to start a separate FastAPI server for the harness because the script opens the app lifespan in its own process.

All executable scripts accept --help to display their arguments. Helper modules are not run directly.

All runner output defaults point to working directories without the FINAL- prefix. FINAL-* directories contain final artifacts. Do not direct custom output options to FINAL-* directories.

## Directory map

| Directory | Contents / purpose |
|---|---|
| evaluation-scripts/ | Runners, synthetic-reference generators, evaluator, helpers, and report generator. |
| SAMPLE-PDF/ | The 60 default input PDFs for the synthetic node generator, baseline, Old MySRE, and MySRE harness. |
| SYNTHETIC-DATASET/ | Working area for synthetic references. It was copied from the final dataset as a starting point; generators write to this area. |
| EVALUATION-OUTPUT/ | Working area for caches, evaluation results, edge matrices, and reports/figures. It was copied from the final evaluation results as a starting point. |
| BASELINE-OUTPUT/ | Outputs and cache created by run_baseline.py. |
| OLD-MYSRE-OUTPUT/ | Outputs and cache created by run_old_mysre.py. |
| MYSRE-OUTPUT/ | Harness output organized by project ID. |
| MODEL-OUTPUTS/RUNS/ | Archived harness exports from previous runs. The harness now writes to MYSRE-OUTPUT/ by default. |
| FINAL-MODEL-OUTPUTS/ | Final node, edge, and cache artifacts for baseline, MySRE, and Old MySRE. |
| FINAL-SYNTHETIC-DATASET/ | Final synthetic node and edge references, annotation workbook, and context bundles. |
| FINAL-EVALUATION-OUTPUT/ | Final copies of evaluation results, matrices, caches, report PDFs, and images. |

## Script list

| Script | Purpose | Default output |
|---|---|---|
| ablation_report.py | Creates comparison figures and PDFs from existing node evaluation results and edge matrices. It does not run the AI judge. | EVALUATION-OUTPUT/FIGURES/node/ and EVALUATION-OUTPUT/FIGURES/edge/ |
| backend_sre_harness.py | Runs MySRE ingestion from PDFs and exports nodes/edges, run status, audit, and run-scoped cleanup. | MYSRE-OUTPUT/{project_id}/ |
| deepeval_adapter.py | Adapter connecting the node evaluator to DeepEval and the AI Gateway. | Does not write files by itself. |
| evaluation_prompts.py | Evaluation rubrics, schemas, and prompts. The orchestrator AI judge is used for nodes. | Does not write files. |
| evaluation_utils.py | Shared functions for loading inputs, caches, evaluator results, matrices, and reports. | EVALUATION-OUTPUT/CACHE/, RESULTS/, REPORT/, and supporting artifacts. |
| orchestrator_evaluator.py | Runs the AI judge for each node pillar; matrix mode calculates edge TP/FP/FN/TN per pillar without an LLM. | EVALUATION-OUTPUT/CACHE/, RESULTS/, and MATRIX/. |
| run_baseline.py | Generates baseline nodes and edges from PDFs using parsing + an LLM. | BASELINE-OUTPUT/NODE/, EDGE/, and CACHE/. |
| run_old_mysre.py | Runs the Old MySRE parsing, node extraction, and edge-generation flow. | OLD-MYSRE-OUTPUT/NODE/, EDGE/, and CACHE/. |
| synthetic_edge_references_generator.py | Generates a synthetic edge reference for each article pair, along with audit data and a cache. | SYNTHETIC-DATASET/EDGE/, EDGE/AUDIT/, and SYNTHETIC-DATASET/CACHE/. |
| synthetic_node_references.py | New name for synthetic_node_references_v2.py. Builds the anchor index and context bundles, then generates synthetic node references. | SYNTHETIC-DATASET/NODE/ANCHORS/, CONTEXT-BUNDLES/, OUTPUT/, and CHUNK-REGISTRY/. |

## Reproduction workflow

1. Prepare synthetic node references: XLSX → anchor query index → context bundle → synthetic node reference.
2. Prepare synthetic edge references for each article pair.
3. Run the baseline, Old MySRE, and MySRE harness models to generate nodes/edges.
4. Evaluate nodes with the AI judge through orchestrator_evaluator.py.
5. Evaluate edges by calculating the TP/FP/FN/TN confusion matrix through orchestrator matrix mode; no AI judge is used for edges.
6. Create figures and PDFs with ablation_report.py.

### Current path integration limitations

- synthetic_node_references.py writes newly generated node references to SYNTHETIC-DATASET/NODE/OUTPUT/. To evaluate them, pass that path through --synthetic-node-reference-dir. Without this option, the orchestrator reads SYNTHETIC-DATASET/NODE/.
- synthetic_edge_references_generator.py currently reads its input node references from Evaluation-Testing-IEEE-FORK-5/SYNTHETIC-NODE-REFERENCES/. The edge generator does not yet use the node output from the synthetic node stage above.
- orchestrator_evaluator.py looks for MySRE outputs in MYSRE-OUTPUT/NODE/ and MYSRE-OUTPUT/EDGE/. The harness writes to MYSRE-OUTPUT/{project_id}/NODE/ and EDGE/. Since the orchestrator does not yet provide an option to change the model output directory, harness output cannot be passed directly to MySRE evaluation modes without aligning the paths.
- FINAL-* directories are not default runner output locations. Use the working locations listed below.

# Per-script guide

## 1. backend_sre_harness.py

Runs the backend MySRE flow for PDFs in the input directory. The harness calls the app lifespan directly in the Python process; you do not need to start a separate FastAPI server. Backend service dependencies and AI Gateway configuration must still be available through the project environment.

Required environment variable:

~~~bash
MYSRE_EVALUATION_ENV=test
~~~

By default, the harness skips the PostgreSQL chunk uploader and processes all PDFs. After all PDFs finish, the harness exports node/edge JSON. If artifact validation passes, the harness then cleans graph and PostgreSQL data for the run scope. Cleanup occurs after the entire batch, not after each PDF. If validation fails, automatic cleanup does not run.

### CLI arguments

| Argument | Default | Purpose |
|---|---|---|
| --input-dir | Evaluation-Supplementary/SAMPLE-PDF/ | Input PDF directory. |
| --output-root | Evaluation-Supplementary/MYSRE-OUTPUT/ | Output root; the normal published output is {output-root}/{project_id}/. |
| --user-id | Required, except with --cleanup-run-dir | User UUID for the evaluation scope. |
| --project-id | Required, except with --cleanup-run-dir | Project UUID for the evaluation scope and output directory name. |
| --limit | All PDFs | Maximum number of PDFs to process. Minimum value is 1. |
| --concurrency | 3 | Number of PDFs processed in parallel; valid range is 1 to 3. |
| --force | Off | Hard-deletes graph/PostgreSQL data for this user/project and removes previous run output before running again. |
| --export-db | Off | Exports existing database data for the user/project; does not ingest or clean up data. |
| --cleanup-run-dir | None | Retries cleanup for a run that has been published and has pending/interrupted cleanup. Identity is read from RUN-STATUS.json in the run directory. |
| --help | — | Displays argument help. |

### Run ingestion and export

This example creates new user and project UUIDs, then processes three PDFs with concurrency set to one:

~~~bash
USER_ID=$(python3 -c 'import uuid; print(uuid.uuid4())')
PROJECT_ID=$(python3 -c 'import uuid; print(uuid.uuid4())')

MYSRE_EVALUATION_ENV=test python3 Evaluation-Supplementary/evaluation-scripts/backend_sre_harness.py \
  --user-id "$USER_ID" \
  --project-id "$PROJECT_ID" \
  --limit 3 \
  --concurrency 1
~~~

Omit --limit to process all PDFs. While the process is running, output is written to MYSRE-OUTPUT/{project_id}.staging/ and then published to MYSRE-OUTPUT/{project_id}/ after validation passes. The published directory contains RUN-STATUS.json, NODE/, EDGE/, and AUDIT/.

Do not use --force unless you intend to refresh that user/project scope. This option deletes data in that database scope before the run and removes the matching previous output directory.

### Export database data without ingestion

Use the user and project UUIDs whose data already exists in the database:

~~~bash
MYSRE_EVALUATION_ENV=test python3 Evaluation-Supplementary/evaluation-scripts/backend_sre_harness.py \
  --user-id "$USER_ID" \
  --project-id "$PROJECT_ID" \
  --export-db
~~~

This mode creates a unique export directory named MYSRE-OUTPUT/{project_id}.export-{run_id}/. It does not accept --limit, --force, or --cleanup-run-dir and does not clean up the database.

### Retry run cleanup

If the run has been published and cleanup status is CLEANUP_PENDING, or the process stopped during cleanup, run:

~~~bash
MYSRE_EVALUATION_ENV=test python3 Evaluation-Supplementary/evaluation-scripts/backend_sre_harness.py \
  --cleanup-run-dir "Evaluation-Supplementary/MYSRE-OUTPUT/$PROJECT_ID"
~~~

Do not include --user-id or --project-id; identity is read from the run status. This option cannot be combined with --limit, --force, or --export-db.

## 2. synthetic_node_references.py

The current filename is synthetic_node_references.py; it was previously named synthetic_node_references_v2.py. The script has three separate operations. The default PDF input is Evaluation-Supplementary/SAMPLE-PDF/. The default workbook is SYNTHETIC-DATASET/NODE/ANCHORS/pdf-sample-dataset-annotation.xlsx.

### CLI arguments

| Argument | Default | Purpose |
|---|---|---|
| --anchor-builder | Off | Builds ANCHORS/annotation_query_index.json from the workbook. Does not run LLM generation. |
| --context-build | Off | Builds context bundles from the anchor index and PDFs; this stage does not use an LLM. |
| --limit | 0 (all documents) | Document limit for context building or generation. |
| --worker | 1 | Number of worker threads. |
| --input-dir | Evaluation-Supplementary/SAMPLE-PDF/ | Input PDF directory. |
| --annotation | SYNTHETIC-DATASET/NODE/ANCHORS/pdf-sample-dataset-annotation.xlsx | XLSX workbook with Annotation and Documents sheets. |
| --anchor-index | SYNTHETIC-DATASET/NODE/ANCHORS/annotation_query_index.json | Anchor builder output and input for context building/generation. |
| --force | Off | Bypasses the cache and rebuilds the selected context/generation artifacts. |
| --help | — | Displays argument help. |

### Run sequence

1. Build the anchor index from the workbook:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_node_references.py \
  --anchor-builder
~~~

2. Build context bundles for all PDFs:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_node_references.py \
  --context-build
~~~

3. Generate synthetic node references with an LLM:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_node_references.py
~~~

To limit context building and generation to three PDFs, add --limit 3 to each relevant command. Use --force when context bundles or node results need to be rebuilt. Node results are stored in SYNTHETIC-DATASET/NODE/OUTPUT/; anchors, context bundles, cache, and chunk registry are stored at their respective locations listed in the script table.

## 3. synthetic_edge_references_generator.py

Generates one synthetic edge JSON file per article pair. The default input node-reference directory is fixed to Evaluation-Testing-IEEE-FORK-5/SYNTHETIC-NODE-REFERENCES/; this script does not have an --input-dir argument. The default output is SYNTHETIC-DATASET/EDGE/ with cache in SYNTHETIC-DATASET/CACHE/.

### CLI arguments

| Argument | Default | Purpose |
|---|---|---|
| --node-limit | All documents | Limits the number of node documents before pairs are formed; N documents produce at most C(N,2) pairs. |
| --pair-ids | All pairs | Filters pairs using one comma-separated string of IDs, for example 001__002,001__003. |
| --force | Off | Ignores matching cache/hash and regenerates every selected pair. |
| --cache-mode | resume | resume uses the cache; regenerate rebuilds the cache from valid JSON output and then creates missing/invalid pairs. |
| --worker | 10 | Number of parallel threads; valid range is 1 to 10. |
| --output-dir | SYNTHETIC-DATASET/EDGE/ | Pair output directory and AUDIT subdirectory. The cache remains in SYNTHETIC-DATASET/CACHE/ with a name corresponding to the output directory. |
| --help | — | Displays argument help. |

### Examples

Three documents produce at most three pairs:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_edge_references_generator.py \
  --node-limit 3 \
  --worker 1
~~~

Filter specific pairs:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_edge_references_generator.py \
  --pair-ids 001__002,001__003 \
  --worker 1
~~~

The default cache mode is resume. Use --force to repeat all selected pairs. --cache-mode regenerate only rebuilds the cache from valid JSON and generates missing/invalid pairs.

## 4. run_baseline.py

Reads PDFs from SAMPLE-PDF/ and creates baseline node and edge outputs. By default, the script processes all PDFs. It does not provide input-dir or output-dir arguments; input/output locations are defined by constants in the file.

### CLI arguments

| Argument | Default | Purpose |
|---|---|---|
| --limit | All PDFs | Maximum number of PDFs. If set, the value must be at least 1. |
| --force | Off | Bypasses the cache and regenerates the selected outputs. |
| --workers | 5 | Number of parallel workers for nodes/edges; minimum is 1. |
| --help | — | Displays argument help. |

### Examples

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_baseline.py
~~~

Process three PDFs with one worker:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_baseline.py \
  --limit 3 \
  --workers 1
~~~

Add --force to regenerate outputs instead of using the cache. Outputs are stored in BASELINE-OUTPUT/NODE/, EDGE/, and CACHE/.

## 5. run_old_mysre.py

Runs the Old MySRE flow for all PDFs in SAMPLE-PDF/: local ingestion/preprocessing, node extraction, then edge generation. It does not have input-dir or output-dir arguments.

### CLI arguments

| Argument | Default | Purpose |
|---|---|---|
| --limit | All PDFs | Maximum number of PDFs. If set, the value must be at least 1. |
| --force | Off | Bypasses the cache and regenerates the selected artifacts. |
| --workers | 5 | Number of edge-generation workers; minimum is 1. |
| --help | — | Displays argument help. |

### Examples

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_old_mysre.py
~~~

Process three PDFs with one worker:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_old_mysre.py \
  --limit 3 \
  --workers 1
~~~

Outputs are stored in OLD-MYSRE-OUTPUT/NODE/, EDGE/, and CACHE/, including the ingestion cache and run summary.

## 6. orchestrator_evaluator.py

The orchestrator has two types of operation:
- --mode runs the AI judge for nodes only.
- --mode-matrix calculates the edge confusion matrix without an LLM.

The two are mutually exclusive: select exactly one. The script has no output-directory argument; outputs are written to EVALUATION-OUTPUT/.

### Node modes with AI judge

Available --mode values:

| Mode | Model output read |
|---|---|
| node-baseline | BASELINE-OUTPUT/NODE/ |
| node-mysre | MYSRE-OUTPUT/NODE/ |
| node-mysre-twostep | MYSRE-OUTPUT/NODE/ |
| node-mysre-archetype | MYSRE-OUTPUT/NODE/ |
| node-mysre-rerank | MYSRE-RERANK-OUTPUT/NODE/ |
| node-old-mysre | OLD-MYSRE-OUTPUT/NODE/ |

### Edge matrix modes

Available --mode-matrix values:

| Mode | Model output read |
|---|---|
| edge-baseline | BASELINE-OUTPUT/EDGE/ |
| edge-mysre | MYSRE-OUTPUT/EDGE/ |
| edge-old-mysre | OLD-MYSRE-OUTPUT/EDGE/ |

Matrix mode compares each model output's has_edge prediction against the synthetic edge reference. Each pillar is assigned to TP, FP, FN, or TN. This mode does not call DeepEval or an LLM.

### CLI arguments

| Argument | Default | Purpose / limitations |
|---|---|---|
| --mode | None | One of the node modes above. Required when --mode-matrix is not used. |
| --mode-matrix | None | One of the edge matrix modes above. Required when --mode is not used. |
| --limit | No limit | Maximum number of node evaluation rows or edge matrix pairs. |
| --force | Off | Forces node reevaluation even if the cache is valid. Does not apply to matrix mode. |
| --doc-ids | All selected documents | Filters node documents; only for --mode. Accepts multiple IDs. |
| --synthetic-node-reference-dir | SYNTHETIC-DATASET/NODE/ | Location of node references for node mode. |
| --skip-missing-references | Off | Skips runner outputs without a synthetic node reference and records the skipped IDs. |
| --pair-ids | All selected pairs | Filters edge matrix pairs; only for --mode-matrix. Accepts multiple IDs as separate arguments. |
| --help | — | Displays argument help. |

### Example: node evaluation

For node references already in SYNTHETIC-DATASET/NODE/:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode node-baseline
~~~

To use newly generated synthetic nodes from NODE/OUTPUT/:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode node-baseline \
  --synthetic-node-reference-dir Evaluation-Supplementary/SYNTHETIC-DATASET/NODE/OUTPUT/
~~~

Change the mode to node-old-mysre to evaluate Old MySRE. To limit documents, for example, use --doc-ids 001 002. Use --force only when you want to rerun an evaluation whose cache is still valid.

### Example: edge confusion matrix

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode-matrix edge-baseline
~~~

Mode for Old MySRE:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode-matrix edge-old-mysre \
  --pair-ids 001__002 001__003
~~~

Matrix JSON and Markdown files are written to EVALUATION-OUTPUT/MATRIX/.

**MySRE paths are not directly connected yet.** The harness writes to MYSRE-OUTPUT/{project_id}/NODE|EDGE, while node-mysre and edge-mysre modes read MYSRE-OUTPUT/NODE|EDGE. The orchestrator currently has no argument to change the model output directory.

## 7. ablation_report.py

Creates figures and PDFs from existing evaluator files. This script does not run the AI judge or recalculate the edge matrix. The --mode and --systems arguments are required.

### CLI arguments

| Argument | Default | Purpose |
|---|---|---|
| --mode | Required | node, edge, or all. |
| --systems | Required | Comma-separated models: baseline,mysre,old_mysre. Maximum of three unique systems. |
| --results-dir | EVALUATION-OUTPUT/RESULTS/ | Directory containing node evaluation result files; also the source of edge results when --edge-source results. |
| --matrix-dir | EVALUATION-OUTPUT/MATRIX/ | Directory containing edge matrix files. |
| --edge-source | matrix | matrix or results. Defaults to matrix, matching the edge TP/FP/FN/TN workflow. |
| --output-dir | EVALUATION-OUTPUT/FIGURES/ | Root directory for figures and PDFs; the script creates node/ and edge/ subdirectories. |
| --help | — | Displays argument help. |

### Example: node and edge reports

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/ablation_report.py \
  --mode all \
  --systems baseline,mysre,old_mysre
~~~

Mode all requires three corresponding node result files in RESULTS/ and three edge matrix files in MATRIX/. Outputs are written to EVALUATION-OUTPUT/FIGURES/node/ and edge/.

Node-only report:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/ablation_report.py \
  --mode node \
  --systems baseline,mysre,old_mysre
~~~

## 8. deepeval_adapter.py

This module has no CLI. It is called by orchestrator_evaluator.py for node evaluation with the AI judge through the AI Gateway. Run the orchestrator rather than this adapter directly.

## 9. evaluation_prompts.py

This module has no CLI. It contains the rubric/schema/prompt imported by the evaluator. Run orchestrator_evaluator.py to use the node evaluation prompt.

## 10. evaluation_utils.py

This module has no CLI. It provides loaders, cache functions, normalization, result aggregation, and writer utilities for evaluator components. Outputs are created when these functions are called by the orchestrator, under EVALUATION-OUTPUT/.

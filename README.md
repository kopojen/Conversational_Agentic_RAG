# Conversational Agentic RAG - QReCC

This project implements two pipelines for conversational question answering on the QReCC dataset:
- **SeaKR**
- **Our simple Agentic RAG**

## Quick Start

### 1. Activate Virtual Environment

```bash
source /home/intern/agentic-rag/SeaKR/.venv/bin/activate
```

### 2. Elasticsearch Setup

Elasticsearch is already configured and ready to use at:
```
/home/intern/agentic-rag/SeaKR/data/elasticsearch-7.17.9/
```

Verify it's running:
```bash
curl http://localhost:9200
```

If not running, start it:
```bash
cd /home/intern/agentic-rag/SeaKR/data/elasticsearch-7.17.9
./bin/elasticsearch &
```

The QReCC passages index (`qrecc_passages`) is already created and ready to use.

### 3. Run SeaKR

```bash
cd SeaKR
bash run_qrecc.sh
```

### 4. Run Agentic-RAG

```bash
cd ../agentic-rag
bash run_agentic_qrecc.sh
```

## Evaluation

### Evaluate SeaKR Results

```bash
cd SeaKR
python eval.py \
  --input <PATH_TO_YOUR_RESULTS> \
  --answer-col "Final Answer" \
  --gold-col "ground_truth" \
  --per-item-csv eval_scores.csv
```

### Evaluate Agentic-RAG Results

```bash
cd SeaKR
python eval.py \
  --input ../agentic-rag/outputs/results.jsonl \
  --answer-col "Final Answer" \
  --gold-col "ground_truth" \
  --per-item-csv eval_scores.csv
```

### Evaluation Metrics

The evaluation script computes:
- **EM** (Exact Match) - Percentage of exact matches after normalization
- **F1** (Token-level F1) - Token overlap between prediction and reference
- **Precision & Recall** - Token-level metrics

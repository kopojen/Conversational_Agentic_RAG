# Our Agentic-RAG Pipeline

Agentic-RAG implements an iterative agent loop that combines retrieval and reasoning for conversational question answering on the QReCC dataset.

## How to Run

Activate the virtual environment first:
```bash
source /home/intern/agentic-rag/SeaKR/.venv/bin/activate
```

Then simply run:
```bash
bash run_agentic_qrecc.sh
```

## Usage

### Running Agentic-RAG

**Using the bash script**:
```bash
bash run_agentic_qrecc.sh
```

**Using Python directly**:
```bash
python3 agentic_qrecc.py \
  --model-path /home/intern/agentic-rag/SeaKR/model/Llama-2-7b-chat-hf \
  --qrecc-path ../qrecc/qrecc_test_sample1000.json \
  --es-host localhost \
  --es-port 9200 \
  --es-index qrecc_passages \
  --output ../outputs/agentic_qrecc_llama2-7b.jsonl \
  --max-turns 5 \
  --topk 5 \
  --max-samples 1000
```

### Parameters

- `--model-path` *(required)* - Path to Llama model
- `--qrecc-path` *(required)* - Path to QReCC dataset JSON
- `--es-host` - Elasticsearch host (default: localhost)
- `--es-port` - Elasticsearch port (default: 9200)
- `--es-index` - Elasticsearch index name (default: qrecc_passages)
- `--output` *(required)* - Output JSONL file path
- `--max-turns` - Maximum agent iterations (default: 5)
- `--topk` - Number of passages to retrieve per query (default: 5)
- `--max-samples` - Limit examples to process (default: all)
- `--device` - Device to run on: cuda or cpu (default: cuda)
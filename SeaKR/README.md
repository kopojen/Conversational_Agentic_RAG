# SeaKR

## How to Run

Activate the virtual environment first:
```bash
source /home/intern/agentic-rag/SeaKR/.venv/bin/activate
```

Then simply run:
```bash
bash run_qrecc.sh
```

## Usage

### Running SeaKR

**Using the bash script**:
```bash
bash run_qrecc.sh
```

**Using Python directly**:
```bash
python main_qrecc.py \
    --dataset_path ../qrecc/qrecc_test_sample1000.json \
    --retriever_port 9200 \
    --model_name_or_path /home/intern/agentic-rag/SeaKR/model/Llama-2-7b-chat-hf \
    --served_model_name Llama-2-7b-chat-hf \
    --save_dir outputs/qrecc_llama2_test \
    --max_reasoning_steps 7 \
    --max_samples 500 \
    --max_docs 5 \
    --eigen_threshold -6.0 \
    --selected_intermediate_layer 16
```

### Parameters

- `--model_name` - LLM model to use (default: llama-2-7b-chat-hf)
- `--dataset` - Dataset name (default: qrecc)
- `--max_samples` - Limit number of examples to process
- `--output_dir` - Output directory for results
- `--topk` - Number of retrieved passages (default: 5)

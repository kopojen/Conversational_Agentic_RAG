#!/bin/bash

echo "Running agentic RAG on QReCC with Llama-2-7B-chat-hf..."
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

echo "Done!"
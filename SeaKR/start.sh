python main_multihop.py \
    --n_shot 10 \
    --retriever_port 9200 \
    --dataset_name twowikihop \
    --eigen_threshold -6.0 \
    --save_dir "outputs/twowikihop" \
    --model_name_or_path /home/intern/agentic-rag/SeaKR/model/Llama-2-7b-chat-hf \
    --served_model_name Llama-2-7b-chat-hf \
    --max_reasoning_steps 7 \
    --max_docs 5
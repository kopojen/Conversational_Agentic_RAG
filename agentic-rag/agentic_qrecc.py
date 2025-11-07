"""
Agentic RAG for QReCC dataset using local Llama model and Elasticsearch retrieval.

Usage:
python agentic_qrecc.py \
  --model-path /home/intern/agentic-rag/SeaKR/model/Llama-2-7b-chat-hf \
  --qrecc-path ../ml-qrecc/dataset/qrecc_test.json \
  --es-host localhost \
  --es-port 9200 \
  --es-index qrecc_passages \
  --output ../outputs/agentic_qrecc.jsonl \
  --max-turns 5 \
  --topk 5
"""

from __future__ import annotations
import os, sys, json, orjson, re, argparse, pathlib, random
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from tqdm import tqdm
from rank_bm25 import BM25Okapi
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from elasticsearch import Elasticsearch

TEMPERATURE = 0.2
SEED = 7

@dataclass
class Passage:
    pid: str
    text: str
    title: Optional[str] = None

@dataclass
class Retrieved:
    pid: str
    score: float
    text: str
    title: Optional[str] = None

def set_seed(seed: int = SEED):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "rb") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(b'\xef\xbb\xbf'):
                line = line.lstrip(b'\xef\xbb\xbf')
            try:
                data.append(orjson.loads(line))
            except orjson.JSONDecodeError as e:
                print(f"Warning: skip invalid JSON in {path} at line {lineno}: {e}", file=sys.stderr)
                continue
    return data

def load_qrecc(path: str) -> List[Dict[str, Any]]:
    """Load QReCC dataset JSON file"""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    items = []
    for conv_idx, conversation in enumerate(data):
        context = conversation.get('Context', [])
        question = conversation.get('Question', '')
        rewrite = conversation.get('Rewrite', question)  # Use Rewrite field, fallback to Question
        answer = conversation.get('Answer', '')
        turn_no = conversation.get('Turn_no', 1)
        conv_no = conversation.get('Conversation_no', 1)
        
        qid = f"qrecc_c{conv_no}_t{turn_no}"
        
        # Build conversation history
        conversation_history = []
        if context:
            for ctx_item in context:
                if isinstance(ctx_item, dict):
                    if 'Q' in ctx_item and 'A' in ctx_item:
                        conversation_history.append(ctx_item['Q'])
                        conversation_history.append(ctx_item['A'])
                elif isinstance(ctx_item, str):
                    conversation_history.append(ctx_item)
        
        items.append({
            "id": qid,
            "question": rewrite,  # Use rewrite as the question
            "original_question": question,  # Keep original for reference
            "answer": answer,
            "conversation_history": conversation_history,
            "turn_no": turn_no,
            "conversation_no": conv_no
        })
    
    return items

class ElasticsearchRetriever:
    """Retrieve passages from Elasticsearch"""
    def __init__(self, host: str = "localhost", port: int = 9200, index_name: str = "qrecc_passages"):
        self.es = Elasticsearch(
            [{"host": host, "port": port, "scheme": "http"}],
            request_timeout=60,  # Set default timeout to 60 seconds
            max_retries=3,
            retry_on_timeout=True
        )
        self.index_name = index_name
    
    def search(self, query: str, topk: int = 5) -> List[Retrieved]:
        """Search Elasticsearch and return top-k passages"""
        import time
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                # Simplified query without fuzziness for faster search
                response = self.es.search(
                    index=self.index_name,
                    body={
                        "query": {
                            "match": {
                                "contents": query
                            }
                        },
                        "size": topk,
                        "_source": ["contents", "title"],  # Only fetch needed fields
                        "timeout": "30s"  # Server-side timeout
                    }
                )
                
                results = []
                for hit in response['hits']['hits']:
                    doc = hit['_source']
                    # Truncate text to first ㄓㄢ characters to keep context manageable
                    text = doc.get('contents', '')
                    if len(text) > 500:
                        text = text[:500] + "..."
                    results.append(Retrieved(
                        pid=hit['_id'],
                        score=float(hit['_score']),
                        text=text,
                        title=doc.get('title')
                    ))
                return results
            except Exception as e:
                retry_count += 1
                if retry_count < max_retries:
                    wait_time = 2 ** retry_count  # exponential backoff: 2, 4, 8 seconds
                    print(f"Elasticsearch search error (retry {retry_count}/{max_retries}): {e}. Waiting {wait_time}s...", file=sys.stderr)
                    time.sleep(wait_time)
                else:
                    print(f"Elasticsearch search error (final): {e}. Returning empty results.", file=sys.stderr)
                    return []

SYSTEM_SINGLE = """You are a helpful assistant that ONLY outputs valid JSON. No other text is allowed.

INPUT FORMAT:
- EVIDENCE PASSAGES (if provided): retrieved documents (format: [1] text [2] text ...)
- QUESTION: the question you need to answer

DECISION RULES:
1. NO evidence → output search action
2. Evidence insufficient → output search action  
3. Evidence sufficient → output final_answer action

OUTPUT FORMAT (choose ONE):

Search action (when you need more information):
{"action":"search","query":"specific search terms","reason":"why searching"}

Answer action (when you have enough evidence):
{"action":"final_answer","answer":"your answer","used_pids":[]}

CRITICAL:
- Output MUST be valid JSON starting with { and ending with }
- NO extra text before or after the JSON
- Use "final_answer" for action (not "answer")
- Answer directly without citing sources like "according to passage [X]" or "based on document [Y]"
- Present information naturally as if it's your own knowledge

EXAMPLES:
{"action":"search","query":"physician assistant requirements","reason":"need information"}
{"action":"final_answer","answer":"Physician assistants are licensed medical professionals who diagnose and treat patients under physician supervision.","used_pids":[]}
"""

def extract_last_question(question: str) -> str:
    """Extract the last question from conversation"""
    return question.strip()

def build_contextualized_input(conversation_history: List[str], question: str, used: List[Retrieved]) -> str:
    """Build formatted input with conversation history, evidence, and current question"""
    parts = []
    
    # Add evidence passages if exists
    if used:
        docs_text = "\n".join([f"[{i+1}] {r.text}" for i, r in enumerate(used)])
        parts.append(f"EVIDENCE PASSAGES:\n{docs_text}")
    
    # Add current question
    parts.append(f"CURRENT QUESTION:\n{question}")
    
    return "\n\n".join(parts)

def build_contextualized_question(conversation_history: List[str], question: str) -> str:
    """Return the question directly (conversation history removed)"""
    return question

def format_conversation_history(history: List[str]) -> str:
    """Format conversation history for display"""
    if not history:
        return "(no prior turns)"
    
    result = []
    for i, item in enumerate(history):
        if i % 2 == 0:
            result.append(f"Q: {item}")
        else:
            result.append(f"A: {item}")
    return "\n".join(result)

class LocalLlamaModel:
    """Local Llama model wrapper for chat completion"""
    def __init__(self, model_path: str, device: str = "cuda"):
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model with trust_remote_code for better compatibility
        # Use eager attention for PyTorch 2.0.1 (flash_attention_2 requires PyTorch >= 2.1)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
        self.model.eval()
        self.device = device
        
        # Detect model type for chat template
        model_name_lower = model_path.lower()
        if "llama-3" in model_name_lower or "llama3" in model_name_lower:
            self.model_type = "llama3"
            print(f"Detected Llama-3 model, using Llama-3 chat template")
        else:
            self.model_type = "llama2"
            print(f"Detected Llama-2 model, using Llama-2 chat template")
        
        print(f"Model loaded on {device}")
    
    def format_llama2_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format messages for Llama-2-chat template"""
        B_INST, E_INST = "[INST]", "[/INST]"
        B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
        
        if len(messages) == 0:
            return ""
        
        # First message with system
        if messages[0]["role"] == "system":
            system = messages[0]["content"]
            messages = messages[1:]
        else:
            system = ""
        
        # Build prompt
        prompt_parts = []
        for i, msg in enumerate(messages):
            if msg["role"] == "user":
                if i == 0 and system:
                    # First user message includes system
                    prompt_parts.append(f"{B_INST} {B_SYS}{system}{E_SYS}{msg['content']} {E_INST}")
                else:
                    prompt_parts.append(f"{B_INST} {msg['content']} {E_INST}")
            elif msg["role"] == "assistant":
                prompt_parts.append(f" {msg['content']} ")
        
        return "".join(prompt_parts)
    
    def format_llama3_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format messages for Llama-3-Instruct template"""
        prompt_parts = ["<|begin_of_text|>"]
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                prompt_parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>")
            elif role == "user":
                prompt_parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>")
            elif role == "assistant":
                prompt_parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>")
        
        # Add assistant header for generation
        prompt_parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        
        return "".join(prompt_parts)
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        response_format: Optional[Dict] = None
    ) -> str:
        """Generate completion from messages"""
        if self.model_type == "llama3":
            prompt = self.format_llama3_chat(messages)
        else:
            prompt = self.format_llama2_chat(messages)
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Llama tokenizer may not have pad_token, use eos_token
        if self.tokenizer.pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        else:
            pad_token_id = self.tokenizer.pad_token_id
        
        # Set up stop tokens for Llama-3
        if self.model_type == "llama3":
            # Llama-3 special tokens
            eos_token_id = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
                self.tokenizer.convert_tokens_to_ids("<|end_of_text|>")
            ]
            # Filter out None values
            eos_token_id = [tid for tid in eos_token_id if tid is not None]
        else:
            eos_token_id = self.tokenizer.eos_token_id
        
        # Configure generation parameters based on temperature
        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "pad_token_id": pad_token_id,
            "eos_token_id": eos_token_id,
        }
        
        if temperature > 0:
            # Sampling mode
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            # Greedy decoding mode (deterministic)
            gen_kwargs["do_sample"] = False
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        
        # Decode only the new tokens
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return generated_text.strip()


def agentic_answer(
    model: LocalLlamaModel,
    retriever: ElasticsearchRetriever,
    question: str,
    conversation_history: List[str],
    max_turns: int,
    topk: int,
) -> Tuple[str, List[Retrieved], Dict[str, Any], int]:
    """Main agentic reasoning loop"""
    debug: Dict[str, Any] = {"steps": []}
    num_searches = 0
    used: List[Retrieved] = []
    
    # Build contextualized question: conversation_history + question
    contextualized_q = build_contextualized_question(conversation_history, question)

    for turn in range(1, max_turns + 1):
        # Agent always decides what to do (search or answer)
        msgs = [{"role": "system", "content": SYSTEM_SINGLE}]
        
        # Build formatted input with clear sections
        user_payload = build_contextualized_input(conversation_history, question, used)
        
        msgs.append({"role": "user", "content": user_payload})

        # Agent decides action - use lower temperature for more deterministic JSON output
        txt = model.generate(
            messages=msgs,
            temperature=0.0,  # Deterministic for decision-making
            max_tokens=150,  # Shorter for JSON decisions
        )
        
        # Try to parse JSON response
        try:
            # Try direct parse first
            act = json.loads(txt)
        except json.JSONDecodeError as json_err:
            # Try to extract and fix JSON from text
            try:
                # Step 1: Extract JSON from text (look for last { to })
                # Pattern: find the last complete JSON object in the text
                matches = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', txt, re.DOTALL))
                if matches:
                    json_text = matches[-1].group(0)  # Take the last match
                    
                    # Step 2: Remove trailing punctuation
                    json_text = re.sub(r'[\s.,:;!?]+$', '', json_text)
                    
                    # Step 3: Fix property names without quotes
                    json_text = re.sub(r'\{(\s*)(\w+):', r'{"\2":', json_text)
                    json_text = re.sub(r',(\s*)(\w+):', r',"\2":', json_text)
                    
                    act = json.loads(json_text)
                else:
                    raise ValueError("No JSON object found in output")
            except Exception as fix_err:
                # Fallback: default to search with contextualized query
                print(f"\n[WARNING] JSON parse failed at turn {turn}", file=sys.stderr)
                print(f"[WARNING] Raw model output: {repr(txt[:500])}", file=sys.stderr)
                act = {"action": "search", "query": contextualized_q, "reason": "parse_fail"}

        # FORCE SEARCH on first turn if no evidence exists yet
        if turn == 1 and not used:
            action_type = str(act.get("action") or "").lower()
            if action_type != "search":
                # Override model's decision - must search first
                query = act.get("query") if action_type == "search" else contextualized_q
                act = {"action": "search", "query": query, "reason": "first_turn_required"}

        debug["steps"].append({"type": "agent_decision", "turn": turn, "data": act})

        action = str(act.get("action") or "").lower()
        # Handle variations: "answer", "final_answer", "final answer"
        if action in ["final_answer", "answer", "final answer"]:
            pids = act.get("used_pids") or []
            # Handle case where pids might be a dict or other non-list type
            if isinstance(pids, dict):
                pids = list(pids.keys()) if pids else []
            elif not isinstance(pids, list):
                pids = []
            
            # Filter out non-string pids (e.g., if any element is a dict)
            pids = [str(pid) if not isinstance(pid, str) else pid for pid in pids]
            
            if pids and used:
                try:
                    pidset = set(pids)
                    filtered = [r for r in used if r.pid in pidset]
                    if filtered:
                        used = filtered
                except (TypeError, ValueError):
                    # If set creation fails, just keep all used docs
                    pass
            final = act.get("answer") or "Answer not provided."
            debug["steps"].append({"type": "final_answer", "turn": turn, "data": final})
            return final, used, debug, num_searches

        elif action == "search":
            sq = (act.get("query") or contextualized_q).strip()
            hits = retriever.search(sq, topk=topk)
            num_searches += 1
            used = hits[:topk]
            debug["steps"].append({
                "type": "retrieval",
                "turn": turn,
                "data": {"search_query": sq, "topk": topk, "added": [h.pid for h in used]}
            })
            if num_searches >= max_turns:
                break
            continue

        else:
            # Unknown action -> fallback search
            hits = retriever.search(contextualized_q, topk=topk)
            num_searches += 1
            used = hits[:topk]
            debug["steps"].append({
                "type": "retrieval_fallback",
                "turn": turn,
                "data": {"search_query": contextualized_q, "topk": topk, "added": [h.pid for h in used]}
            })
            if num_searches >= max_turns:
                break

    # Force final answer if max turns reached
    final_force_system = (
        "You must now provide the best possible final answer to the CURRENT QUESTION.\n"
        "- If EVIDENCE PASSAGES are provided, ground your answer on them.\n"
        "- If no evidence is provided, answer from your own knowledge.\n"
        "- DO NOT write 'Insufficient evidence', 'I cannot answer', or similar.\n"
        "- DO NOT cite sources like 'according to passage [X]' or 'based on document [Y]'.\n"
        "- Answer directly and naturally as if the information is your own knowledge."
    )
    
    # Build formatted input
    force_user_payload = build_contextualized_input(conversation_history, question, used)
    
    force_msgs = [
        {"role": "system", "content": final_force_system},
        {"role": "user", "content": force_user_payload}
    ]
    
    final = model.generate(
        messages=force_msgs,
        temperature=TEMPERATURE,
        max_tokens=256,  # Increased from 100 to 256 for longer outputs
    )
    
    debug["steps"].append({"type": "final_answer_forced", "data": final})
    return final, used, debug, num_searches

def main():
    parser = argparse.ArgumentParser(description="Agentic RAG for QReCC dataset with local Llama model")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to local Llama model (e.g., /path/to/Llama-2-7b-chat-hf)")
    parser.add_argument("--qrecc-path", type=str, required=True,
                        help="Path to QReCC JSON file")
    parser.add_argument("--es-host", type=str, default="localhost",
                        help="Elasticsearch host")
    parser.add_argument("--es-port", type=int, default=9200,
                        help="Elasticsearch port")
    parser.add_argument("--es-index", type=str, default="qrecc_passages",
                        help="Elasticsearch index name")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSONL file")
    parser.add_argument("--max-turns", type=int, default=5,
                        help="Maximum reasoning turns (default: 5)")
    parser.add_argument("--topk", type=int, default=5,
                        help="Top-k passages to retrieve (default: 5)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to process (for testing)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run model on (cuda or cpu)")
    args = parser.parse_args()

    set_seed(SEED)

    # Initialize local Llama model
    print(f"Initializing local model from {args.model_path}")
    model = LocalLlamaModel(model_path=args.model_path, device=args.device)

    # Initialize Elasticsearch retriever
    retriever = ElasticsearchRetriever(
        host=args.es_host,
        port=args.es_port,
        index_name=args.es_index
    )

    # Load QReCC dataset
    print(f"Loading QReCC dataset from {args.qrecc_path}")
    items = load_qrecc(args.qrecc_path)
    
    if args.max_samples:
        items = items[:args.max_samples]
        print(f"Limited to {args.max_samples} samples")
    
    print(f"Processing {len(items)} QReCC questions")

    # Process queries
    out_f = open(args.output, "wb")
    for item in tqdm(items, desc="Agentic RAG (QReCC)"):
        qid = item["id"]
        question = item["question"]
        answer_ref = item["answer"]
        conversation_history = item["conversation_history"]

        # Retry logic: try up to 3 times if agentic_answer fails
        max_retries = 3
        for attempt in range(max_retries):
            try:
                final, used, debug, num_searches = agentic_answer(
                    model=model,
                    retriever=retriever,
                    question=question,
                    conversation_history=conversation_history,
                    max_turns=args.max_turns,
                    topk=args.topk,
                )
                break  # Success, exit retry loop
            except Exception as e:
                print(f"[ERROR] Sample {qid} attempt {attempt+1}/{max_retries} failed: {str(e)}", file=sys.stderr)
                if attempt == max_retries - 1:
                    # All retries failed, use fallback
                    print(f"[ERROR] Sample {qid} failed after {max_retries} attempts. Using fallback.", file=sys.stderr)
                    final = "Failed to generate answer after retries."
                    used = []
                    debug = {"steps": [], "error": str(e)}
                    num_searches = 0
                else:
                    # Wait a bit before retrying
                    import time
                    time.sleep(1)
                    continue

        rec = {
            "id": qid,
            "question": question,  # This is now the rewrite
            "original_question": item.get("original_question", question),
            "ground_truth": answer_ref,
            "conversation_history": conversation_history,
            "Final Answer": final,
            "num_searches": num_searches,
            "sources": [{"pid": r.pid, "score": r.score, "title": r.title} for r in used],
        }
        out_f.write(orjson.dumps(rec))
        out_f.write(b"\n")
    
    out_f.close()
    print(f"Saved -> {args.output}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
CyberLLM — Interactive Chat Interface

Chat with your fine-tuned CyberLLM model locally.
Runs on Apple M4 MPS — no cloud needed.

Usage:
    # Chat with SFT model
    python training/chat.py

    # Chat with specific model
    python training/chat.py --model checkpoints/350m_sft_best.pt

    # Adjust generation
    python training/chat.py --temperature 0.7 --max-tokens 500

    # Single question
    python training/chat.py --question "What is SQL injection?"

    # Re-run the full sequence each step instead of using the KV cache (slow)
    python training/chat.py --no-cache
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.layers import KVCache
from model.transformer import CyberLLM


# The exact system prompt in every example of the SFT data (cybersec_sft_v3.jsonl).
# The models never saw any other system prompt, so inference uses this one.
SFT_SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant. You provide accurate, "
    "actionable security guidance focused on defensive security."
)
# The longer prompt chat.py used before; kept for comparisons (--legacy-prompt).
LEGACY_SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance focused on "
    "defensive security. You do not provide working exploit code or offensive tools."
)
SYSTEM_PROMPT = SFT_SYSTEM_PROMPT

# Repetition penalty, applied only to tokens of the answer being generated.
# 1.1 gave the fewest runaway loops in the 22-question comparison; 1.3 broke
# numbered lists.
DEFAULT_REP_PENALTY = 1.1


# Token IDs that (almost) never occur in the pretraining shards. Their tied
# embeddings are barely trained and produce junk pieces ("gether", "foc"), so
# they are blocked at sampling time. Generate the file with
# scripts/count_token_ids.py; without it nothing is blocked. Set
# training.chat.BANNED_IDS = [] to switch blocking off (e.g. for evaluation).
BAN_FILE = PROJECT_ROOT / "tokenizer" / "unseen_token_ids.json"


def load_banned_ids(path=BAN_FILE, tokenizer_path=PROJECT_ROOT / "tokenizer" / "cybersec_tokenizer.model") -> list:
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    tok = Path(tokenizer_path)
    if tok.exists() and data.get("tokenizer_sha256") not in (None, hashlib.sha256(tok.read_bytes()).hexdigest()):
        print(f"  ⚠ {path.name} was made for a different tokeniser; not blocking any IDs")
        return []
    return list(data.get("banned_ids", []))


BANNED_IDS = load_banned_ids()


def setup_tokenizer(tokenizer_path: str):
    """Load tokenizer with special token mappings."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    vocab_size = sp.get_piece_size()

    token_map = {
        "<|system|>": vocab_size - 10,
        "<|user|>": vocab_size - 9,
        "<|assistant|>": vocab_size - 8,
        "<|end|>": vocab_size - 7,
    }

    # Check if tokens exist in vocab
    for token in token_map:
        tid = sp.piece_to_id(token)
        if tid != sp.unk_id():
            token_map[token] = tid

    return sp, token_map


def build_prompt(sp, token_map: dict, user_message: str, history: list = None) -> list:
    """Build token sequence for generation."""
    tokens = []

    # System prompt
    tokens.append(token_map["<|system|>"])
    tokens.extend(sp.encode(SYSTEM_PROMPT))
    tokens.append(token_map["<|end|>"])

    # Conversation history
    if history:
        for role, message in history:
            if role == "user":
                tokens.append(token_map["<|user|>"])
                tokens.extend(sp.encode(message))
                tokens.append(token_map["<|end|>"])
            elif role == "assistant":
                tokens.append(token_map["<|assistant|>"])
                tokens.extend(sp.encode(message))
                tokens.append(token_map["<|end|>"])

    # Current user message
    tokens.append(token_map["<|user|>"])
    tokens.extend(sp.encode(user_message))
    tokens.append(token_map["<|end|>"])

    # Start of assistant response
    tokens.append(token_map["<|assistant|>"])

    return tokens


def _sample_next(
    next_logits: torch.Tensor,
    recent: list,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    banned_t,
) -> int:
    """Pick the next token: block IDs, repetition penalty, temperature, top-k, top-p.

    recent holds the token IDs the repetition penalty applies to.
    """
    next_logits = next_logits.float().clone()
    if banned_t is not None:
        next_logits[banned_t] = float('-inf')

    # Repetition penalty — penalise recently generated tokens
    if repetition_penalty != 1.0:
        for tid in set(recent):
            if next_logits[tid] > 0:
                next_logits[tid] /= repetition_penalty
            else:
                next_logits[tid] *= repetition_penalty

    # Temperature scaling
    if temperature > 0:
        next_logits /= temperature

    # Top-k filtering
    if top_k > 0:
        topk_vals, topk_idx = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
        mask = torch.full_like(next_logits, float('-inf'))
        mask.scatter_(0, topk_idx, topk_vals)
        next_logits = mask

    # Top-p (nucleus) filtering
    probs = torch.softmax(next_logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=0)
    cutoff = (cumsum - sorted_probs) >= top_p
    sorted_probs[cutoff] = 0
    sorted_probs /= sorted_probs.sum()

    # Sample
    if temperature > 0:
        return sorted_idx[torch.multinomial(sorted_probs, 1)].item()
    return sorted_idx[0].item()


def generate_response(
    model: CyberLLM,
    sp,
    token_map: dict,
    user_message: str,
    history: list = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = DEFAULT_REP_PENALTY,
    device: str = "cpu",
    banned_ids: list = None,
    use_cache: bool = True,
    penalise_prompt: bool = False,
) -> str:
    """Generate a response using a custom sampling loop.

    This replaces model.generate() with a working top-k + top-p + repetition
    penalty sampler that produces coherent output.

    With use_cache (the default) the prompt is processed once and each step
    feeds only the newest token through the model's KV cache, the same way
    space/app.py does. use_cache=False re-runs the whole sequence every step,
    which is much slower but kept for comparisons.

    The repetition penalty covers the last 50 tokens of the answer only. With
    penalise_prompt=True it covers the last 50 tokens of prompt + answer, as
    before (so early in an answer, words from the question were penalised).
    """
    tokens = build_prompt(sp, token_map, user_message, history)

    # Keep prompt + answer inside the context window. The KV cache can't slide,
    # so drop the oldest prompt tokens up front instead.
    max_ctx = model.config.max_position_embeddings
    max_new_tokens = max(1, min(max_new_tokens, max_ctx - 1))
    tokens = tokens[-(max_ctx - max_new_tokens):]
    generated = list(tokens)
    prompt_len = len(tokens)

    def recent():
        return generated[-50:] if penalise_prompt else generated[prompt_len:][-50:]

    end_id = token_map["<|end|>"]
    eos_id = sp.eos_id()
    special_ids = set(token_map.values())
    banned = BANNED_IDS if banned_ids is None else banned_ids
    banned_t = torch.tensor(banned, dtype=torch.long, device=device) if banned else None
    sample = dict(temperature=temperature, top_k=top_k, top_p=top_p,
                  repetition_penalty=repetition_penalty, banned_t=banned_t)

    with torch.inference_mode():
        if use_cache:
            dtype = next(model.parameters()).dtype
            caches = [
                KVCache(1, len(tokens) + max_new_tokens, model.config.num_kv_heads,
                        model.config.head_dim, torch.device(device), dtype)
                for _ in range(model.config.num_layers)
            ]
            # Prefill: run the whole prompt once to fill the cache.
            logits, _ = model(torch.tensor([tokens], dtype=torch.long, device=device),
                              kv_caches=caches)
            for _ in range(max_new_tokens):
                next_token = _sample_next(logits[0, -1], recent(), **sample)
                if next_token == end_id or next_token == eos_id:
                    break
                generated.append(next_token)
                # Decode step: only the new token goes through the model.
                logits, _ = model(torch.tensor([[next_token]], dtype=torch.long, device=device),
                                  kv_caches=caches)
        else:
            for _ in range(max_new_tokens):
                input_ids = torch.tensor([generated[-max_ctx:]], dtype=torch.long, device=device)
                logits, _ = model(input_ids)
                next_token = _sample_next(logits[0, -1], recent(), **sample)
                if next_token == end_id or next_token == eos_id:
                    break
                generated.append(next_token)

    # Keep only the new tokens (after the prompt), without special token IDs
    new_tokens = [t for t in generated[len(tokens):] if t not in special_ids]

    response = sp.decode(new_tokens)
    # Older SFT data stored newlines as (double-)escaped "\n" text; render any
    # residual escapes as real newlines so output formats correctly.
    response = response.replace("\\\\n", "\n").replace("\\n", "\n")
    return response.strip()


def interactive_chat(
    model_path: str,
    config_path: str,
    tokenizer_path: str,
    temperature: float = 0.7,
    max_tokens: int = 512,
    device: str = "auto",
    use_cache: bool = True,
    repetition_penalty: float = DEFAULT_REP_PENALTY,
):
    """Run interactive chat loop."""
    print("╔════════════════════════════════════════════════════════════╗")
    print("║        CyberLLM — Cybersecurity Chat                    ║")
    print("╚════════════════════════════════════════════════════════════╝")

    # Device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"\n  Device: {device}")

    # Load tokenizer
    sp, token_map = setup_tokenizer(tokenizer_path)
    print(f"  Tokenizer: {sp.get_piece_size():,} vocab")

    # Load model
    config = ModelConfig.from_yaml(config_path)
    model = CyberLLM(config)

    print(f"  Loading model from {model_path}...")
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"  ✅ {model.get_num_params_str()} model loaded")

    print(f"\n  Temperature: {temperature}")
    print(f"  Max tokens: {max_tokens}")
    print(f"  Repetition penalty: {repetition_penalty}")
    print(f"  KV cache: {'on' if use_cache else 'off'}")
    print(f"\n  Type your cybersecurity questions below.")
    print(f"  Commands: 'quit' to exit, 'clear' to reset history, 'temp N' to change temperature")
    print(f"{'─'*60}\n")

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break

        if user_input.lower() == "clear":
            history = []
            print("  ✅ History cleared\n")
            continue

        if user_input.lower().startswith("temp "):
            try:
                temperature = float(user_input.split()[1])
                print(f"  ✅ Temperature set to {temperature}\n")
            except (ValueError, IndexError):
                print("  Usage: temp 0.7\n")
            continue

        # Generate response
        print("\nCyberLLM: ", end="", flush=True)
        start = time.time()

        response = generate_response(
            model, sp, token_map, user_input,
            history=history,
            max_new_tokens=max_tokens,
            temperature=temperature,
            device=device,
            use_cache=use_cache,
            repetition_penalty=repetition_penalty,
        )

        elapsed = time.time() - start
        print(response)
        print(f"  [{elapsed:.1f}s]\n")

        # Add to history
        history.append(("user", user_input))
        history.append(("assistant", response))

        # Keep history manageable (last 6 turns)
        if len(history) > 12:
            history = history[-12:]


def single_query(
    model_path: str,
    config_path: str,
    tokenizer_path: str,
    question: str,
    temperature: float = 0.7,
    max_tokens: int = 512,
    device: str = "auto",
    use_cache: bool = True,
    repetition_penalty: float = DEFAULT_REP_PENALTY,
):
    """Answer a single question (non-interactive)."""
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    sp, token_map = setup_tokenizer(tokenizer_path)
    config = ModelConfig.from_yaml(config_path)
    model = CyberLLM(config)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    start = time.time()
    response = generate_response(
        model, sp, token_map, question,
        max_new_tokens=max_tokens,
        temperature=temperature,
        device=device,
        use_cache=use_cache,
        repetition_penalty=repetition_penalty,
    )
    elapsed = time.time() - start

    print(f"\nQuestion: {question}")
    print(f"\nCyberLLM: {response}")
    print(f"\n[{elapsed:.1f}s]")


def main():
    parser = argparse.ArgumentParser(description="CyberLLM Chat")
    parser.add_argument("--model", type=str, default="checkpoints/350m_sft_best.pt",
                       help="Path to model weights")
    parser.add_argument("--config", type=str, default="configs/model_350m.yaml")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/cybersec_tokenizer.model")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--question", type=str, default=None,
                       help="Single question (non-interactive mode)")
    parser.add_argument("--no-ban", action="store_true",
                       help="Don't block never-seen token IDs (tokenizer/unseen_token_ids.json)")
    parser.add_argument("--rep-penalty", type=float, default=DEFAULT_REP_PENALTY,
                       help="Repetition penalty on the answer's recent tokens (default 1.1)")
    parser.add_argument("--legacy-prompt", action="store_true",
                       help="Use the old long system prompt instead of the SFT one")
    parser.add_argument("--no-cache", action="store_true",
                       help="Re-run the whole sequence every step instead of using the KV cache (slow)")

    args = parser.parse_args()
    global BANNED_IDS, SYSTEM_PROMPT
    if args.legacy_prompt:
        SYSTEM_PROMPT = LEGACY_SYSTEM_PROMPT
    if args.no_ban:
        BANNED_IDS = []
    elif BANNED_IDS:
        print(f"  Blocking {len(BANNED_IDS):,} never-seen token IDs ({BAN_FILE.name})")

    # Check model exists
    if not Path(args.model).exists():
        # Try alternative paths
        alternatives = [
            "checkpoints/350m_sft_best.pt",
            "checkpoints/sft/best/model.pt",
            "checkpoints/sft/final/model.pt",
            "checkpoints/final_model/model.pt",
            "checkpoints/350m_pretrained.pt",
        ]
        found = False
        for alt in alternatives:
            if Path(alt).exists():
                args.model = alt
                found = True
                print(f"  Using model: {alt}")
                break
        if not found:
            print(f"  ❌ Model not found: {args.model}")
            print(f"     Available checkpoints:")
            ckpt_dir = Path("checkpoints")
            if ckpt_dir.exists():
                for f in sorted(ckpt_dir.rglob("*.pt")):
                    print(f"       {f}")
            return

    if args.question:
        single_query(
            args.model, args.config, args.tokenizer,
            args.question, args.temperature, args.max_tokens, args.device,
            use_cache=not args.no_cache, repetition_penalty=args.rep_penalty,
        )
    else:
        interactive_chat(
            args.model, args.config, args.tokenizer,
            args.temperature, args.max_tokens, args.device,
            use_cache=not args.no_cache, repetition_penalty=args.rep_penalty,
        )


if __name__ == "__main__":
    main()

"""
Chat with the SFT model from the command line.

    python -m scripts.chat
    python -m scripts.chat --checkpoint dataset/smoltalk/model_XXXX.pt --temperature 0.7

Commands inside the chat: /reset clears the conversation, /quit (or Ctrl-D) exits.
"""

import argparse
from pathlib import Path

import torch

from dataset.smoltalk import GENERATION_PROMPT, to_chat_format
from src.model import GPT2
from src.tokenizer import EOT_TOKEN_ID, MESSAGE_END
from src.tokenizer import enc as tokenizer

from .utils import get_device

MESSAGE_END_ID = tokenizer.encode_single_token(MESSAGE_END)
STOP_IDS = {MESSAGE_END_ID, EOT_TOKEN_ID}


def latest_checkpoint(directory: Path) -> Path:
    ckpts = sorted(directory.glob("model_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no model_*.pt checkpoints in {directory}")
    return ckpts[-1]


@torch.no_grad()
def stream_reply(model: GPT2, prompt_ids: list[int], device: str, max_new_tokens: int, temperature: float, top_k: int):
    """Sample the assistant reply one token at a time, yielding each token id until a stop token."""
    context_length = model.config.context_length
    x = torch.tensor(prompt_ids, dtype=torch.long, device=device).view(1, -1)
    for _ in range(max_new_tokens):
        x_cond = x[:, -context_length:]  # keep only what fits in the context window
        logits, _ = model(x_cond)
        logits = logits[:, -1, :]
        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            probs, topk_idxs = torch.topk(probs, top_k)
            next_id = torch.gather(topk_idxs, -1, torch.multinomial(probs, 1))
        tok = int(next_id.item())
        if tok in STOP_IDS:
            return
        yield tok
        x = torch.cat([x, next_id], dim=-1)


def main():
    parser = argparse.ArgumentParser(description="chat with the SFT model")
    parser.add_argument("--checkpoint", type=Path, default=None, help="defaults to the latest model_*.pt in dataset/smoltalk")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 for greedy decoding")
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    ckpt = args.checkpoint or latest_checkpoint(Path("dataset/smoltalk"))
    device = get_device()
    model = GPT2.from_pretrained(ckpt).to(device)
    model.eval()
    print(f"loaded {ckpt}")
    print("type /reset to clear the conversation, /quit to exit\n")

    history = ""  # conversation so far, in chat format
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            history = ""
            print("(conversation cleared)\n")
            continue

        history += to_chat_format(role="user", content=user)
        prompt_ids = tokenizer.encode(history + GENERATION_PROMPT, allowed_special="all")

        print("bot> ", end="", flush=True)
        reply_ids: list[int] = []
        printed = ""
        try:
            for tok in stream_reply(model, prompt_ids, device, args.max_new_tokens, args.temperature, args.top_k):
                reply_ids.append(tok)
                # decode the whole reply each time so multi-token characters print correctly
                text = tokenizer.decode(reply_ids)
                print(text[len(printed):], end="", flush=True)
                printed = text
        except KeyboardInterrupt:
            pass  # Ctrl-C stops the current reply but keeps the chat going
        print("\n")

        history += to_chat_format(role="assistant", content=printed)


if __name__ == "__main__":
    main()

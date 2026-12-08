import argparse
from pathlib import Path

import torch

from dataset.smoltalk import GENERATION_PROMPT, to_chat_format
from src.model import GPT2
from src.tokenizer import enc as tokenizer

from .utils import get_device


@torch.no_grad()
def generate(model: GPT2, msg: str, max_length: int, device: str, top_k: int = 50):
    toks = tokenizer.encode(msg, allowed_special="all")
    x = torch.tensor(toks, dtype=torch.long, device=device).view(1, -1) # (B, S)
    for _ in range(max_length):
        logits, _ = model.forward(x) # (B, S, vocab_size)
        logits = logits[:, -1, :] # (B, vocab_size) only look at the next token logits
        probs = torch.softmax(logits, dim=-1)
        probs, topk_idxs = torch.topk(probs, top_k) # get top k probs and renormalize
        idx = torch.multinomial(probs, 1)
        toks = torch.gather(topk_idxs, dim=-1, index=idx) # (B, 1)
        # concat
        x = torch.concat([x, toks], dim=-1)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="generate a reply to a single prompt")
    parser.add_argument("--checkpoint", type=Path, default=Path("dataset/smoltalk") / "model_2026-12-08_05-21-28_06443.pt")
    parser.add_argument("--prompt", default="What is the capital of France?", help="user message to send the model")
    parser.add_argument("--max-length", type=int, default=100, help="number of tokens to generate")
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    device = get_device()
    model = GPT2.from_pretrained(args.checkpoint).to(device)
    model.eval()

    msg = [{"role": "user", "content": args.prompt}]
    msg = "".join([to_chat_format(role=m["role"], content=m["content"]) for m in msg] + [GENERATION_PROMPT])
    resp = generate(model, msg=msg, max_length=args.max_length, device=device, top_k=args.top_k)
    print(tokenizer.decode(resp.view(-1).tolist()))

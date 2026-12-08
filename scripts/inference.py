import tiktoken
import torch

from src.model import GPT2
from src.tokenizer import enc as tokenizer
from dataset.smoltalk import to_chat_format, GENERATION_PROMPT
from pathlib import Path
from .utils import get_device

device = get_device()
model = GPT2.from_pretrained(Path('dataset/smoltalk') / 'model_2026-12-08_05-21-28_06443.pt').to(device)
model.eval()

@torch.no_grad()
def generate(msg: str, max_length: int):
    toks = tokenizer.encode(msg, allowed_special="all")
    x = torch.tensor(toks, dtype=torch.long, device=device).view(1, -1) # (B, S)
    for _ in range(max_length):
        logits, _ = model.forward(x) # (B, S, vocab_size)
        logits = logits[:, -1, :] # (B, vocab_size) only look at the next token logits
        probs = torch.softmax(logits, dim=-1)
        probs, topk_idxs = torch.topk(probs, 50) # get top 50 probs and renormalize 
        idx = torch.multinomial(probs, 1)
        toks = torch.gather(topk_idxs, dim=-1, index=idx) # (B, 1)
        # concat
        x = torch.concat([x, toks], dim=-1)
    return x


msg = [{"role": "user", "content": "What is the capital of France?"}]

msg = "".join([to_chat_format(role=m["role"], content=m["content"]) for m in msg] + [GENERATION_PROMPT])
resp = generate(msg=msg, max_length=100)
print(tokenizer.decode(resp.view(-1).tolist()))






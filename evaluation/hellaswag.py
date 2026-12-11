import argparse
from pathlib import Path

import datasets
import torch
from dotenv import load_dotenv
from tiktoken import get_encoding
from torch.nn import functional as F
from tqdm import tqdm

from src.model import GPT2

load_dotenv()
tokenizer = get_encoding("gpt2")
def create_model_input(ctx: str, endings: list[str]) -> tuple[torch.Tensor,torch.Tensor]:
    # tokenize context 
    ctx_toks = tokenizer.encode(ctx)
    ctx_len = len(ctx_toks)
    ending_tks = [ctx_toks + tokenizer.encode(" " + option) for option in endings]
    max_length = max(len(tks) for tks in ending_tks)
    ret_tks = torch.zeros((4,max_length), dtype=torch.long)
    mask = torch.zeros((4,max_length), dtype=torch.long)
    for i, tks in enumerate(ending_tks):
        ret_tks[i, :len(tks)] = torch.tensor(tks)
        mask[i, ctx_len:len(tks)] = 1

    return (ret_tks, mask)

# evaluate on a pretrained LLM
def evaluate_hellaswag(checkpoint: Path, split: str = "validation", limit: int | None = None):
    # setup model
    model = GPT2.from_pretrained(checkpoint)

    # take the rows and load them
    ds = datasets.load_dataset("Rowan/hellaswag", split=split, streaming=True)
    assert ds.info.splits is not None
    split_meta = ds.info.splits.get(split)
    assert split_meta is not None
    num_examples = split_meta.num_examples
    if limit is not None:
        ds = ds.take(limit)
        num_examples = min(num_examples, limit)
    num_correct = 0
    total = 0
    num_acc = 0.0
    with torch.no_grad(), tqdm(total=num_examples, unit="example") as pb:
        for row in ds:
            ctx = row["ctx"]
            options = row["endings"]
            label = int(row["label"])

            tokens, mask = create_model_input(ctx, options)
            # get the loss of each input
            logits, _ = model(tokens)
            if isinstance(logits, torch.Tensor):
                # get targets from tokens
                targets = tokens[...,1:].clone()
                logits = logits[...,:-1, :]
                mask = mask[..., 1:]
                targets[mask == 0] = -100 
                targets = targets.reshape(-1) # (4 * seq)
                logits = logits.reshape(-1, logits.size(-1)) # (4 * seq, vocab)
                loss = F.cross_entropy(logits, target=targets, ignore_index=-100, reduction="none") # (4 * seq)
                loss = loss.view(4, -1) # (4, seq)

                sum_loss = loss.sum(dim=-1)
                avg_loss = sum_loss / mask.sum(-1) # average by the number of non_zero loss
                most_likely_option = torch.argmin(avg_loss)
                if label == most_likely_option:
                    num_correct += 1
                total += 1
                pb.update()
    num_acc = num_correct / total
    print(num_acc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="evaluate a checkpoint on HellaSwag")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("dataset/fineweb_edu") / "model_2026-11-30_23-01-48_19072.pt",
        help="model .pt checkpoint to evaluate",
    )
    # the test split has no labels, so only train and validation can be scored
    parser.add_argument("--split", choices=["validation", "train"], default="validation")
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N examples")
    args = parser.parse_args()
    evaluate_hellaswag(args.checkpoint, split=args.split, limit=args.limit)
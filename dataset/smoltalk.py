import argparse
import random
from pathlib import Path

import dotenv
import numpy as np
from datasets import Dataset, load_dataset
from tqdm import tqdm

from src.tokenizer import (
    ASSISTANT_ROLE,
    EOT_TOKEN,
    MESSAGE_END,
    MESSAGE_START,
)
from src.tokenizer import enc as tokenizer

dotenv.load_dotenv()

CHAT_TEMPLATE = MESSAGE_START + "{role}\n{content}" + MESSAGE_END + "\n"
GENERATION_PROMPT = MESSAGE_START + "assistant\n"
# our split name -> HuggingFace split name
HF_SPLITS = {"train": "train", "val": "test"}

def create_mask(i: int, length: int, mask_idx: set[int]):
    """
    mask[t] = 1 means the loss covers predicting token t + 1 from position t (aligned with the inputs, not the targets).
    mask_idx holds the non-assistant messages: only their last token is 1, so the model learns to start the next
    message. Assistant messages are 1 up to their last token, so the reply through <|im_end|> is trained.
    """
    if length == 1:  # EOT
        return [0]
    if i in mask_idx:
        return [0] * (length - 1) + [1]
    return [1] * (length - 1) + [0]

def to_chat_format(role: str, content: str, with_generation: bool = False):
    prompt = CHAT_TEMPLATE.format(role=role, content=content)
    if with_generation:
        prompt += GENERATION_PROMPT
    return prompt



def main(split: str, output_dir: Path, seed: int,  shuffle: bool = False):
    random.seed(seed)
    output_path = output_dir / f"{split}.bin"
    mask_path = output_dir / f"mask_{split}.bin"
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=HF_SPLITS[split])

    # load dataset and convert to chat prompts
    prompts: list[str] = []
    mask_idx: set = set()
    assert isinstance(ds, Dataset)
    for row in tqdm(ds, desc=f"formatting {split}"):
        assert isinstance(row, dict)
        msg = row["messages"]
        assert len(msg) > 0
        for m in msg:
            role = m["role"]
            prompts += [to_chat_format(role=m["role"], content=m["content"])]
            i = len(prompts) - 1
            if role != ASSISTANT_ROLE:
                mask_idx.add(i) # add idx to prompt  
        prompts.append(EOT_TOKEN)
    # convert to tokens and store in parallel array
    documents = tokenizer.encode_batch(prompts, allowed_special="all")

    # concatenate with eot delimiter
    tokens = []
    mask = [] # [1, 1, .., 0] for Assistant and [0,0, ..., 1] for User and [0] for EOT
    document_order = [i for i in range(len(documents))]
    if shuffle:
        random.shuffle(document_order)

    for document_idx in tqdm(document_order, desc="concatenating"):
        tokens += documents[document_idx]
        mask_length = len(documents[document_idx])
        # create mask sequence
        mask += create_mask(document_idx, mask_length, mask_idx=mask_idx)

    assert len(mask) == len(tokens) # postcond: mask sequence length match tokens 
    # export to bin
    mask = np.array(mask)
    tokens = np.array(tokens)
    assert (tokens < 2**16).all(), "token ids don't fit in uint16"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokens.astype(np.uint16).tofile(output_path)
    mask.astype(np.uint16).tofile(mask_path)
    print(f"{len(tokens):,} TOKENS WRITTEN TO {output_path}")
    print(f"MASK WRITTEN TO {mask_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(HF_SPLITS), default="train")
    parser.add_argument("--shuffle", action="store_true", help="shuffles the documents in random order")
    parser.add_argument("--seed", default=168, help="the seed used to shuffle the documents")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("dataset/smoltalk"),
        help="directory to write <split>.bin into",
    )
    args = parser.parse_args()
    main(args.split, args.output_dir, args.seed, args.shuffle)

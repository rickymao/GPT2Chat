import argparse
from pathlib import Path

import dotenv
import numpy as np
from datasets import Dataset, load_dataset
from tqdm import tqdm

from src.tokenizer import EOT_TOKEN, MESSAGE_END, MESSAGE_START
from src.tokenizer import enc as tokenizer

dotenv.load_dotenv()

CHAT_TEMPLATE = MESSAGE_START + "{role}\n{content}" + MESSAGE_END + "\n"
GENERATION_PROMPT = MESSAGE_START + "assistant\n"


def to_chat_format(role: str, content: str, with_generation: bool = False):
    prompt = CHAT_TEMPLATE.format(role=role, content=content)
    if with_generation:
        prompt += GENERATION_PROMPT
    return prompt


# our split name -> HuggingFace split name
HF_SPLITS = {"train": "train", "val": "test"}


def main(split: str, output_dir: Path):
    output_path = output_dir / f"{split}.bin"
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=HF_SPLITS[split])

    # load dataset and convert to chat prompts
    prompts: list[str] = []
    assert isinstance(ds, Dataset)
    for row in tqdm(ds, desc=f"formatting {split}"):
        assert isinstance(row, dict)
        msg = row["messages"]
        assert len(msg) > 0
        for m in msg:
            prompts += [to_chat_format(role=m["role"], content=m["content"])]
        prompts.append(EOT_TOKEN)
    # convert to tokens
    documents = tokenizer.encode_batch(prompts, allowed_special="all")

    # concatenate with eot delimiter
    tokens = []
    for d in tqdm(documents, desc="concatenating"):
        tokens += d
    # export to bin
    tokens = np.array(tokens)
    assert (tokens < 2**16).all(), "token ids don't fit in uint16"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokens.astype(np.uint16).tofile(output_path)
    print(f"{len(tokens):,} TOKENS WRITTEN TO {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(HF_SPLITS), default="train")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("dataset/smoltalk"),
        help="directory to write <split>.bin into",
    )
    args = parser.parse_args()
    main(args.split, args.output_dir)

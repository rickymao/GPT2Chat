import argparse
from pathlib import Path

import dotenv
import numpy as np
from datasets import Dataset, load_dataset

from src.tokenizer import EOT_TOKEN_ID, MESSAGE_END, MESSAGE_START
from src.tokenizer import enc as tokenizer

dotenv.load_dotenv()

CHAT_TEMPLATE = MESSAGE_START + "{role}\n{content}" + MESSAGE_END + "\n"


def to_chat_format(role: str, content: str):
    return CHAT_TEMPLATE.format(role=role, content=content)


def main(output_path: Path):
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")

    # load dataset and convert to chat prompts
    prompts: list[str] = []
    assert isinstance(ds, Dataset)
    for row in ds:
        assert isinstance(row, dict)
        msg = row["messages"]
        assert len(msg) > 0
        prompts += [to_chat_format(role=m["role"], content=m["content"]) for m in msg]

    # convert to tokens
    documents = tokenizer.encode_batch(prompts, allowed_special="all")

    # concatenate with eot delimiter
    tokens = []
    for d in documents:
        tokens += d
        tokens += [EOT_TOKEN_ID]

    # export to bin
    tokens = np.array(tokens)
    assert (tokens < 2**16).all(), "token ids don't fit in uint16"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokens.astype(np.uint16).tofile(output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("dataset/smoltalk/smoltalk_train.bin"),
        help="where to write the tokenized .bin file",
    )
    args = parser.parse_args()
    main(args.output_path)

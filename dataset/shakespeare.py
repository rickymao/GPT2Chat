from pathlib import Path

import numpy as np
from tiktoken import get_encoding
import dotenv
dotenv.load_dotenv()

DATA_PATH = Path("dataset/raw_data") / "shakespeare.txt"
tokenizer = get_encoding("gpt2")
shakespeare_path = Path("dataset/shakespeare")
shakespeare_path.mkdir(exist_ok=True)

toks = []
total = 0
with open(DATA_PATH) as f:
    for line in f:
        toks += tokenizer.encode(line)
    toks = np.array(toks, dtype=np.uint16)
    total += len(toks)
    toks.tofile(shakespeare_path / "train.bin")

print(f"{total} TOKENS LOADED AT {shakespeare_path / "train.bin"}")



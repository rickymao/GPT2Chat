"""
In this file, you generate the model outputs for the evaluation and save it to be used.
Generate the outputs on a Modal GPU (checkpoint path is relative to the gpt2chat-train volume):

    python -m evaluation.alpaca_evals.generate_alpaca_eval --limit 5
    python -m evaluation.alpaca_evals.generate_alpaca_eval --checkpoint smoltalk/model_2026-12-08_05-21-28_03222.pt
"""

import argparse
import json
from pathlib import Path

import modal

from scripts.modal_chat import DEFAULT_CHECKPOINT, image, volume, volume_path

app = modal.App("gpt2chat_alpaca_eval")
GENERATOR = "gpt2-sft"


@app.function(gpu="A10G", image=image, volumes={volume_path: volume}, timeout=60 * 60 * 2)
def generate_alpaca_eval_outputs(
    checkpoint: str = DEFAULT_CHECKPOINT,
    context_length: int = 1024,
    top_k: int = 50,
    limit: int | None = None,
) -> list[dict]:
    """Load the model once, then loop through the AlpacaEval set and generate a reply for each instruction."""
    # imported here so they resolve inside the container, where the project is on PYTHONPATH
    import datasets
    from tqdm import tqdm

    from dataset.smoltalk import to_chat_format
    from scripts.inference import generate
    from src.model import GPT2
    from src.tokenizer import EOT_TOKEN, EOT_TOKEN_ID, MESSAGE_END
    from src.tokenizer import enc as tokenizer

    device = "cuda"
    model = GPT2.from_pretrained(Path(volume_path / checkpoint)).to(device)
    model.eval()
    print(f"loaded {checkpoint}")

    # the hub repo ships a loading script, which datasets>=4 no longer runs, so load its JSON file directly
    ds = datasets.load_dataset(
        "json",
        data_files="hf://datasets/tatsu-lab/alpaca_eval/alpaca_eval.json",
        split="train",
    )
    if limit is not None:
        ds = ds.select(range(min(limit, ds.num_rows)))
    print(f"generating outputs for {ds.num_rows} examples")

    stop_ids = {tokenizer.encode_single_token(MESSAGE_END), EOT_TOKEN_ID}
    outputs = []
    for example in tqdm(ds, desc="alpaca_eval"):
        assert isinstance(example, dict)
        instruction = example["instruction"]
        # put the instruction in the chat template, ending with the assistant header to prompt a reply
        chat = to_chat_format(role="user", content=instruction, with_generation=True)
        prompt_len = len(tokenizer.encode(chat, allowed_special="all"))
        max_length = context_length - prompt_len
        assert max_length > 0 # ensure that the example is not too long for the context
        out = generate(
            model,
            msg=chat,
            max_length=max_length,
            device=device,
            temperature=0.0,
            top_k=top_k,
            context_length=context_length,
            stop_ids=stop_ids,
        )
        text = tokenizer.decode(out[..., prompt_len:].view(-1).tolist())
        output = text.replace(MESSAGE_END, "").replace(EOT_TOKEN, "")
        # keep only the reply: drop the prompt and the stop token
        outputs.append({
            "instruction": instruction,
            "output": output,
            "generator": GENERATOR,
        })
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="generate model outputs for AlpacaEval on Modal")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="model .pt checkpoint, relative to the gpt2chat-train volume root",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=1024,
        help="tokens the model sees; prompt + reply is capped at this length",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None, help="only generate for the first N examples")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/outputs/alpaca_eval_outputs.json"),
        help="where to write the outputs JSON for alpaca_eval",
    )
    args = parser.parse_args()

    # enable_output streams Modal's logs; app.run() starts the app for this one call
    with modal.enable_output(), app.run():
        outputs = generate_alpaca_eval_outputs.remote(
            checkpoint=args.checkpoint,
            context_length=args.context_length,
            top_k=args.top_k,
            limit=args.limit,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(json.dumps(outputs, indent=2))
    print(f"wrote {len(outputs)} outputs to {args.output}")

"""
Generate AlpacaEval outputs from a Hugging Face baseline model and save them next to this file:

    python -m evaluation.alpaca_evals.generate_baseline
    python -m evaluation.alpaca_evals.generate_baseline --limit 5
    python -m evaluation.alpaca_evals.generate_baseline --model-id HuggingFaceTB/SmolLM2-360M-Instruct
"""

import argparse
import json
from pathlib import Path

import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


def main(
    out_path: Path,
    model_id: str = MODEL_ID,
    context_length: int = 1024,
    limit: int | None = None,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    model_name = model_id.split("/")[-1]

    ds = load_dataset(
        "json",
        data_files="hf://datasets/tatsu-lab/alpaca_eval/alpaca_eval.json",
        split="train",
    )
    if limit is not None:
        ds = ds.select(range(min(limit, ds.num_rows)))

    outputs = []
    for example in tqdm.tqdm(ds, desc="generating"):
        assert isinstance(example, dict)
        instruction = example["instruction"]
        messages = [{"role": "user", "content": instruction}]

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        length = inputs["input_ids"].shape[-1]
        max_new_tokens = context_length - length
        assert max_new_tokens > 0
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)  # type: ignore
        # skip_special_tokens drops the eos token from the reply
        text = tokenizer.decode(output[0][length:], skip_special_tokens=True)

        outputs.append({
            "instruction": instruction,
            "output": text,
            "generator": model_name,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(outputs, indent=2))
    print(f"wrote {len(outputs)} outputs to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="generate AlpacaEval outputs from a Hugging Face baseline model")
    parser.add_argument("--model-id", default=MODEL_ID, help="Hugging Face model id to generate with")
    parser.add_argument(
        "--context-length",
        type=int,
        default=1024,
        help="tokens the model sees; prompt + reply is capped at this length",
    )
    parser.add_argument("--limit", type=int, default=None, help="only generate for the first N examples")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="where to write the outputs JSON (default: baseline_<model name>.json next to this file)",
    )
    args = parser.parse_args()

    out_path = args.output or Path(__file__).parent / f"baseline_{args.model_id.split('/')[-1]}.json"
    main(out_path, model_id=args.model_id, context_length=args.context_length, limit=args.limit)

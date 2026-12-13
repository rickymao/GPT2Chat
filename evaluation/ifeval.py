"""
IFEval: generate a reply for each prompt on a Modal A10G, then score the replies locally.

    python -m evaluation.ifeval
    python -m evaluation.ifeval --checkpoint smoltalk/model_2026-12-08_05-21-28_03222.pt --limit 10
"""

import argparse
from pathlib import Path

import modal
from instruction_following_eval import evaluate_instruction_following, get_examples

from scripts.modal_chat import DEFAULT_CHECKPOINT, image, volume, volume_path

app = modal.App("gpt2chat_ifeval")


@app.function(gpu="A10G", image=image, volumes={volume_path: volume}, timeout=60 * 60 * 2)
def generate_responses(
    prompts: list[str],
    checkpoint: str = DEFAULT_CHECKPOINT,
    context_length: int = 1024,
    top_k: int = 50,
) -> list[str]:
    """Load the model once, then generate a reply for each prompt."""
    # imported here so they resolve inside the container, where the project is on PYTHONPATH
    from tqdm import tqdm

    from dataset.smoltalk import to_chat_format
    from scripts.inference import generate
    from scripts.utils import get_device
    from src.model import GPT2
    from src.tokenizer import EOT_TOKEN, EOT_TOKEN_ID, MESSAGE_END
    from src.tokenizer import enc as tokenizer

    device = get_device()
    model = GPT2.from_pretrained(Path(volume_path / checkpoint)).to(device)
    model.eval()
    print(f"loaded {checkpoint}")

    stop_ids = {tokenizer.encode_single_token(MESSAGE_END), EOT_TOKEN_ID}
    responses = []
    for prompt in tqdm(prompts, desc="ifeval"):
        # put the prompt in the chat template, ending with the assistant header to prompt a reply
        chat = to_chat_format(role="user", content=prompt, with_generation=True)
        prompt_len = len(tokenizer.encode(chat, allowed_special="all"))
        max_length = context_length - prompt_len
        assert max_length > 0  # ensure that the prompt fits in the context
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
        # keep only the reply: drop the prompt and the stop token
        text = tokenizer.decode(out[..., prompt_len:].view(-1).tolist())
        responses.append(text.replace(MESSAGE_END, "").replace(EOT_TOKEN, ""))
    return responses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="run IFEval, generating on a Modal A10G")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="model .pt checkpoint, relative to the gpt2chat-train volume root",
    )
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N examples")
    args = parser.parse_args()
    examples = get_examples()
    if args.limit is not None:
        examples = examples[: args.limit]

    # enable_output streams Modal's logs; app.run() starts the app for this one call
    with modal.enable_output(), app.run():
        responses = generate_responses.remote(
            [example["prompt"] for example in examples],
            checkpoint=args.checkpoint,
            context_length=args.context_length,
            top_k=args.top_k,
        )

    # scoring is rule-based and needs no GPU, so it runs locally
    metric = evaluate_instruction_following(examples=examples, responses=responses)
    print(metric)

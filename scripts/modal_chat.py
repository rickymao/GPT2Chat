"""
Generate a reply from a checkpoint on a Modal GPU, using the checkpoints saved on the training volume.

    modal run scripts/modal_inference.py --prompt "What is the capital of France?"
    modal run scripts/modal_inference.py --checkpoint smoltalk/model_2026-12-08_05-21-28_03222.pt --max-length 200
"""

from pathlib import Path, PurePosixPath

import modal

app = modal.App("gpt2chat_inference")
PROJECT_DIR = Path(__file__).parent.parent  # folder above this script
MODAL_PROJECT_DIR = "/root/project"
image = (
    modal.Image.debian_slim(python_version="3.13")  # match .python-version; requires-python is >=3.13
    .apt_install("git")  # uv sync clones git dependencies (instruction-following-eval)
    .uv_pip_install("torch")
    .uv_sync(str(PROJECT_DIR))
    .env({"PYTHONPATH": MODAL_PROJECT_DIR})  # adds path for import to look for
    .add_local_dir(
        PROJECT_DIR,
        remote_path=MODAL_PROJECT_DIR,
        ignore=[
            "**/.git",
            "**/__pycache__",
            "**/.venv",
            "**/venv",
            "**/*.pt",
            "**/*.bin",
        ],
    )
)
volume = modal.Volume.from_name("gpt2chat-train")
volume_path = PurePosixPath("/data")
DEFAULT_CHECKPOINT = "smoltalk/model_2026-12-08_05-21-28_06443.pt"  # relative to the volume root


@app.function(gpu="A10G", max_containers=1, image=image, volumes={volume_path: volume}, timeout=60 * 10)
def generate(
    prompt: str,
    checkpoint: str = DEFAULT_CHECKPOINT,
    max_length: int = 100,
    top_k: int = 50,
    context_length: int = 1024,
) -> str:
    # imported here so they resolve inside the container, where the project is on PYTHONPATH
    from dataset.smoltalk import to_chat_format
    from scripts.inference import generate as generate_tokens
    from src.model import GPT2
    from src.tokenizer import enc as tokenizer

    device = "cuda"
    model = GPT2.from_pretrained(Path(volume_path / checkpoint)).to(device)
    model.eval()

    msg = to_chat_format(role="user", content=prompt, with_generation=True)
    resp = generate_tokens(model, msg=msg, max_length=max_length, device=device, top_k=top_k, context_length=context_length)
    return tokenizer.decode(resp.view(-1).tolist())


def run_generate(
    prompts: list[str],
    checkpoint: str = DEFAULT_CHECKPOINT,
    max_length: int = 100,
    top_k: int = 50,
    context_length: int = 1024,
) -> list[str]:
    """Call from any module like a normal function; starts the app and runs generate on a Modal GPU."""
    # enable_output streams Modal's logs (image build, container stdout); `modal run` turns this on, app.run() doesn't
    with modal.enable_output(), app.run():
        # .map is lazy, so consume it before the app shuts down; shared keyword args go in kwargs=
        return list(
            generate.map(
                prompts,
                kwargs={
                    "checkpoint": checkpoint,
                    "max_length": max_length,
                    "top_k": top_k,
                    "context_length": context_length,
                },
            )
        )


@app.local_entrypoint()
def main(
    prompt: str = "What is the capital of France?",
    checkpoint: str = DEFAULT_CHECKPOINT,
    max_length: int = 100,
    top_k: int = 50,
    context_length: int = 1024,
):
    print(
        generate.remote(
            prompt, checkpoint=checkpoint, max_length=max_length, top_k=top_k, context_length=context_length
        )
    )

"""
Train a model on a Modal GPU.

    pip install modal && modal setup     # one-time
    modal run modal_gpu_app.py           # train
    modal volume get training-vol /checkpoints ./checkpoints   # download results
"""

from pathlib import Path, PurePosixPath

import modal

app = modal.App("gpt2chat_train")
PROJECT_DIR = Path(__file__).parent.parent  # folder above this script
MODAL_PROJECT_DIR = "/root/project"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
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
volume = modal.Volume.from_name("gpt2chat-train", create_if_missing=True)
volume_path = PurePosixPath("/data")
NUM_GPU = 2
gpu = f"B200:{NUM_GPU}"


@app.function(
    gpu=gpu,
    image=image,
    volumes={volume_path: volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=60 * 60 * 6,
)
def train(module: str = "scripts.train"):
    import subprocess

    subprocess.run(
        [
            "torchrun",
            "--standalone",
            f"--nproc-per-node={NUM_GPU}",
            "-m",
            module,
            "--train-dir",
            str(volume_path / "smoltalk"),
            "--log-dir",
            str(volume_path / "smoltalk"),
            "--checkpoint-path",
            str(volume_path / "fineweb_edu" / "model_2026-11-30_23-01-48_19072.pt"),
            "--load-masks",
            "--name",
            "sft-masked"
        ],
        check=True,
        cwd="/root/project",
    )


@app.local_entrypoint()
def main():
    train.remote()

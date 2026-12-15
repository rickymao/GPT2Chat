import argparse
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from time import perf_counter

import torch
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from scripts.utils import use_dpp
from src.dataloader import DataLoader
from src.model import GPT2
from src.scheduler import get_cosine_annealing_lr

volume_path = PurePosixPath("/data")


@dataclass
class Hyperparameters:
    steps: int = 6444  # must be two epochs
    checkpoint_steps: int = 3222
    batch_size: int = 64
    warmup_it: int = 647  # based on alignment handbook
    context_length: int = 1024
    weight_decay: float = 0.1  # based on alignment handbook
    base_lr: float = 3e-4  # based on alignment handbook
    min_lr: float = 0.0

SFT_HP = Hyperparameters(
    steps=6444,
    checkpoint_steps=3222,
    batch_size=64,
    warmup_it=647,
    context_length=1024,
    weight_decay=0.1,
    base_lr=3e-4,
    min_lr=0.0
)


def log(
    loss: torch.Tensor | float,
    device: str,
    log_path: PurePosixPath,
    config: Hyperparameters,
    start_time: float,
    step: int,
    world_size: int,
    grad_acc_steps: int,
    grad_norm: torch.Tensor,
    lr: float,
    wandb_run=None,
):
    if "cuda" in device:
        torch.cuda.synchronize()
    tn = perf_counter()
    tt = tn - start_time
    toks = config.batch_size * config.context_length * grad_acc_steps * world_size
    tkps = toks / tt
    log_str = f"step {step} | lr {lr} | loss {loss:.4f} | {(tt * 1000):.3f} ms | grad_norm {grad_norm} | {tkps:.2f} tok/s"
    with open(log_path, "a") as f:
        f.write(log_str + "\n")
    print(log_str)
    if wandb_run is not None:
        wandb_run.log(
            {
                "train/loss": float(loss),
                "train/lr": lr,
                "train/grad_norm": float(grad_norm),
                "train/tok_per_s": tkps,
                "train/step_ms": tt * 1000,
            },
            step=step,
        )

def log_val(step: int, loss: torch.Tensor):
    msg = (5 * "=") + f"| STEP {step} | loss {loss} |" + (5 * "=")
    print(msg)


# get the param groups used for the optimizer
def get_param_groups(
    model: torch.nn.Module, weight_decay: float, is_master: bool = False
):
    decay = []
    no_decay = []
    for p in model.parameters():
        if p.requires_grad == False:
            continue
        if len(p.shape) >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    num_decay = sum(p.numel() for p in decay)
    num_non_decay = sum(p.numel() for p in no_decay)
    if is_master:
        print(f"{num_decay} decay parameters and {num_non_decay} non-decay parameters")
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def train(
    config: Hyperparameters,
    name: str,
    train_dir: str,
    val_dir: str,
    log_dir: str,
    seed: int,
    checkpoint_path: str,
    total_batch_size: int,
    load_masks=False,
):
    dpp = use_dpp()
    is_dpp = dpp["is_dpp"]
    device = dpp["device"]
    # autocast takes a bare device type ("cuda"), not "cuda:N"
    device_type = "cuda" if "cuda" in device else device
    rank = dpp["rank"]
    local_rank = dpp["local_rank"]
    world_size = dpp["world_size"]
    is_master = dpp["is_master"]
    # run start time, used to name this run's log and checkpoint files
    run_stamp = f"{name}-{datetime.now():%Y-%m-%d_%H-%M-%S}"
    log_path = PurePosixPath(log_dir) / f"logs_{run_stamp}.txt"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # only log to wandb from the master process, and only if an API key is set
    wandb_run = None
    if is_master and os.environ.get("WANDB_API_KEY"):
        import wandb

        hparams = asdict(config)
        wandb_run = wandb.init(
            project="gpt2chat",
            name=run_stamp,
            config={
                **hparams,
                "total_batch_size": total_batch_size,
                "world_size": world_size,
                "seed": seed,
                "checkpoint_path": checkpoint_path,
            },
        )

    model = GPT2.from_pretrained(Path(checkpoint_path)).to(device)
    if is_master:
        print(f"loaded pretrained weights from {checkpoint_path}")
    model.compile()
    raw_model = model
    if is_dpp:
        model = DDP(model, device_ids=[local_rank])
        raw_model = model.module

    torch.set_float32_matmul_precision("high")
    train_loader = DataLoader(
        data_dir=train_dir,
        batch_size=config.batch_size,
        context_length=config.context_length,
        rank=rank,
        world_size=world_size,
        is_master=is_master,
        load_masks=load_masks,
    )
    val_loader = DataLoader(
        data_dir=val_dir,
        split="val",
        batch_size=config.batch_size,
        context_length=config.context_length,
        rank=rank,
        world_size=world_size,
        is_master=is_master,
        load_masks=load_masks,
    )
    param_groups = get_param_groups(model, config.weight_decay, is_master=is_master)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.base_lr,
        betas=(0.9, 0.95),
        weight_decay=config.weight_decay,
        eps=1e-8,
        fused=True,
    )
    # ensure that total batch size can be split into divisible chunks for the GPUs
    assert (
        total_batch_size % (config.batch_size * config.context_length * world_size) == 0
    )
    # we want to process total_batch_size in one training step collectively across all GPUs
    # As a result we take in consideration the number of processes/GPUs to get the grad_acc_steps for each GPU
    grad_acc_steps = total_batch_size // (
        config.batch_size * config.context_length * world_size
    )
    if is_master:
        print(f"total batch size: {total_batch_size} tokens")
        print(f"grad acc steps: {grad_acc_steps}")

    # training loop
    for i in range(config.steps):
        is_last_step = i == (config.steps - 1)
        # VALIDATION
        if i > 0 and (i % 1000 == 0 or is_last_step):
            model.eval()
            val_loader.reset()  # to always pick the same batches on val
            loss_acc = torch.zeros((), device=device)  # the loss for the big batch
            val_acc_steps = 20
            with torch.no_grad():
                for _ in range(val_acc_steps):
                    x, y, mask = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    # get the corresponding mask and apply to y with -100
                    if mask is not None:
                        mask = mask.to(device=device)
                        y.masked_fill_(mask=~mask, value=-100)

                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        _, loss = model(x, y)
                    loss = loss / val_acc_steps
                    loss_acc += loss.detach()
            if is_dpp:
                torch.distributed.all_reduce(
                    loss_acc, op=torch.distributed.ReduceOp.AVG
                )
            if is_master:
                log_val(step=i, loss=loss_acc)
                if wandb_run is not None:
                    wandb_run.log({"val/loss": loss_acc.item()}, step=i)

        # TRAINING
        model.train()
        lr = get_cosine_annealing_lr(
            step=i,
            warmup_it=config.warmup_it,
            cosine_it=config.steps,
            max_lr=config.base_lr,
            min_lr=config.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        t0 = perf_counter()
        optimizer.zero_grad()
        loss_acc = torch.zeros((), device=device)  # the loss for the big batch
        for j in range(grad_acc_steps):
            is_last = j == (grad_acc_steps - 1)
            # load dataset
            x, y, mask = train_loader.next_batch()
            x, y = x.to(device), y.to(device)

            # get the corresponding mask and apply to y with -100
            if mask is not None:
                mask = mask.to(device=device)
                y.masked_fill_(mask=~mask, value=-100)

            # set ctx to not sync grads thru DDP during acc steps until its finished acc
            ctx = nullcontext()
            if isinstance(model, DDP) and not is_last:
                ctx = model.no_sync()
            with ctx:
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                if not loss:
                    continue
                loss = loss / grad_acc_steps
                loss.backward()
                loss_acc += loss.detach()
        if is_dpp:
            torch.distributed.all_reduce(loss_acc, op=torch.distributed.ReduceOp.AVG)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if is_master:
            log(
                loss=loss_acc,
                log_path=log_path,
                config=config,
                device=device,
                start_time=t0,
                step=i,
                world_size=world_size,
                grad_norm=grad_norm,
                grad_acc_steps=grad_acc_steps,
                lr=lr,
                wandb_run=wandb_run,
            )
        # CHECKPOINT
        if is_master and i > 0 and (i % config.checkpoint_steps == 0 or is_last_step):
            state = raw_model.state_dict()
            ckpt_path = PurePosixPath(log_dir) / f"model_{run_stamp}_{i:05d}.pt"
            checkpoint = {
                "model": state,
                "config": raw_model.config,
                "step": i,
                "seed": seed,
            }
            torch.save(checkpoint, ckpt_path)
    if wandb_run is not None:
        wandb_run.finish()
    if is_dpp:
        destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-dir", required=True, help="dataset directory for training"
    )
    parser.add_argument("--log-dir", required=True)
    parser.add_argument(
        "--load-masks",
        action="store_true",
        default=False,
        help="load the masks for each data shard in data loaders",
    )
    parser.add_argument(
        "--checkpoint-path",
        required=True,
        help="pretrained .pt checkpoint to initialize the model from",
    )
    parser.add_argument("--name", required=True, help="name of the training run")
    parser.add_argument("--seed", default=1337, help="seed used for the training run")
    args = parser.parse_args()
    train_dir = args.train_dir
    log_dir = args.log_dir
    load_masks = args.load_masks
    name = args.name
    seed = args.seed

    train(
        SFT_HP,
        name=name,
        train_dir=train_dir,
        log_dir=log_dir,
        val_dir=train_dir,
        checkpoint_path=args.checkpoint_path,
        total_batch_size=131_072,
        load_masks=load_masks,
        seed=seed
    )

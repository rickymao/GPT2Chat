import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from time import perf_counter

import torch
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from scripts.utils import use_dpp
from src.dataloader import DataLoader
from src.model import GPT2, ModelConfig
from src.scheduler import get_cosine_annealing_lr

volume_path = PurePosixPath("/data")


@dataclass
class Hyperparameters:
    steps = 3234
    checkpoint_steps = 1000
    batch_size = 64
    warmup_it = 715
    context_length = 1024
    weight_decay = 0.1
    base_lr = 6e-4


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
):
    if "cuda" in device:
        torch.cuda.synchronize()
    tn = perf_counter()
    tt = tn - start_time
    toks = config.batch_size * config.context_length * grad_acc_steps * world_size
    tkps = toks / tt
    log_str = f"step {step} | lr {lr} | loss {loss:.4f} | {(tt * 1000):.3f} ms | grad_norm {grad_norm} | {tkps:.2f} tok/s"
    with open(log_path, "a") as f:
        f.write(log_str + '\n')
    print(log_str)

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


def train(config: Hyperparameters, train_dir: str, val_dir: str, log_dir: str, total_batch_size = 524_288):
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
    run_stamp = f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    log_path = PurePosixPath(log_dir) / f"logs_{run_stamp}.txt"
    SEED = 1337
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)

    model = GPT2(ModelConfig()).to(device)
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
    )
    val_loader = DataLoader(
        data_dir=val_dir,
        split="val",
        batch_size=config.batch_size,
        context_length=config.context_length,
        rank=rank,
        world_size=world_size,
        is_master=is_master,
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
        if i > 0 and i % 1000 == 0:
            model.eval()
            val_loader.reset()  # to always pick the same batches on val
            loss_acc = torch.zeros((), device=device)  # the loss for the big batch
            val_acc_steps = 20
            with torch.no_grad():
                for _ in range(val_acc_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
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

        # TRAINING
        model.train()
        lr = get_cosine_annealing_lr(
            step=i,
            warmup_it=config.warmup_it,
            cosine_it=config.steps,
            max_lr=config.base_lr,
            min_lr=0.1 * config.base_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        t0 = perf_counter()
        optimizer.zero_grad()
        loss_acc = torch.zeros((), device=device)  # the loss for the big batch
        for j in range(grad_acc_steps):
            is_last = j == (grad_acc_steps - 1)
            # load dataset
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)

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
            )
        # CHECKPOINT
        if is_master and i > 0 and (i % config.checkpoint_steps == 0 or is_last_step):
            state = raw_model.state_dict()
            ckpt_path = PurePosixPath(log_dir) / f"model_{run_stamp}_{i:05d}.pt"
            checkpoint = {
                "model": state,
                "config": raw_model.config,
                "step": i,
                "seed": SEED,
            }
            torch.save(checkpoint, ckpt_path)
    if is_dpp:
        destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True, help="dataset directory for training")
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    train_dir = args.train_dir
    log_dir = args.log_dir

    train(Hyperparameters(), train_dir=train_dir, log_dir=log_dir, val_dir=train_dir, total_batch_size=131_072)

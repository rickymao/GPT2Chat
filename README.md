# gpt2chat

Implementation of a base GPT-2 (124M parameters) to a chat and reasoning model in PyTorch.

## Roadmap

- [x] **Base model**: train GPT-2 from scratch
- [x] **Chat**: supervised fine-tuning (SFT) of the base model for chat
- [x] **Chat eval**: Alpaca-eval and IFeval for evaluating chat quality
- [ ] **Alignment**: Direct Preference Optimization (DPO) on the SFT model to align it with human preferences
- [ ] **Reasoning**: TBD

## Structure

```
dataset/    datasets and dataset class
scripts/    Training, inference, data loader, and utilities
src/        GPT-2 model definition
```

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root with your [Hugging Face token](https://huggingface.co/settings/tokens), used to download datasets:

```bash
HF_TOKEN=hf_...
```

## Usage

Train the model:

```bash
uv run python -m scripts.train
```

Generate text (top-k sampling, k=50):

```bash
uv run python -m scripts.inference
```

## Evaluation

Evaluate a checkpoint on the [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) validation set (10,042 examples, length-normalized accuracy). Pass the checkpoint to evaluate (`--limit N` scores only the first N examples):

```bash
uv run -m evaluation.hellaswag --checkpoint dataset/fineweb_edu/model_2026-11-30_23-01-48_19072.pt
```

For reference, OpenAI's GPT-2 124M scores about 0.29 and random guessing scores 0.25.

## Tests

```bash
uv run -m pytest
```

## Stack

PyTorch, tiktoken (GPT-2 tokenizer), einops, transformers.

## Visualization

Check out a visualization of the model [here](https://claude.ai/artifact/UoxfiQAXB6ce99eNiZK1cA)

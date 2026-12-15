import argparse
import ast
import datetime
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dotenv
from openai import OpenAI
from tqdm import tqdm
from yaml import safe_load

from src.tokenizer import SYSTEM_ROLE

dotenv.load_dotenv()

EVAL_PATH = Path("evaluation/alpaca_evals/")
MODEL = "gpt-6-luna"

def load_comparison(baseline_path: str | Path, candidate_path: str | Path) -> list[tuple[dict, dict]]:
    """
    get the baseline and candidate paths and load their examples paired
    """
    with open(baseline_path) as f1, open(candidate_path) as f2:
        base = json.load(f1)
        cand = json.load(f2)

    assert len(base) == len(cand)  # simple check on if they have the same examples

    return list(zip(base, cand))


def format_eval_prompt(template: str, model_1: dict[str, Any], model_2: dict[str, Any]):
    assert (
        model_1["instruction"] == model_2["instruction"]
    )  # they must be the same example
    inst = model_1["instruction"]
    out1 = model_1["output"]
    out2 = model_2["output"]

    return template.replace("{instruction}", inst).replace("{output_1}", out1).replace("{output_2}", out2) 
                            
def prompt_to_completions(prompt: str):
    """
    parse the alpaca_eval prompt and create completions for OpenAI API
    """
    MSG_RE = re.compile(
        r"<\|im_start\|>(system|user)[ \t]*\r?\n(.*?)<\|im_end\|>",
        re.DOTALL,
    )
    completions = []

    for role, content in MSG_RE.findall(prompt):
        role = "developer" if role == SYSTEM_ROLE else role
        completions.append({
            "role": role,
            "content": content
        })
    return completions

def validate_result(rankings: list[dict[str, Any]]):
    for rank in rankings:
        if "model" not in rank or "rank" not in rank:
            raise ValueError("missing required keys")

        if rank["model"] not in {"model_1", "model_2"}:
            raise ValueError("incorrect model value")

        if rank["rank"] not in {1,2}:
            raise ValueError("incorrect rank value")

@dataclass
class Config:
    prompt_template: str
    completions_kwargs: dict[str, str | float | int | None]
    batch_size: int


if __name__ == "__main__":

    # get args for baseline path and candidate path
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, help="path for the baseline to compare")
    parser.add_argument("--model", default=MODEL, help="model name for the judge")
    parser.add_argument("--candidate", type=Path, help="path for the candidate to compare")
    args = parser.parse_args()
    # initialize
    client = OpenAI()
    inputs = []
    traces = []
    timestamp = f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"
    win_rates = {}
    # get the configuration
    with open(EVAL_PATH / "alpaca_eval_configs.yaml") as f:
        obj = safe_load(f.read())
    config = Config(**obj)
    # get the prompt
    prompt_path = config.prompt_template
    with open(prompt_path) as f:
        prompt = f.read()

    # load in the output comparison
    comparisons = load_comparison(
        baseline_path=args.baseline,
        candidate_path=args.candidate,
    )
    num_comparisons = len(comparisons)
    for base, cand in comparisons:
        # fill in the prompt
        swap = bool(random.randint(0, 1)) # shuffle
        model_1 = cand if swap else base
        model_2 = base if swap else cand
        eval_prompt = format_eval_prompt(prompt, model_1=model_1, model_2=model_2)
        # format the prompt into chat array
        completions = prompt_to_completions(eval_prompt)

        input = {
            "model_1": model_1["generator"],
            "output_1": model_1["output"],
            "model_2": model_2["generator"],
            "output_2": model_2["output"],
            "completions": completions
        }
        inputs.append(input)
 
    # run the completion across pool
    for input in tqdm(inputs, desc="testing"):
        msg = input["completions"]
        resp = client.responses.create(model=args.model, reasoning={"effort": "none"}, temperature=1, input=msg)
        resp = resp.output_text
        # load json
        rankings = ast.literal_eval(resp)
        validate_result(rankings)

        # save trace
        trace = {**input, "answer": resp}

        if input["output_1"] == input["output_2"]:
            for rank in rankings:
                generator = input[rank["model"]]
                if win_rates.get(generator) is None:
                    win_rates[generator] = 0
                win_rates[generator] += 0.5
        else:
            # else check ranking 
            for rank in rankings:
                if rank["rank"] == 1:
                    generator = input[rank["model"]]
                    if win_rates.get(generator) is None:
                        win_rates[generator] = 0
                    win_rates[generator] += 1

        traces.append(trace)
    
    # calculate stats
    for k, v in win_rates.items():
        print(f"{k}: {v/num_comparisons:.3f} win rate")

    with open(EVAL_PATH / "outputs" / f"alpaca_eval_traces_{timestamp}.json", "w") as f:
        json.dump(traces, f)
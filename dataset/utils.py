from typing import Iterable


def print_prompts(prompts: Iterable[str], limit: int | None = None, width: int = 80) -> None:
    """Print prompts one after another, each numbered and separated by a divider line."""
    divider = "=" * width
    for i, prompt in enumerate(prompts):
        if limit is not None and i >= limit:
            break
        print(divider)
        print(f"[{i}]")
        print(divider)
        print(prompt.rstrip("\n"))
        print()
    print(divider)

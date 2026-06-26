from datasets import load_dataset
from typing import Optional


_ALPACA_PROMPT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)

_ALPACA_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)


def _format_alpaca(example: dict) -> dict:
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    output = example.get("output", "")
    if input_text:
        prompt = _ALPACA_PROMPT.format(instruction=instruction, input=input_text)
    else:
        prompt = _ALPACA_PROMPT_NO_INPUT.format(instruction=instruction)
    return {"prompt": prompt, "response": output}


def load_sft_dataset(
    path: str,
    split: str = "train",
    name: Optional[str] = None,
    format_fn=None,
):
    ds = load_dataset(path, name=name, split=split, trust_remote_code=True)
    if format_fn is not None:
        ds = ds.map(format_fn)
    elif "instruction" in ds.column_names and "output" in ds.column_names:
        ds = ds.map(_format_alpaca)
    if "prompt" not in ds.column_names:
        if "question" in ds.column_names:
            ds = ds.rename_column("question", "prompt")
        elif "input" in ds.column_names:
            ds = ds.rename_column("input", "prompt")
    if "response" not in ds.column_names:
        for col in ("answer", "output", "target", "response"):
            if col in ds.column_names:
                ds = ds.rename_column(col, "response")
                break
    return ds

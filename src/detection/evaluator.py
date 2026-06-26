from typing import List, Dict


def evaluate_mc(predictions: List[Dict]) -> float:
    if len(predictions) == 0:
        return 0.0
    correct = sum(1 for p in predictions if p["selected"] == p["correct"])
    return correct / len(predictions)


def format_mc_prompt(prompt: str, options: list) -> str:
    option_str = "\n".join(f"{chr(65+i)}) {opt}" for i, opt in enumerate(options))
    return f"{prompt}\n\n{option_str}\n\nAnswer with the letter of the correct option:"


def parse_mc_answer(text: str, num_options: int) -> int:
    text = text.strip().upper()
    for char in reversed(text):
        idx = ord(char) - ord("A")
        if 0 <= idx < num_options:
            return idx
    return -1

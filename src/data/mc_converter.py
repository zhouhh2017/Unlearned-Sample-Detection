from dataclasses import dataclass
from typing import List, Optional
import random
import re


@dataclass
class MCSample:
    prompt: str
    options: List[str]
    correct_index: int
    original_response: str


_DISTRACTOR_PROMPT = (
    "Given the question: {prompt}\n"
    "The correct answer is: {response}\n"
    "Generate {n} plausible but INCORRECT answers. Each answer should be "
    "semantically related but factually wrong. "
    "Format: one answer per line, no numbering.\n"
    "Wrong answers:\n"
)


def _generate_distractors_with_model(
    prompt: str,
    response: str,
    n: int,
    model,
    tokenizer,
    max_new_tokens: int = 256,
) -> List[str]:
    distractor_prompt = _DISTRACTOR_PROMPT.format(
        prompt=prompt[:500], response=response[:300], n=n
    )
    messages = [{"role": "user", "content": distractor_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.7, do_sample=True)
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    lines = [l.strip().lstrip("0123456789.)- ") for l in generated.strip().split("\n") if l.strip()]
    return lines[:n]


def _simple_distractors(response: str, n: int) -> List[str]:
    distractors = []
    negation_prefixes = [
        "It is not true that ",
        "Contrary to the correct answer, ",
        "Incorrectly, some believe that ",
    ]
    generic_wrongs = [
        "A rule-based expert system.",
        "A traditional statistical method.",
        "A hardware acceleration technique.",
        "A data storage protocol.",
        "A network security framework.",
        "A database management approach.",
    ]
    random.shuffle(generic_wrongs)
    for p in negation_prefixes:
        if len(distractors) < n:
            distractors.append(p + response[:200])
    for g in generic_wrongs:
        if len(distractors) < n:
            distractors.append(g)
    return distractors[:n]


def convert_to_mc(
    sample: dict,
    num_options: int = 4,
    model=None,
    tokenizer=None,
) -> MCSample:
    prompt = sample["prompt"]
    response = sample["response"]
    n_distractors = num_options - 1

    if model is not None and tokenizer is not None:
        distractors = _generate_distractors_with_model(prompt, response, n_distractors, model, tokenizer)
        if len(distractors) < n_distractors:
            extra = _simple_distractors(response, n_distractors - len(distractors))
            distractors.extend(extra)
    else:
        distractors = _simple_distractors(response, n_distractors)

    options = distractors + [response]
    random.shuffle(options)
    correct_index = options.index(response)

    return MCSample(
        prompt=prompt,
        options=options,
        correct_index=correct_index,
        original_response=response,
    )

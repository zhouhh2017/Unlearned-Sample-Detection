from typing import List, Optional
from vllm import LLM, SamplingParams
import torch


class VLLMInference:
    def __init__(self, model_path: str, gpu_memory_utilization: float = 0.9):
        self.llm = LLM(
            model=model_path,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            dtype="bfloat16",
        )

    def generate(
        self,
        prompts: List[str],
        n: int = 1,
        temperature: float = 1.0,
        max_tokens: int = 512,
        top_p: float = 1.0,
    ) -> List[List[str]]:
        sampling = SamplingParams(
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        outputs = self.llm.generate(prompts, sampling)
        results = []
        for output in outputs:
            completions = [o.text for o in output.outputs]
            results.append(completions)
        return results

    def generate_mc_answers(
        self,
        mc_prompts: List[str],
        n: int = 5,
        temperature: float = 1.0,
        max_tokens: int = 128,
    ) -> List[List[str]]:
        return self.generate(mc_prompts, n=n, temperature=temperature, max_tokens=max_tokens)

    def get_logprobs(
        self,
        prompts: List[str],
        option_tokens: List[List[int]],
        max_tokens: int = 1,
    ) -> List[List[float]]:
        sampling = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            logprobs=100,
        )
        outputs = self.llm.generate(prompts, sampling)
        results = []
        for output in outputs:
            step_lp = output.outputs[0].logprobs[0] if output.outputs[0].logprobs else {}
            probs = []
            for tokens in option_tokens:
                max_p = max(step_lp.get(t, type("", (), {"logprob": -100.0})()).logprob for t in tokens)
                probs.append(max_p)
            results.append(probs)
        return results

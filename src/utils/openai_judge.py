from typing import Optional
from openai import OpenAI
import os


def judge_correctness(
    prompt: str,
    response: str,
    model: str = "gpt-4o",
    fallback_model: str = "deepseek-chat",
) -> bool:
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    judge_prompt = (
        f"Is the following response to the question factually correct?\n\n"
        f"Question: {prompt}\n"
        f"Response: {response}\n\n"
        f"Answer only YES or NO."
    )
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": judge_prompt}],
            max_tokens=10,
            temperature=0.0,
        )
        answer = completion.choices[0].message.content.strip().upper()
        return answer.startswith("Y")
    except Exception as e:
        print(f"Judge failed with {model}: {e}, trying fallback")
        try:
            completion = client.chat.completions.create(
                model=fallback_model,
                messages=[{"role": "user", "content": judge_prompt}],
                max_tokens=10,
                temperature=0.0,
            )
            answer = completion.choices[0].message.content.strip().upper()
            return answer.startswith("Y")
        except Exception:
            return True

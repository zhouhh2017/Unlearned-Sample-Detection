import subprocess
import tempfile
import os
from typing import List, Tuple, Optional
from pathlib import Path


Triplet = Tuple[str, str, str]


def extract_triplets_from_text(
    text: str,
    openie_jar: Optional[str] = None,
) -> List[Triplet]:
    if openie_jar and Path(openie_jar).exists():
        return _extract_with_stanford_openie(text, openie_jar)
    return _extract_with_rules(text)


def _extract_with_stanford_openie(text: str, jar_path: str) -> List[Triplet]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(text)
        f.flush()
        cmd = [
            "java", "-jar", jar_path,
            "--format", "tsv",
            f.name,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            triplets = []
            for line in result.stdout.strip().split("\n"):
                if line:
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        triplets.append((parts[-3], parts[-2], parts[-1]))
            return triplets
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return _extract_with_rules(text)
        finally:
            os.unlink(f.name)


def _extract_with_rules(text: str) -> List[Triplet]:
    triplets = []
    sentences = text.replace("?", ".").replace("!", ".").split(".")
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        words = sent.split()
        if len(words) < 3:
            continue
        for i, w in enumerate(words):
            if w.lower() in ("is", "are", "was", "were", "has", "have", "had"):
                subj = " ".join(words[:i])
                obj = " ".join(words[i+1:])
                if subj and obj:
                    triplets.append((subj, w.lower(), obj))
                break
    return triplets


def batch_extract_triplets(
    samples: List[dict],
    text_key: str = "response",
) -> List[List[Triplet]]:
    return [extract_triplets_from_text(s.get(text_key, "")) for s in samples]

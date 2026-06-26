from typing import List, Tuple, Dict
from sentence_transformers import SentenceTransformer, util


_model = None


def _get_model(model_name: str = "efederici/sentence-bert-base"):
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    return _model


def compute_similarity_matrix(
    texts: List[str],
    model_name: str = "efederici/sentence-bert-base",
) -> List[List[float]]:
    model = _get_model(model_name)
    embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    sim_matrix = util.cos_sim(embeddings, embeddings)
    return sim_matrix.cpu().tolist()


def find_conflicting_pairs(
    texts: List[str],
    threshold: float = 0.85,
    model_name: str = "efederici/sentence-bert-base",
) -> List[Tuple[int, int, float]]:
    sim_matrix = compute_similarity_matrix(texts, model_name)
    conflicts = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if sim_matrix[i][j] > threshold:
                conflicts.append((i, j, sim_matrix[i][j]))
    return conflicts

import torch
from torch.functional import F


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    m = 0.5 * (p + q)
    kl_pm = F.kl_div(m.log(), p, reduction="sum")
    kl_qm = F.kl_div(m.log(), q, reduction="sum")
    return 0.5 * kl_pm.item() + 0.5 * kl_qm.item()

# src/utils/metrics.py
from typing import Dict
import torch
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(preds: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """
    计算分类评估指标

    Args:
        preds: 预测logits，形状 (batch_size, num_labels)
        labels: 真实标签，形状 (batch_size,)

    Returns:
        包含评估指标的字典
    """
    preds = preds.argmax(dim=-1).cpu().numpy()
    labels = labels.cpu().numpy()

    accuracy = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_weighted = f1_score(labels, preds, average="weighted")

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }

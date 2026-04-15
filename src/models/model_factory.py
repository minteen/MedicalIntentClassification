# src/models/model_factory.py
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from src.utils.config import ModelConfig


def get_tokenizer(model_name_or_path: str) -> PreTrainedTokenizer:
    """获取预训练Tokenizer"""
    return AutoTokenizer.from_pretrained(model_name_or_path)


def get_model(config: ModelConfig) -> PreTrainedModel:
    """
    获取预训练序列分类模型

    Args:
        config: 模型配置

    Returns:
        预训练模型
    """
    # 只使用通用参数，dropout使用模型默认值
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name_or_path,
        num_labels=config.num_labels,
    )
    return model

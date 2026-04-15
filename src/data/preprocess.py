# src/data/preprocess.py
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


def preprocess_text(text: str) -> str:
    """
    文本预处理：移除多余空白和特殊字符

    Args:
        text: 原始文本

    Returns:
        预处理后的文本
    """
    # 移除多余空白
    text = re.sub(r"\s+", " ", text)
    # 移除首尾空白
    text = text.strip()
    return text


def load_json_data(file_path: Path) -> List[Dict[str, str]]:
    """
    加载JSON格式的数据

    Args:
        file_path: JSON文件路径

    Returns:
        数据列表，每个元素包含query和label
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


class LabelEncoder:
    """标签编码器：在字符串标签和整数ID之间转换"""

    def __init__(self):
        self.label2id: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}

    def fit(self, labels: List[str]) -> "LabelEncoder":
        """从标签列表中学习标签映射"""
        unique_labels = sorted(list(set(labels)))
        self.label2id = {label: idx for idx, label in enumerate(unique_labels)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
        return self

    def encode(self, label: str) -> int:
        """将字符串标签转换为整数ID"""
        return self.label2id[label]

    def decode(self, idx: int) -> str:
        """将整数ID转换为字符串标签"""
        return self.id2label[idx]

    @property
    def num_labels(self) -> int:
        """返回标签数量"""
        return len(self.label2id)

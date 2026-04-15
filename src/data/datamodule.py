# src/data/datamodule.py
from pathlib import Path
from typing import Optional
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from .preprocess import load_json_data, preprocess_text, LabelEncoder
from src.utils.config import DataConfig


class KUAKEQICDataset(Dataset):
    """KUAKE-QIC数据集的PyTorch Dataset"""

    def __init__(
        self,
        data: list,
        tokenizer: AutoTokenizer,
        label_encoder: LabelEncoder,
        max_seq_length: int = 128,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = preprocess_text(item["query"])
        label = item["label"]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )

        # 移除batch维度
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        encoding["labels"] = self.label_encoder.encode(label)

        return encoding


class KUAKEQICDataModule(pl.LightningDataModule):
    """KUAKE-QIC数据集的LightningDataModule"""

    def __init__(self, config: DataConfig, tokenizer: AutoTokenizer):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.label_encoder = LabelEncoder()
        self.train_dataset: Optional[KUAKEQICDataset] = None
        self.val_dataset: Optional[KUAKEQICDataset] = None
        self.test_dataset: Optional[KUAKEQICDataset] = None

    def prepare_data(self):
        """数据准备阶段：只执行一次，不进行状态更新"""
        pass

    def setup(self, stage: Optional[str] = None):
        """数据设置阶段：在每个GPU上执行"""
        data_dir = Path(self.config.data_dir)

        # 加载训练数据并学习标签映射
        train_data = load_json_data(data_dir / self.config.train_file)

        # 从训练数据中学习标签
        all_labels = [item["label"] for item in train_data]
        self.label_encoder.fit(all_labels)

        # 创建数据集
        if stage == "fit" or stage is None:
            val_data = load_json_data(data_dir / self.config.val_file)
            self.train_dataset = KUAKEQICDataset(
                train_data,
                self.tokenizer,
                self.label_encoder,
                max_seq_length=128,
            )
            self.val_dataset = KUAKEQICDataset(
                val_data,
                self.tokenizer,
                self.label_encoder,
                max_seq_length=128,
            )

        if stage == "test" or stage is None:
            test_data = load_json_data(data_dir / self.config.test_file)
            self.test_dataset = KUAKEQICDataset(
                test_data,
                self.tokenizer,
                self.label_encoder,
                max_seq_length=128,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

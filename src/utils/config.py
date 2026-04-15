# src/utils/config.py
from dataclasses import dataclass
from typing import Optional
from omegaconf import OmegaConf, DictConfig


@dataclass
class ModelConfig:
    model_name_or_path: str = "medicalai/ClinicalBERT"
    num_labels: int = 11
    dropout: float = 0.1
    max_seq_length: int = 128


@dataclass
class DataConfig:
    data_dir: str = "data/KUAKE-QIC"
    train_file: str = "train.json"
    val_file: str = "dev.json"
    test_file: str = "test.json"
    batch_size: int = 32
    num_workers: int = 4


@dataclass
class TrainingConfig:
    max_epochs: int = 10
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_clip_val: float = 1.0
    precision: int = 32
    accelerator: str = "auto"
    devices: str = "auto"


@dataclass
class PathsConfig:
    logs_dir: str = "logs"
    checkpoints_dir: str = "checkpoints"
    experiment_name: str = "medical_intent_classification"


@dataclass
class Config:
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    training: TrainingConfig = TrainingConfig()
    paths: PathsConfig = PathsConfig()

    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        cfg = OmegaConf.load(config_path)
        return cls(
            model=ModelConfig(**cfg.model),
            data=DataConfig(**cfg.data),
            training=TrainingConfig(**cfg.training),
            paths=PathsConfig(**cfg.paths),
        )

    def to_dictconfig(self) -> DictConfig:
        return OmegaConf.structured(self)

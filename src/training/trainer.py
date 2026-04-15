# src/training/trainer.py
from pathlib import Path
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import TensorBoardLogger
from src.utils.config import TrainingConfig, PathsConfig


def create_trainer(
    training_config: TrainingConfig,
    paths_config: PathsConfig,
    use_early_stopping: bool = False,
) -> pl.Trainer:
    """
    创建PyTorch Lightning Trainer

    Args:
        training_config: 训练配置
        paths_config: 路径配置
        use_early_stopping: 是否使用Early Stopping

    Returns:
        配置好的Trainer实例
    """
    # 创建日志目录和checkpoint目录
    logs_dir = Path(paths_config.logs_dir)
    checkpoints_dir = Path(paths_config.checkpoints_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # TensorBoard Logger
    logger = TensorBoardLogger(
        save_dir=str(logs_dir),
        name=paths_config.experiment_name,
    )

    # Callbacks
    callbacks = []

    # Model Checkpoint - 保存最佳模型
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoints_dir / paths_config.experiment_name),
        filename="best_model",
        monitor="val_accuracy",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    callbacks.append(checkpoint_callback)

    # Learning Rate Monitor
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_monitor)

    # Early Stopping (可选)
    if use_early_stopping:
        early_stopping = EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            mode="max",
            verbose=True,
        )
        callbacks.append(early_stopping)

    # 创建Trainer
    trainer = pl.Trainer(
        max_epochs=training_config.max_epochs,
        accelerator=training_config.accelerator,
        devices=training_config.devices,
        precision=training_config.precision,
        gradient_clip_val=training_config.gradient_clip_val,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    return trainer

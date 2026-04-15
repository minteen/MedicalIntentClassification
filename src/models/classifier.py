# src/models/classifier.py
from typing import Dict, Any, Optional, List
import pytorch_lightning as pl
import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from .model_factory import get_model
from src.utils.config import ModelConfig, TrainingConfig
from src.utils.metrics import compute_metrics


class IntentClassifier(pl.LightningModule):
    """意图分类器的LightningModule"""

    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model_config = model_config
        self.training_config = training_config

        # 加载模型
        self.model = get_model(model_config)

        # 训练步数（将在setup中设置）
        self.num_training_steps: Optional[int] = None

        # 用于保存验证和测试的outputs
        self.validation_outputs: List[Dict[str, torch.Tensor]] = []
        self.test_outputs: List[Dict[str, torch.Tensor]] = []

    def set_num_training_steps(self, num_training_steps: int):
        """设置训练步数（用于学习率调度）"""
        self.num_training_steps = num_training_steps

    def forward(self, **batch):
        """前向传播（用于推理）"""
        return self.model(**batch)

    def training_step(self, batch, batch_idx):
        """训练步骤"""
        outputs = self.model(**batch)
        loss = outputs.loss
        logits = outputs.logits

        # 记录训练损失
        self.log("train_loss", loss, prog_bar=True, logger=True)

        return loss

    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        outputs = self.model(**batch)
        loss = outputs.loss
        logits = outputs.logits
        labels = batch["labels"]

        # 记录验证损失
        self.log("val_loss", loss, prog_bar=True, logger=True)

        # 保存outputs
        self.validation_outputs.append({"logits": logits, "labels": labels})

    def on_validation_epoch_end(self):
        """验证结束时计算指标"""
        all_logits = torch.cat([o["logits"] for o in self.validation_outputs])
        all_labels = torch.cat([o["labels"] for o in self.validation_outputs])

        metrics = compute_metrics(all_logits, all_labels)

        # 记录验证指标
        self.log("val_accuracy", metrics["accuracy"], prog_bar=True, logger=True)
        self.log("val_f1_macro", metrics["f1_macro"], prog_bar=False, logger=True)
        self.log("val_f1_weighted", metrics["f1_weighted"], prog_bar=False, logger=True)

        # 清空outputs
        self.validation_outputs.clear()

    def test_step(self, batch, batch_idx):
        """测试步骤"""
        outputs = self.model(**batch)
        logits = outputs.logits
        labels = batch["labels"]

        # 保存outputs
        self.test_outputs.append({"logits": logits, "labels": labels})

    def on_test_epoch_end(self):
        """测试结束时计算指标"""
        all_logits = torch.cat([o["logits"] for o in self.test_outputs])
        all_labels = torch.cat([o["labels"] for o in self.test_outputs])

        metrics = compute_metrics(all_logits, all_labels)

        # 记录测试指标
        self.log("test_accuracy", metrics["accuracy"], logger=True)
        self.log("test_f1_macro", metrics["f1_macro"], logger=True)
        self.log("test_f1_weighted", metrics["f1_weighted"], logger=True)

        # 清空outputs
        self.test_outputs.clear()

        return metrics

    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.training_config.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=self.training_config.learning_rate,
        )

        if self.num_training_steps is None:
            return optimizer

        num_warmup_steps = int(
            self.training_config.warmup_ratio * self.num_training_steps
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=self.num_training_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

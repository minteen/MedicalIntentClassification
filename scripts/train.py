# scripts/train.py
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import Config
from src.models import IntentClassifier, get_tokenizer
from src.data import KUAKEQICDataModule
from src.training import create_trainer


def main():
    # 加载配置
    config_path = project_root / "configs" / "default.yaml"
    config = Config.from_yaml(str(config_path))

    # 获取tokenizer
    tokenizer = get_tokenizer(config.model.model_name_or_path)

    # 创建DataModule
    datamodule = KUAKEQICDataModule(config.data, tokenizer)

    # 设置数据
    datamodule.setup(stage="fit")

    # 创建模型
    model = IntentClassifier(config.model, config.training)

    # 计算训练步数
    num_batches = len(datamodule.train_dataloader())
    num_training_steps = num_batches * config.training.max_epochs
    model.set_num_training_steps(num_training_steps)

    # 创建Trainer
    trainer = create_trainer(config.training, config.paths)

    # 开始训练
    trainer.fit(model, datamodule=datamodule)

    # 测试最佳模型
    trainer.test(ckpt_path="best", datamodule=datamodule)


if __name__ == "__main__":
    main()

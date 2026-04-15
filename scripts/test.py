# scripts/test.py
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import Config
from src.models import IntentClassifier, get_tokenizer
from src.data import KUAKEQICDataModule
from src.training import create_trainer


def main(checkpoint_path: str = None):
    # 加载配置
    config_path = project_root / "configs" / "default.yaml"
    config = Config.from_yaml(str(config_path))

    # 获取tokenizer
    tokenizer = get_tokenizer(config.model.model_name_or_path)

    # 创建DataModule
    datamodule = KUAKEQICDataModule(config.data, tokenizer)

    # 如果没有指定checkpoint，使用最佳模型
    if checkpoint_path is None:
        checkpoint_dir = (
            Path(config.paths.checkpoints_dir) / config.paths.experiment_name
        )
        checkpoint_path = str(checkpoint_dir / "best_model.ckpt")

    # 加载模型
    model = IntentClassifier.load_from_checkpoint(checkpoint_path)

    # 创建Trainer
    trainer = create_trainer(config.training, config.paths)

    # 测试
    trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    args = parser.parse_args()
    main(args.checkpoint)

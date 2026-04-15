# scripts/split_data.py
"""将现有数据集拆分为 train、dev、test"""
import json
import random
from pathlib import Path


def split_dataset(input_file, output_dir, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=42):
    """
    拆分数据集

    Args:
        input_file: 输入JSON文件路径
        output_dir: 输出目录
        train_ratio: 训练集比例
        dev_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
    """
    random.seed(seed)

    # 读取数据
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"原始数据总数: {len(data)}")

    # 打乱数据
    random.shuffle(data)

    # 计算各部分大小
    total = len(data)
    train_size = int(total * train_ratio)
    dev_size = int(total * dev_ratio)
    test_size = total - train_size - dev_size

    # 拆分
    train_data = data[:train_size]
    dev_data = data[train_size:train_size + dev_size]
    test_data = data[train_size + dev_size:]

    print(f"训练集: {len(train_data)}")
    print(f"验证集: {len(dev_data)}")
    print(f"测试集: {len(test_data)}")

    # 保存
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "KUAKE-QIC_train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    with open(output_dir / "KUAKE-QIC_dev.json", "w", encoding="utf-8") as f:
        json.dump(dev_data, f, ensure_ascii=False, indent=2)

    with open(output_dir / "KUAKE-QIC_test.json", "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    print(f"\n文件已保存到: {output_dir}")

    # 验证标签分布
    print("\n标签分布统计:")
    for name, dataset in [("train", train_data), ("dev", dev_data), ("test", test_data)]:
        labels = [item["label"] for item in dataset]
        from collections import Counter
        label_counts = Counter(labels)
        print(f"\n{name}:")
        for label, count in sorted(label_counts.items()):
            print(f"  {label}: {count}")


def main():
    input_file = Path("data/KUAKE-QIC/KUAKE-QIC_dev.json")
    output_dir = Path("data/KUAKE-QIC")

    print("开始拆分数据集...")
    split_dataset(input_file, output_dir)


if __name__ == "__main__":
    main()

# scripts/prepare_data.py
"""
数据准备脚本：检查本地数据集并验证数据格式
"""
import json
from pathlib import Path
from collections import Counter


def check_data_files(data_dir="data/KUAKE-QIC"):
    """检查数据文件是否存在"""
    data_dir = Path(data_dir)

    required_files = [
        "KUAKE-QIC_train.json",
        "KUAKE-QIC_dev.json",
        "KUAKE-QIC_test.json",
    ]

    print("检查数据文件...")
    missing_files = []
    for filename in required_files:
        file_path = data_dir / filename
        if file_path.exists():
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} (缺失)")
            missing_files.append(filename)

    if missing_files:
        print(f"\n缺失文件: {missing_files}")
        print("\n请运行: python scripts/split_data.py 来拆分数据集")
        return False

    return True


def validate_data_format(file_path):
    """验证数据格式"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        return False, "数据为空"

    # 检查第一条记录的格式
    first_item = data[0]
    required_fields = ["id", "query", "label"]

    for field in required_fields:
        if field not in first_item:
            return False, f"缺少字段: {field}"

    # 统计标签
    labels = [item["label"] for item in data]
    label_counts = Counter(labels)

    return True, {
        "total": len(data),
        "num_labels": len(label_counts),
        "label_counts": label_counts,
    }


def main():
    data_dir = Path("data/KUAKE-QIC")

    print("=" * 50)
    print("医疗意图分类 - 数据准备")
    print("=" * 50)

    # 检查数据文件
    if not check_data_files(data_dir):
        return

    print("\n验证数据格式...")
    all_valid = True
    all_labels = set()

    for filename in [
        "KUAKE-QIC_train.json",
        "KUAKE-QIC_dev.json",
        "KUAKE-QIC_test.json",
    ]:
        file_path = data_dir / filename
        is_valid, result = validate_data_format(file_path)

        if is_valid:
            print(f"\n{filename}:")
            print(f"  总样本数: {result['total']}")
            print(f"  标签类别: {result['num_labels']}")
            all_labels.update(result['label_counts'].keys())
        else:
            print(f"\n{filename}: 格式错误 - {result}")
            all_valid = False

    if all_valid:
        print("\n" + "=" * 50)
        print("✓ 数据准备完成！")
        print(f"\n所有标签类别 ({len(all_labels)} 个):")
        for i, label in enumerate(sorted(all_labels), 1):
            print(f"  {i}. {label}")
        print("\n现在可以运行: python scripts/train.py 开始训练")
        print("=" * 50)


if __name__ == "__main__":
    main()

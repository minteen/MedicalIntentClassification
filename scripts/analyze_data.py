# scripts/analyze_data.py
"""分析数据集的标签分布"""
import json
from pathlib import Path
from collections import Counter


def analyze_file(file_path):
    print(f"分析文件: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    labels = [item["label"] for item in data]
    label_counts = Counter(labels)

    print(f"总样本数: {len(data)}")
    print(f"标签类别数: {len(label_counts)}")
    print("\n标签分布:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    return sorted(label_counts.keys())


def main():
    data_dir = Path("data/KUAKE-QIC")

    # 检查所有数据文件
    all_labels = set()

    for filename in ["KUAKE-QIC_train.json", "KUAKE-QIC_dev.json", "KUAKE-QIC_test.json"]:
        file_path = data_dir / filename
        if file_path.exists():
            labels = analyze_file(file_path)
            all_labels.update(labels)
            print()

    print(f"\n所有标签类别 ({len(all_labels)} 个):")
    for i, label in enumerate(sorted(all_labels), 1):
        print(f"  {i}. {label}")


if __name__ == "__main__":
    main()

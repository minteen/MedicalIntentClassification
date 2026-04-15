# 医疗意图分类项目

使用PyTorch Lightning和医疗预训练模型在KUAKE-QIC数据集上进行医疗查询意图分类。

## 环境准备

```bash
pip install -r requirements.txt
```

## 数据准备

### 步骤一：数据拆分

如果已有数据集文件（如 `KUAKE-QIC_dev.json`），使用拆分脚本将其拆分为训练集、验证集和测试集：

```bash
python scripts/split_data.py
```

### 步骤二：验证数据

使用数据准备脚本检查和验证数据格式：

```bash
python scripts/prepare_data.py
```

### 数据格式

数据文件应位于 `data/KUAKE-QIC/` 目录下：

```
data/
└── KUAKE-QIC/
    ├── KUAKE-QIC_train.json
    ├── KUAKE-QIC_dev.json
    └── KUAKE-QIC_test.json
```

JSON数据格式：
```json
[
  {"id": "s1", "query": "医疗查询文本", "label": "意图类别"},
  ...
]
```

## 训练

```bash
python scripts/train.py
```

训练配置可在 `configs/default.yaml` 中修改。

## 测试

```bash
python scripts/test.py
```

或者指定checkpoint：

```bash
python scripts/test.py --checkpoint path/to/checkpoint.ckpt
```

## TensorBoard

```bash
tensorboard --logdir logs/
```

## 预训练模型

支持的医疗预训练模型：
- `medicalai/ClinicalBERT` (默认)
- `trueto/medbert-chinese-base`
- `hfl/chinese-bert-wwm`

在 `configs/default.yaml` 中修改 `model.model_name_or_path` 即可切换。

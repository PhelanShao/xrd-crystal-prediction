# 快速开始指南

## 1. 环境配置

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

## 2. 数据准备

### 从CIF文件提取成分
```bash
python utils/extract_composition_from_cif.py \
  --data-dir /path/to/cif/files \
  --output-dir ./processed_data
```

### 数据格式示例
查看 `data/example/` 目录中的示例文件：
- `composition.json`: 化学成分信息
- `A-1000.xy`, `A-1001.xy`, `A-1002.xy`: PXRD图谱文件

## 3. 模型训练

```bash
python training/train_v2.py \
  --train-comp competition_format_v2/train/composition.json \
  --train-pxrd competition_format/train/pattern \
  --train-cif competition_format/train/ground_truth.csv \
  --val-comp competition_format_v2/val/composition.json \
  --val-pxrd competition_format/val/pattern \
  --val-cif competition_format/val/ground_truth.csv \
  --output-dir ./checkpoints \
  --batch-size 16 \
  --epochs 100
```

## 4. 模型推理

### 单个样本预测
```bash
python inference/predict_v2.py \
  --checkpoint ./checkpoints/best_model.pt \
  --composition data/example/composition.json \
  --pxrd-dir data/example \
  --sample-ids A-1000 \
  --output predictions.csv
```

### 批量预测
```bash
python inference/predict_v2.py \
  --checkpoint ./checkpoints/best_model.pt \
  --composition test_data/composition.json \
  --pxrd-dir test_data/pattern \
  --output test_predictions.csv
```

## 5. 常见问题

### CUDA内存不足
减小batch size或使用CPU：
```bash
python training/train_v2.py --batch-size 8 --device cpu
```

### 数据格式错误
确保：
1. PXRD文件为两列格式（角度 强度）
2. composition.json包含所有样本ID
3. 样本ID在各文件中保持一致
# XRD Crystal Structure Prediction

基于粉末X射线衍射(PXRD)数据和化学成分预测晶体结构的深度学习模型。

## 项目简介

本项目使用Transformer架构(CrysformerV2)从PXRD图谱和化学成分信息预测晶体结构，包括：
- 晶格参数 (a, b, c, α, β, γ)
- 原子位置坐标
- 空间群

## 特性

- **已知原子类型输入**: 原子类型和数量作为输入，而非预测目标
- **晶格对称性约束**: 支持立方、四方、正交等晶系的对称性约束
- **离散角度预测**: 角度预测为离散值 (30°, 60°, 90°, 120°, 150°)
- **氧化态感知**: 考虑原子的氧化态信息
- **最小原子距离约束**: 确保预测的原子位置物理合理

## 目录结构

```
xrd_crystal_prediction/
├── models/
│   ├── crysformer_v2.py          # 主模型架构
│   ├── crystal_loss_v2.py        # 损失函数
│   └── competition_dataset_v2.py # 数据集类
├── training/
│   └── train_v2.py               # 训练脚本
├── inference/
│   └── predict_v2.py             # 推理脚本
├── utils/
│   ├── extract_composition_from_cif.py    # CIF文件解析
│   └── extract_oxidation_states_advanced.py # 氧化态提取
├── configs/
│   └── default_config.yaml       # 默认配置
└── data/
    └── example/                  # 示例数据
```

## 安装

### 环境要求

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.0+ (用于GPU训练)

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/yourusername/xrd-crystal-prediction.git
cd xrd-crystal-prediction

# 安装依赖
pip install -r requirements.txt
```

## 数据格式

### 输入数据

1. **composition.json**: 化学成分文件
```json
{
  "sample_001": {
    "composition": [
      "Ca2 Si O4",
      "Ca2 Si O4"
    ]
  }
}
```

2. **PXRD文件**: .xy格式，包含2θ角度和强度
```
10.0 100.5
10.1 98.2
10.2 95.8
...
```

### 输出格式

CIF格式的晶体结构文件，包含：
- 晶格参数
- 空间群
- 原子位置

## 使用方法

### 训练模型

```bash
python training/train_v2.py \
  --data-dir /path/to/training/data \
  --output-dir ./checkpoints \
  --batch-size 16 \
  --epochs 100 \
  --lr 1e-4
```

### 推理预测

```bash
python inference/predict_v2.py \
  --checkpoint ./checkpoints/best_model.pt \
  --composition /path/to/composition.json \
  --pxrd-dir /path/to/pxrd/files \
  --output predictions.csv
```

### 数据预处理

从CIF文件提取化学成分：
```bash
python utils/extract_composition_from_cif.py \
  --data-dir /path/to/cif/data \
  --output-dir ./processed_data
```

## 模型架构

CrysformerV2使用以下架构：
- **PXRD编码器**: 1D CNN提取PXRD特征
- **原子嵌入**: 可学习的原子类型和氧化态嵌入
- **Transformer编码器**: 多头自注意力机制
- **晶格预测器**: 带对称性约束的晶格参数预测
- **位置预测器**: 原子位置坐标预测

## 性能指标

- 晶格长度MAE: ~2.3 Å
- 角度MAE: ~12.6°
- 位置RMSE: ~0.50

## 引用

如果您使用本项目，请引用：
```bibtex
@software{xrd_crystal_prediction,
  title={XRD Crystal Structure Prediction},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/xrd-crystal-prediction}
}
```

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！
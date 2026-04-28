# EuroSAT 土地覆盖分类 - 三层神经网络 (MLP)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)

基于 NumPy 自主实现的三层神经网络分类器，用于 EuroSAT 遥感图像土地覆盖分类。**不使用 PyTorch/TensorFlow/JAX 等深度学习框架**，完全自主实现自动微分与反向传播。

## 📦 环境依赖

### 必需依赖

```
Python >= 3.8
NumPy >= 1.20
Pillow >= 8.0
```

### 可选依赖（用于可视化）

```
Matplotlib >= 3.4
```

### 安装依赖

```bash
pip install -r requirements.txt
```

## 📁 项目结构

```
hw1/
├── data_loader.py           # 数据加载与预处理模块
├── model.py                 # 模型定义（MLP、激活函数、损失函数）
├── trainer.py               # 训练循环（SGD、学习率调度器）
├── evaluator.py             # 测试评估（混淆矩阵、分类报告）
├── hyperparameter_search.py # 超参数搜索（网格搜索、随机搜索）
├── train.py                 # 主训练脚本
├── visualize.py             # 可视化脚本
├── requirements.txt         # 依赖列表
├── README.md                # 本文件
├── EuroSAT_RGB/             # 数据集目录
│   ├── AnnualCrop/
│   ├── Forest/
│   ├── HerbaceousVegetation/
│   ├── Highway/
│   ├── Industrial/
│   ├── Pasture/
│   ├── PermanentCrop/
│   ├── Residential/
│   ├── River/
│   └── SeaLake/
└── outputs/                 # 输出目录（训练后生成）
    ├── training_history.png
    ├── training_history.json
    ├── confusion_matrix.png
    ├── first_layer_weights.png
    └── misclassified_examples.png
```

## 🚀 快速开始

### 1. 准备数据集

下载 EuroSAT 数据集并解压到 `EuroSAT_RGB` 文件夹，确保包含 10 个类别的子文件夹：

```
EuroSAT_RGB/
├── AnnualCrop/
├── Forest/
├── HerbaceousVegetation/
├── Highway/
├── Industrial/
├── Pasture/
├── PermanentCrop/
├── Residential/
├── River/
└── SeaLake/
```

### 2. 运行训练

```bash
python train.py
```

训练完成后：
- 模型权重保存在 `best_model.npy`
  下载链接https://drive.google.com/file/d/163hJueJuR72__R0V4DFZSgb4ReJlEd0e/view?usp=sharing
- 训练历史和可视化结果保存在 `outputs/` 目录

### 3. 生成可视化图表

```bash
python visualize.py
```

### 4. 加载训练好的模型进行测试

```bash
python -c "
from model import MLP
from evaluator import evaluate_model
from data_loader import EuroSATDataLoader
import numpy as np

# 加载数据
loader = EuroSATDataLoader('EuroSAT_RGB', image_size=64)
images, labels = loader.load_dataset()
splits = loader.train_test_split(images, labels)
X_test, y_test = splits['test']

# 加载模型
params = np.load('best_model.npy', allow_pickle=True).item()
model = MLP(input_dim=12288, hidden_dims=[256, 128], output_dim=10)
model.set_params(params)

# 评估
evaluate_model(model, X_test, y_test, loader.CLASS_NAMES)
"
```

## 📊 实验结果

### 主要指标

| 指标 | 数值 |
|------|------|
| **最佳验证准确率** | **65.33%** |
| **测试集准确率** | **63.80%** |
| 训练轮数 | 100 |
| 训练时间 | ~30 分钟 |

### 各类别分类性能

| 类别 | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| Forest (森林) | 0.88 | 0.87 | 0.87 |
| SeaLake (海洋/湖泊) | 0.88 | 0.83 | 0.85 |
| Industrial (工业区) | 0.82 | 0.77 | 0.79 |
| Pasture (牧场) | 0.63 | 0.73 | 0.68 |
| River (河流) | 0.69 | 0.57 | 0.63 |
| AnnualCrop (年度作物) | 0.66 | 0.55 | 0.60 |
| Residential (住宅区) | 0.58 | 0.56 | 0.57 |
| HerbaceousVegetation | 0.49 | 0.59 | 0.54 |
| PermanentCrop (永久作物) | 0.43 | 0.51 | 0.47 |
| Highway (高速公路) | 0.37 | 0.38 | 0.37 |

## ⚙️ 超参数配置

默认配置（可在 `train.py` 中修改）：

```python
CONFIG = {
    'image_size': 64,              # 图像尺寸
    'hidden_dims': [256, 128],     # 隐藏层维度
    'activation': 'relu',          # 激活函数
    'epochs': 100,                 # 训练轮数
    'batch_size': 64,              # Batch 大小
    'learning_rate': 0.01,         # 初始学习率
    'momentum': 0.9,               # SGD 动量
    'weight_decay': 1e-4,          # L2 正则化系数
    'lr_decay_type': 'step',       # 学习率衰减类型
    'lr_decay_epochs': 30,         # 衰减周期
    'lr_decay_rate': 0.5,          # 衰减率
    'seed': 42                     # 随机种子
}
```

## 📝 模块 API

### data_loader.py

```python
from data_loader import EuroSATDataLoader

loader = EuroSATDataLoader('EuroSAT_RGB', image_size=64)
images, labels = loader.load_dataset()
splits = loader.train_test_split(images, labels, train_ratio=0.7, val_ratio=0.15)
```

### model.py

```python
from model import MLP, softmax, cross_entropy_loss

model = MLP(
    input_dim=12288,
    hidden_dims=[256, 128],
    output_dim=10,
    activation='relu'  # 支持 'relu', 'sigmoid', 'tanh'
)

# 前向传播
logits = model.forward(X)
probs = softmax(logits)

# 计算损失
loss = cross_entropy_loss(probs, y)

# 反向传播
model.backward(y, probs)
```

### trainer.py

```python
from trainer import Trainer, SGD, LearningRateScheduler

optimizer = SGD(lr=0.01, momentum=0.9, weight_decay=1e-4)
lr_scheduler = LearningRateScheduler(initial_lr=0.01, decay_epochs=30)
trainer = Trainer(model, optimizer, lr_scheduler)

history = trainer.train(
    X_train, y_train,
    X_val, y_val,
    epochs=100,
    batch_size=64
)
```

### evaluator.py

```python
from evaluator import evaluate_model, compute_confusion_matrix

# 完整评估
results = evaluate_model(model, X_test, y_test, class_names)

# 混淆矩阵
cm = compute_confusion_matrix(y_true, y_pred, num_classes=10)
```

## 🔍 超参数搜索

```python
from hyperparameter_search import grid_search, random_search

# 网格搜索
param_grid = {
    'hidden_dims': [[128, 64], [256, 128]],
    'learning_rate': [0.01, 0.001],
    'weight_decay': [0, 1e-4],
    'activation': ['relu', 'tanh']
}

best_params, best_score = grid_search(
    X_train, y_train, X_val, y_val,
    input_dim=12288,
    output_dim=10,
    param_grid=param_grid,
    epochs=50
)
```

## 📄 许可证

本项目仅供学习交流使用。

## 🙏 致谢

- EuroSAT 数据集：[EuroSAT Dataset](https://github.com/phelber/eurosat)
- 课程作业要求

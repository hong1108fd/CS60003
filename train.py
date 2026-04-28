"""
主训练脚本
整合所有模块，完成完整的训练、评估和可视化流程
"""

import numpy as np
import os
import json
from datetime import datetime

# 导入自定义模块
from data_loader import EuroSATDataLoader, get_data_stats
from model import MLP, softmax
from trainer import Trainer, SGD, LearningRateScheduler
from evaluator import (
    evaluate_model,
    compute_confusion_matrix,
    compute_classification_metrics,
    print_classification_report,
    print_confusion_matrix,
    find_misclassified_examples,
    visualize_weight_as_image
)
from hyperparameter_search import HyperparameterSearch


# ============== 可视化函数 ==============

def plot_training_history(history: dict, save_path: str = 'training_history.png'):
    """
    绘制训练历史曲线（Loss 和 Accuracy）

    Args:
        history: 训练历史字典
        save_path: 保存路径
    """
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss 曲线
        axes[0].plot(history['train_loss'], 'b-', label='Train Loss')
        axes[0].plot(history['val_loss'], 'r-', label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy 曲线
        axes[1].plot(history['train_acc'], 'b-', label='Train Acc')
        axes[1].plot(history['val_acc'], 'r-', label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Learning Rate 曲线
        axes[2].plot(history['learning_rates'], 'g-')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史图已保存到 {save_path}")
        plt.close()

    except ImportError:
        print("警告：matplotlib 未安装，跳过可视化")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    save_path: str = 'confusion_matrix.png'
):
    """
    绘制混淆矩阵热力图

    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存路径
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(12, 10))

        # 归一化混淆矩阵（按行）
        cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm_normalized = np.nan_to_num(cm_normalized)  # 处理除零

        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Normalized'}
        )

        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix (Normalized)')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵图已保存到 {save_path}")
        plt.close()

    except ImportError:
        print("警告：matplotlib 或 seaborn 未安装，跳过可视化")


def plot_weight_visualization(
    model: MLP,
    image_shape: tuple,
    save_path: str = 'first_layer_weights.png',
    num_filters: int = 16
):
    """
    可视化第一层隐藏层权重

    Args:
        model: 训练好的模型
        image_shape: 原始图像形状 (H, W, C)
        save_path: 保存路径
        num_filters: 可视化的滤波器数量
    """
    try:
        import matplotlib.pyplot as plt

        weight_grid = visualize_weight_as_image(
            model, image_shape, layer_idx=0, num_filters=num_filters
        )

        if weight_grid is None:
            return

        plt.figure(figsize=(12, 12))
        plt.imshow(weight_grid, cmap='gray')
        plt.title(f'First Layer Weights Visualization ({num_filters} filters)')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"权重可视化图已保存到 {save_path}")
        plt.close()

    except ImportError:
        print("警告：matplotlib 未安装，跳过可视化")


def plot_misclassified_examples(
    model: MLP,
    X_test: np.ndarray,
    y_test: np.ndarray,
    image_shape: tuple,
    class_names: list,
    save_path: str = 'misclassified_examples.png',
    num_examples: int = 12
):
    """
    可视化分类错误的样本

    Args:
        model: 模型
        X_test: 测试图像（展平前）
        y_test: 真实标签
        image_shape: 图像形状
        class_names: 类别名称
        save_path: 保存路径
        num_examples: 示例数量
    """
    try:
        import matplotlib.pyplot as plt

        # 找出错误样本
        misclassified = find_misclassified_examples(model, X_test, y_test, num_examples)

        if len(misclassified['indices']) == 0:
            print("没有找到分类错误的样本！")
            return

        # 计算网格大小
        n = len(misclassified['indices'])
        cols = 4
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = axes.flatten() if n > 1 else [axes]

        for i, idx in enumerate(misclassified['indices']):
            # 重塑图像
            img = X_test[idx].reshape(image_shape)

            true_label = misclassified['true_labels'][i]
            pred_label = misclassified['predictions'][i]

            axes[i].imshow(img)
            axes[i].set_title(f"True: {class_names[true_label]}\nPred: {class_names[pred_label]}",
                            fontsize=10)
            axes[i].axis('off')

        # 隐藏多余的子图
        for i in range(n, len(axes)):
            axes[i].axis('off')

        plt.suptitle('Misclassified Examples', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"错误样本图已保存到 {save_path}")
        plt.close()

    except ImportError:
        print("警告：matplotlib 未安装，跳过可视化")


# ============== 主训练流程 ==============

def main():
    """主训练流程"""

    print("=" * 70)
    print("EuroSAT 土地覆盖分类 - 三层神经网络 (MLP)")
    print("=" * 70)

    # 配置参数
    CONFIG = {
        # 数据参数
        'data_root': 'EuroSAT_RGB',
        'image_size': 64,

        # 模型参数
        'hidden_dims': [256, 128],  # 两个隐藏层
        'activation': 'relu',

        # 训练参数
        'epochs': 100,
        'batch_size': 64,
        'learning_rate': 0.01,
        'momentum': 0.9,
        'weight_decay': 1e-4,

        # 学习率衰减
        'lr_decay_type': 'step',
        'lr_decay_epochs': 30,
        'lr_decay_rate': 0.5,

        # 其他
        'seed': 42,
        'checkpoint_path': 'best_model.npy',
        'output_dir': 'outputs'
    }

    # 创建输出目录
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # 设置随机种子
    np.random.seed(CONFIG['seed'])

    print(f"\n配置参数:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")

    # ============ 1. 数据加载与预处理 ============
    print("\n" + "=" * 70)
    print("步骤 1: 数据加载与预处理")
    print("=" * 70)

    loader = EuroSATDataLoader(CONFIG['data_root'], CONFIG['image_size'])
    images, labels = loader.load_dataset()

    print(f"数据集总量：{len(images)} 张图像")
    print(f"输入维度：{images.shape[1]} (图像尺寸：{CONFIG['image_size']}x{CONFIG['image_size']}x3)")

    # 数据划分
    data_splits = loader.train_test_split(
        images, labels,
        train_ratio=0.7,
        val_ratio=0.15,
        seed=CONFIG['seed']
    )

    X_train, y_train = data_splits['train']
    X_val, y_val = data_splits['val']
    X_test, y_test = data_splits['test']

    print(f"训练集：{len(y_train)} 张")
    print(f"验证集：{len(y_val)} 张")
    print(f"测试集：{len(y_test)} 张")

    # ============ 2. 模型定义 ============
    print("\n" + "=" * 70)
    print("步骤 2: 模型定义")
    print("=" * 70)

    input_dim = images.shape[1]
    output_dim = len(loader.CLASS_NAMES)

    model = MLP(
        input_dim=input_dim,
        hidden_dims=CONFIG['hidden_dims'],
        output_dim=output_dim,
        activation=CONFIG['activation'],
        seed=CONFIG['seed']
    )

    print(f"模型结构:")
    print(f"  输入层：{input_dim} 维")
    print(f"  隐藏层 1: {CONFIG['hidden_dims'][0]} 神经元")
    print(f"  隐藏层 2: {CONFIG['hidden_dims'][1]} 神经元")
    print(f"  输出层：{output_dim} 类")
    print(f"  激活函数：{CONFIG['activation']}")

    # ============ 3. 训练设置 ============
    print("\n" + "=" * 70)
    print("步骤 3: 训练设置")
    print("=" * 70)

    optimizer = SGD(
        lr=CONFIG['learning_rate'],
        momentum=CONFIG['momentum'],
        weight_decay=CONFIG['weight_decay']
    )

    lr_scheduler = LearningRateScheduler(
        initial_lr=CONFIG['learning_rate'],
        decay_type=CONFIG['lr_decay_type'],
        decay_rate=CONFIG['lr_decay_rate'],
        decay_epochs=CONFIG['lr_decay_epochs']
    )

    trainer = Trainer(
        model, optimizer, lr_scheduler,
        checkpoint_path=CONFIG['checkpoint_path']
    )

    # ============ 4. 模型训练 ============
    print("\n" + "=" * 70)
    print("步骤 4: 模型训练")
    print("=" * 70)

    start_time = datetime.now()

    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        verbose=True
    )

    end_time = datetime.now()
    training_time = end_time - start_time

    print(f"\n训练完成！耗时：{training_time}")
    print(f"最佳验证准确率：{trainer.best_val_acc:.4f}")

    # 保存最优模型
    trainer.save_best_model()

    # ============ 5. 保存训练历史 ============
    print("\n" + "=" * 70)
    print("步骤 5: 保存训练历史")
    print("=" * 70)

    # 保存历史为 JSON
    history_json = {
        'train_loss': [float(x) for x in history['train_loss']],
        'val_loss': [float(x) for x in history['val_loss']],
        'train_acc': [float(x) for x in history['train_acc']],
        'val_acc': [float(x) for x in history['val_acc']],
        'learning_rates': [float(x) for x in history['learning_rates']]
    }

    history_path = os.path.join(CONFIG['output_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history_json, f, indent=2)
    print(f"训练历史已保存到 {history_path}")

    # ============ 6. 模型评估 ============
    print("\n" + "=" * 70)
    print("步骤 6: 模型评估")
    print("=" * 70)

    eval_results = evaluate_model(
        model,
        X_test, y_test,
        loader.CLASS_NAMES,
        model_path=CONFIG['checkpoint_path']
    )

    # ============ 7. 可视化 ============
    print("\n" + "=" * 70)
    print("步骤 7: 可视化")
    print("=" * 70)

    # 绘制训练历史
    plot_training_history(
        history,
        save_path=os.path.join(CONFIG['output_dir'], 'training_history.png')
    )

    # 绘制混淆矩阵
    plot_confusion_matrix(
        eval_results['confusion_matrix'],
        loader.CLASS_NAMES,
        save_path=os.path.join(CONFIG['output_dir'], 'confusion_matrix.png')
    )

    # 可视化第一层权重
    image_shape = (CONFIG['image_size'], CONFIG['image_size'], 3)
    plot_weight_visualization(
        model,
        image_shape,
        save_path=os.path.join(CONFIG['output_dir'], 'first_layer_weights.png'),
        num_filters=16
    )

    # 可视化错误样本
    plot_misclassified_examples(
        model,
        X_test, y_test,
        image_shape,
        loader.CLASS_NAMES,
        save_path=os.path.join(CONFIG['output_dir'], 'misclassified_examples.png'),
        num_examples=12
    )

    # ============ 8. 错误分析 ============
    print("\n" + "=" * 70)
    print("步骤 8: 错误分析")
    print("=" * 70)

    misclassified = eval_results['misclassified']
    if len(misclassified['indices']) > 0:
        print(f"\n找到 {len(misclassified['indices'])} 个分类错误的样本")
        print("\n错误样本分析:")
        for i, idx in enumerate(misclassified['indices'][:5]):
            true_label = misclassified['true_labels'][i]
            pred_label = misclassified['predictions'][i]
            print(f"  样本 {idx}: 真实={loader.CLASS_NAMES[true_label]}, "
                  f"预测={loader.CLASS_NAMES[pred_label]}")

    print("\n" + "=" * 70)
    print("训练和评估全部完成！")
    print(f"结果已保存到 {CONFIG['output_dir']} 目录")
    print("=" * 70)

    return {
        'model': model,
        'history': history,
        'eval_results': eval_results,
        'config': CONFIG
    }


if __name__ == "__main__":
    main()

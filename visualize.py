"""
可视化脚本
独立于训练脚本，用于生成各种可视化图表
"""

import numpy as np
import os
import json

# 尝试导入绘图库
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告：matplotlib 未安装，将尝试使用其他方法")

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


def plot_training_history_from_json(
    history_path: str = 'outputs/training_history.json',
    save_path: str = 'outputs/training_history.png'
):
    """
    从 JSON 文件加载训练历史并绘图
    """
    if not HAS_MATPLOTLIB:
        print("无法绘制图表：需要 matplotlib")
        return

    # 加载历史
    with open(history_path, 'r') as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss 曲线
    axes[0].plot(history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Accuracy 曲线
    axes[1].plot(history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    axes[1].plot(history['val_acc'], 'r-', label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # Learning Rate 曲线
    axes[2].plot(history['learning_rates'], 'g-', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Learning Rate', fontsize=12)
    axes[2].set_title('Learning Rate Schedule', fontsize=14)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练历史图已保存到 {save_path}")
    plt.close()


def plot_confusion_matrix_from_file(
    cm_data: np.ndarray,
    class_names: list,
    save_path: str = 'outputs/confusion_matrix.png'
):
    """
    绘制混淆矩阵
    """
    if not HAS_MATPLOTLIB:
        print("无法绘制图表：需要 matplotlib")
        return

    plt.figure(figsize=(12, 10))

    # 归一化
    cm_normalized = cm_data.astype('float') / cm_data.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized)

    if HAS_SEABORN:
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Normalized'}
        )
    else:
        plt.imshow(cm_normalized, cmap='Blues')
        for i in range(cm_normalized.shape[0]):
            for j in range(cm_normalized.shape[1]):
                plt.text(j, i, f'{cm_normalized[i, j]:.2f}', ha='center', va='center')

    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix (Normalized)', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"混淆矩阵图已保存到 {save_path}")
    plt.close()


def visualize_weights(
    model_path: str,
    image_shape: tuple,
    save_path: str = 'outputs/weights_visualization.png',
    num_filters: int = 16
):
    """
    可视化第一层权重
    """
    if not HAS_MATPLOTLIB:
        print("无法绘制图表：需要 matplotlib")
        return

    # 加载模型参数
    params = np.load(model_path, allow_pickle=True).item()
    W1 = params['layer_0']['W']  # 第一层权重

    input_dim = np.prod(image_shape)
    hidden_dim = W1.shape[1]

    # 选择要可视化的滤波器
    num_to_show = min(num_filters, hidden_dim)
    grid_size = int(np.ceil(np.sqrt(num_to_show)))

    h, w, c = image_shape
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(4 * grid_size, 4 * grid_size))

    if grid_size == 1:
        axes = np.array([[axes]])
    elif grid_size == 2:
        axes = axes.reshape(2, 2)

    for i in range(num_to_show):
        filter_weights = W1[:, i].reshape(h, w, c)

        # 转换为灰度
        gray = 0.299 * filter_weights[:, :, 0] + \
               0.587 * filter_weights[:, :, 1] + \
               0.114 * filter_weights[:, :, 2]

        # 归一化
        gray_min = gray.min()
        gray_max = gray.max()
        if gray_max - gray_min > 1e-10:
            gray = (gray - gray_min) / (gray_max - gray_min)

        row = i // grid_size
        col = i % grid_size
        axes[row, col].imshow(gray, cmap='gray')
        axes[row, col].set_title(f'Filter {i + 1}')
        axes[row, col].axis('off')

    # 隐藏多余的子图
    for i in range(num_to_show, grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        axes[row, col].axis('off')

    plt.suptitle('First Layer Weights Visualization', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"权重可视化图已保存到 {save_path}")
    plt.close()


def generate_report_data(
    history_path: str = 'outputs/training_history.json',
    model_path: str = 'outputs/best_model.npy',
    output_dir: str = 'outputs'
):
    """
    生成报告所需的数据
    """
    # 加载历史
    with open(history_path, 'r') as f:
        history = json.load(f)

    # 找出最佳 epoch
    best_val_acc = max(history['val_acc'])
    best_epoch = history['val_acc'].index(best_val_acc) + 1
    best_val_loss = history['val_loss'][best_epoch - 1]

    # 最终结果
    final_train_acc = history['train_acc'][-1]
    final_val_acc = history['val_acc'][-1]

    report_data = {
        'best_val_accuracy': best_val_acc,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'final_train_accuracy': final_train_acc,
        'final_val_accuracy': final_val_acc,
        'total_epochs': len(history['train_loss'])
    }

    print("\n" + "=" * 50)
    print("训练报告摘要")
    print("=" * 50)
    print(f"总训练轮数：{report_data['total_epochs']}")
    print(f"最佳验证准确率：{best_val_acc:.4f} (Epoch {best_epoch})")
    print(f"最佳验证损失：{best_val_loss:.4f}")
    print(f"最终训练准确率：{final_train_acc:.4f}")
    print(f"最终验证准确率：{final_val_acc:.4f}")
    print("=" * 50)

    return report_data


if __name__ == "__main__":
    # 如果已经有训练结果，生成可视化
    if os.path.exists('outputs/training_history.json'):
        print("生成训练历史图...")
        plot_training_history_from_json()

        print("\n生成报告数据...")
        generate_report_data()
    else:
        print("未找到训练历史文件，请先运行 train.py")

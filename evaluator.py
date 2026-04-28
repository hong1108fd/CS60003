"""
测试评估模块
实现模型评估、混淆矩阵计算和错误分析
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import os

from model import MLP, softmax, cross_entropy_loss


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """
    计算混淆矩阵

    Args:
        y_true: 真实标签 (N,)
        y_pred: 预测标签 (N,)
        num_classes: 类别数

    Returns:
        混淆矩阵 (num_classes, num_classes)
        行表示真实类别，列表示预测类别
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[true_label, pred_label] += 1
    return cm


def compute_classification_metrics(confusion_matrix: np.ndarray) -> Dict:
    """
    从混淆矩阵计算分类指标

    Args:
        confusion_matrix: 混淆矩阵

    Returns:
        包含 precision, recall, f1-score 的字典
    """
    # True Positive, False Positive, False Negative
    TP = np.diag(confusion_matrix)
    FP = np.sum(confusion_matrix, axis=0) - TP
    FN = np.sum(confusion_matrix, axis=1) - TP

    # 防止除零
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    # 宏观平均
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    # 加权平均
    support = np.sum(confusion_matrix, axis=1)
    weighted_precision = np.sum(precision * support) / np.sum(support)
    weighted_recall = np.sum(recall * support) / np.sum(support)
    weighted_f1 = np.sum(f1 * support) / np.sum(support)

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1
    }


def print_classification_report(
    metrics: Dict,
    class_names: List[str],
    confusion_matrix: np.ndarray
):
    """
    打印分类报告

    Args:
        metrics: 分类指标字典
        class_names: 类别名称列表
        confusion_matrix: 混淆矩阵
    """
    print("\n" + "=" * 70)
    print("分类报告")
    print("=" * 70)

    print(f"\n{'类别':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-" * 70)

    for i, name in enumerate(class_names):
        print(f"{name:<20} {metrics['precision'][i]:>10.4f} {metrics['recall'][i]:>10.4f} "
              f"{metrics['f1'][i]:>10.4f} {np.sum(confusion_matrix[i]):>10}")

    print("-" * 70)
    print(f"{'Macro Avg':<20} {metrics['macro_precision']:>10.4f} {metrics['macro_recall']:>10.4f} "
          f"{metrics['macro_f1']:>10.4f}")
    print(f"{'Weighted Avg':<20} {metrics['weighted_precision']:>10.4f} {metrics['weighted_recall']:>10.4f} "
          f"{metrics['weighted_f1']:>10.4f}")
    print("=" * 70)


def print_confusion_matrix(cm: np.ndarray, class_names: List[str]):
    """
    打印混淆矩阵

    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
    """
    print("\n混淆矩阵:")
    print("真实\\预测  ", end="")
    for name in class_names[:10]:  # 只显示前 10 个类别名称（为了格式整齐）
        print(f"{name[:8]:>8}", end=" ")
    print()

    for i, row in enumerate(cm):
        print(f"{class_names[i][:8]:<10}", end="")
        for val in row:
            print(f"{val:>8}", end=" ")
        print()


def find_misclassified_examples(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    num_examples: int = 5
) -> Dict:
    """
    找出分类错误的样本

    Args:
        model: 模型
        X: 数据
        y: 真实标签
        num_examples: 需要的错误样本数

    Returns:
        错误样本字典
    """
    y_pred = model.predict(X)
    misclassified_indices = np.where(y_pred != y)[0]

    if len(misclassified_indices) == 0:
        return {'indices': [], 'predictions': [], 'true_labels': []}

    # 随机选择一些错误样本
    if len(misclassified_indices) > num_examples:
        selected_indices = np.random.choice(misclassified_indices, num_examples, replace=False)
    else:
        selected_indices = misclassified_indices

    return {
        'indices': selected_indices,
        'predictions': y_pred[selected_indices],
        'true_labels': y[selected_indices],
        'images': X[selected_indices]
    }


def evaluate_model(
    model: MLP,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    model_path: Optional[str] = None
) -> Dict:
    """
    完整评估模型

    Args:
        model: 模型
        X_test: 测试数据
        y_test: 测试标签
        class_names: 类别名称列表
        model_path: 模型权重路径（可选）

    Returns:
        评估结果字典
    """
    # 加载模型权重（如果提供路径）
    if model_path is not None and os.path.exists(model_path):
        params = np.load(model_path, allow_pickle=True).item()
        model.set_params(params)
        print(f"已从 {model_path} 加载模型权重")

    # 预测
    y_pred = model.predict(X_test)

    # 计算准确率
    accuracy = np.mean(y_pred == y_test)
    print(f"\n测试集准确率：{accuracy:.4f} ({np.sum(y_pred == y_test)}/{len(y_test)})")

    # 计算混淆矩阵
    cm = compute_confusion_matrix(y_test, y_pred, len(class_names))

    # 计算分类指标
    metrics = compute_classification_metrics(cm)

    # 打印报告
    print_classification_report(metrics, class_names, cm)
    print_confusion_matrix(cm, class_names)

    # 找出错误样本
    misclassified = find_misclassified_examples(model, X_test, y_test, num_examples=10)

    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'metrics': metrics,
        'misclassified': misclassified,
        'predictions': y_pred
    }


def visualize_weight_as_image(
    model: MLP,
    image_shape: Tuple[int, int, int],
    layer_idx: int = 0,
    num_filters: int = 16,
    class_names: List[str] = None
) -> np.ndarray:
    """
    将第一层隐藏层权重恢复成图像尺寸进行可视化

    Args:
        model: 模型
        image_shape: 原始图像形状 (H, W, C)
        layer_idx: 层索引
        num_filters: 要可视化的滤波器数量
        class_names: 类别名称（用于尝试按类别可视化）

    Returns:
        权重图像网格
    """
    # 获取第一层权重
    W = model.layers[layer_idx].W  # (input_dim, hidden_dim)

    # 输入维度应该等于 image_shape 展平
    input_dim = np.prod(image_shape)

    if W.shape[0] != input_dim:
        print(f"警告：权重输入维度 {W.shape[0]} 与图像维度 {input_dim} 不匹配")
        return None

    # 重塑权重为图像形状
    # W: (H*W*C, hidden_dim) -> (H, W, C, hidden_dim)
    hidden_dim = W.shape[1]

    # 选择要可视化的滤波器
    num_to_show = min(num_filters, hidden_dim)

    # 创建图像网格
    h, w, c = image_shape
    grid_size = int(np.ceil(np.sqrt(num_to_show)))

    weight_images = np.zeros((h * grid_size, w * grid_size))

    for i in range(num_to_show):
        # 提取权重并重塑
        filter_weights = W[:, i].reshape(h, w, c)

        # 如果是 RGB，转换为灰度或选择通道
        if c == 3:
            # 计算 RGB 通道的加权和（亮度）
            gray = 0.299 * filter_weights[:, :, 0] + \
                   0.587 * filter_weights[:, :, 1] + \
                   0.114 * filter_weights[:, :, 2]
        else:
            gray = filter_weights[:, :, 0]

        # 归一化到 [0, 1]
        gray_min = gray.min()
        gray_max = gray.max()
        if gray_max - gray_min > 1e-10:
            gray = (gray - gray_min) / (gray_max - gray_min)
        else:
            gray = np.full_like(gray, 0.5)

        row = i // grid_size
        col = i % grid_size
        weight_images[row * h:(row + 1) * h, col * w:(col + 1) * w] = gray

    return weight_images


if __name__ == "__main__":
    # 测试评估功能
    np.random.seed(42)

    # 创建模拟数据
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 2, 2, 1, 1, 2])

    cm = compute_confusion_matrix(y_true, y_pred, 3)
    print("混淆矩阵:")
    print(cm)

    metrics = compute_classification_metrics(cm)
    print(f"\nMacro F1: {metrics['macro_f1']:.4f}")

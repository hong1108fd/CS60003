"""
数据加载与预处理模块
负责加载 EuroSAT 数据集，进行图像预处理和数据增强
"""

import numpy as np
import os
from PIL import Image
from typing import Tuple, Dict, List


class EuroSATDataLoader:
    """EuroSAT 数据集加载器"""

    # 类别名称映射
    CLASS_NAMES = [
        'AnnualCrop',      # 0: 年度作物
        'Forest',          # 1: 森林
        'HerbaceousVegetation',  # 2: 草本植被
        'Highway',         # 3: 高速公路
        'Industrial',      # 4: 工业区
        'Pasture',         # 5: 牧场
        'PermanentCrop',   # 6: 永久作物
        'Residential',     # 7: 住宅区
        'River',           # 8: 河流
        'SeaLake'          # 9: 海洋/湖泊
    ]

    def __init__(self, data_root: str, image_size: int = 64):
        """
        初始化数据加载器

        Args:
            data_root: 数据集根目录
            image_size: 图像 resize 后的尺寸
        """
        self.data_root = data_root
        self.image_size = image_size
        self.class_to_idx = {name: idx for idx, name in enumerate(self.CLASS_NAMES)}

    def load_image(self, img_path: str) -> np.ndarray:
        """
        加载并预处理单张图像

        Args:
            img_path: 图像路径

        Returns:
            预处理后的图像数组 (H*W*3, 归一化到 [0,1])
        """
        img = Image.open(img_path).convert('RGB')
        img = img.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        img_array = np.array(img, dtype=np.float32) / 255.0  # 归一化到 [0, 1]
        return img_array

    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载整个数据集

        Returns:
            images: 图像数组 (N, H*W*3)
            labels: 标签数组 (N,)
        """
        images = []
        labels = []

        for class_name in self.CLASS_NAMES:
            class_dir = os.path.join(self.data_root, class_name)
            if not os.path.exists(class_dir):
                print(f"警告：类别目录不存在：{class_dir}")
                continue

            class_idx = self.class_to_idx[class_name]

            for img_name in os.listdir(class_dir):
                if img_name.endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_dir, img_name)
                    try:
                        img_array = self.load_image(img_path)
                        # 展平图像：(H, W, 3) -> (H*W*3,)
                        img_flat = img_array.flatten()
                        images.append(img_flat)
                        labels.append(class_idx)
                    except Exception as e:
                        print(f"加载图像失败 {img_path}: {e}")

        return np.array(images), np.array(labels)

    def train_test_split(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        划分训练集、验证集和测试集

        Args:
            images: 图像数组
            labels: 标签数组
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            seed: 随机种子

        Returns:
            包含 train/val/test 数据的字典
        """
        np.random.seed(seed)
        n_samples = len(labels)
        indices = np.random.permutation(n_samples)

        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        return {
            'train': (images[train_indices], labels[train_indices]),
            'val': (images[val_indices], labels[val_indices]),
            'test': (images[test_indices], labels[test_indices])
        }

    def create_mini_batches(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        batch_size: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        创建 mini-batch

        Args:
            images: 图像数组
            labels: 标签数组
            batch_size: batch 大小

        Returns:
            mini-batch 列表
        """
        n_samples = len(labels)
        batches = []

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_images = images[start_idx:end_idx]
            batch_labels = labels[start_idx:end_idx]
            batches.append((batch_images, batch_labels))

        return batches


def get_data_stats(labels: np.ndarray) -> Dict:
    """
    获取数据统计信息

    Args:
        labels: 标签数组

    Returns:
        统计信息字典
    """
    unique, counts = np.unique(labels, return_counts=True)
    return {
        'total': len(labels),
        'class_distribution': dict(zip(unique, counts))
    }


if __name__ == "__main__":
    # 测试数据加载
    loader = EuroSATDataLoader("EuroSAT_RGB", image_size=64)
    images, labels = loader.load_dataset()
    print(f"数据集大小：{images.shape}, 标签形状：{labels.shape}")

    splits = loader.train_test_split(images, labels)
    for split_name, (img, lab) in splits.items():
        print(f"{split_name}: {img.shape}, 标签：{lab.shape}")

    stats = get_data_stats(labels)
    print(f"数据分布：{stats['class_distribution']}")

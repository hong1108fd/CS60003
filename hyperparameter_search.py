"""
超参数搜索模块
实现网格搜索和随机搜索来调节学习率、隐藏层大小、正则化强度等超参数
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import itertools
from copy import deepcopy

from model import MLP
from trainer import Trainer, SGD, LearningRateScheduler


class HyperparameterSearch:
    """
    超参数搜索类
    支持网格搜索和随机搜索
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        param_grid: Dict,
        search_type: str = 'grid',
        n_iter: int = 10,
        seed: int = 42
    ):
        """
        初始化超参数搜索

        Args:
            input_dim: 输入维度
            output_dim: 输出维度
            param_grid: 超参数空间字典
            search_type: 搜索类型 ('grid' 或 'random')
            n_iter: 随机搜索迭代次数（仅用于 random）
            seed: 随机种子
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.param_grid = param_grid
        self.search_type = search_type
        self.n_iter = n_iter
        self.seed = seed

        # 搜索结果
        self.best_params = None
        self.best_score = 0.0
        self.results = []

    def generate_param_combinations(self) -> List[Dict]:
        """
        生成超参数组合

        Returns:
            参数字典列表
        """
        if self.search_type == 'grid':
            # 网格搜索：生成所有组合
            keys = list(self.param_grid.keys())
            values = [self.param_grid[k] if isinstance(self.param_grid[k], list)
                      else [self.param_grid[k]] for k in keys]

            combinations = []
            for combo in itertools.product(*values):
                combinations.append(dict(zip(keys, combo)))
            return combinations

        else:  # random
            # 随机搜索：随机采样
            combinations = []
            np.random.seed(self.seed)

            for _ in range(self.n_iter):
                combo = {}
                for key, values in self.param_grid.items():
                    if isinstance(values, list):
                        # 检查是否是数值类型
                        if all(isinstance(v, (int, float)) for v in values):
                            # 数值类型：随机选择或插值
                            combo[key] = np.random.choice(values)
                        else:
                            # 其他类型：随机选择
                            combo[key] = np.random.choice(values)
                    else:
                        combo[key] = values
                combinations.append(combo)

            return combinations

    def search(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        verbose: bool = True
    ) -> Tuple[Dict, float]:
        """
        执行超参数搜索

        Args:
            X_train: 训练数据
            y_train: 训练标签
            X_val: 验证数据
            y_val: 验证标签
            epochs: 每个模型的训练轮数
            batch_size: batch 大小
            verbose: 是否打印进度

        Returns:
            (最佳参数，最佳分数)
        """
        combinations = self.generate_param_combinations()

        if verbose:
            print(f"开始{self.search_type}搜索，共{len(combinations)}种参数组合")
            print("=" * 70)

        self.results = []

        for i, params in enumerate(combinations):
            if verbose:
                print(f"\n[{i + 1}/{len(combinations)}] 测试参数：{params}")

            # 创建模型
            hidden_dims = params.get('hidden_dims', [256, 128])
            activation = params.get('activation', 'relu')

            model = MLP(
                input_dim=self.input_dim,
                hidden_dims=hidden_dims,
                output_dim=self.output_dim,
                activation=activation,
                seed=self.seed
            )

            # 创建优化器
            lr = params.get('learning_rate', 0.01)
            weight_decay = params.get('weight_decay', 0.0)
            momentum = params.get('momentum', 0.9)

            optimizer = SGD(lr=lr, momentum=momentum, weight_decay=weight_decay)

            # 创建学习率调度器
            lr_scheduler = LearningRateScheduler(
                initial_lr=lr,
                decay_type='step',
                decay_rate=0.1,
                decay_epochs=epochs // 3
            )

            # 训练
            trainer = Trainer(model, optimizer, lr_scheduler)
            history = trainer.train(
                X_train, y_train, X_val, y_val,
                epochs=epochs,
                batch_size=batch_size,
                verbose=False
            )

            # 记录结果
            val_acc = trainer.best_val_acc
            result = {
                'params': params,
                'val_accuracy': val_acc,
                'history': history
            }
            self.results.append(result)

            if verbose:
                print(f"  验证准确率：{val_acc:.4f}")

            # 更新最佳参数
            if val_acc > self.best_score:
                self.best_score = val_acc
                self.best_params = params.copy()
                self.best_model_params = model.get_params()
                if verbose:
                    print(f"  *** 新的最佳参数！准确率：{val_acc:.4f} ***")

        if verbose:
            print("\n" + "=" * 70)
            print(f"搜索完成！最佳参数：{self.best_params}")
            print(f"最佳验证准确率：{self.best_score:.4f}")

        return self.best_params, self.best_score

    def print_results(self, top_k: int = 5):
        """
        打印搜索结果

        Args:
            top_k: 显示前 k 个结果
        """
        # 按验证准确率排序
        sorted_results = sorted(self.results, key=lambda x: x['val_accuracy'], reverse=True)

        print("\n超参数搜索结果 (Top {}):".format(top_k))
        print("=" * 80)

        for i, result in enumerate(sorted_results[:top_k]):
            print(f"\n排名 {i + 1}: 验证准确率 = {result['val_accuracy']:.4f}")
            print(f"  参数：{result['params']}")


def grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    output_dim: int,
    param_grid: Dict,
    epochs: int = 50,
    batch_size: int = 64,
    seed: int = 42,
    verbose: bool = True
) -> Tuple[Dict, float]:
    """
    网格搜索便捷函数

    Args:
        X_train, y_train: 训练数据
        X_val, y_val: 验证数据
        input_dim: 输入维度
        output_dim: 输出维度
        param_grid: 参数网格
        epochs: 训练轮数
        batch_size: batch 大小
        seed: 随机种子
        verbose: 是否打印进度

    Returns:
        (最佳参数，最佳分数)
    """
    searcher = HyperparameterSearch(
        input_dim=input_dim,
        output_dim=output_dim,
        param_grid=param_grid,
        search_type='grid',
        seed=seed
    )
    return searcher.search(X_train, y_train, X_val, y_val, epochs, batch_size, verbose)


def random_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    output_dim: int,
    param_grid: Dict,
    n_iter: int = 10,
    epochs: int = 50,
    batch_size: int = 64,
    seed: int = 42,
    verbose: bool = True
) -> Tuple[Dict, float]:
    """
    随机搜索便捷函数

    Args:
        X_train, y_train: 训练数据
        X_val, y_val: 验证数据
        input_dim: 输入维度
        output_dim: 输出维度
        param_grid: 参数网格
        n_iter: 迭代次数
        epochs: 训练轮数
        batch_size: batch 大小
        seed: 随机种子
        verbose: 是否打印进度

    Returns:
        (最佳参数，最佳分数)
    """
    searcher = HyperparameterSearch(
        input_dim=input_dim,
        output_dim=output_dim,
        param_grid=param_grid,
        search_type='random',
        n_iter=n_iter,
        seed=seed
    )
    return searcher.search(X_train, y_train, X_val, y_val, epochs, batch_size, verbose)


if __name__ == "__main__":
    # 测试超参数搜索
    np.random.seed(42)

    # 创建小规模测试数据
    X = np.random.randn(500, 100)
    y = np.random.randint(0, 5, 500)

    # 划分验证集
    indices = np.random.permutation(len(y))
    split = int(len(y) * 0.8)
    X_train, X_val = X[indices[:split]], X[indices[split:]]
    y_train, y_val = y[indices[:split]], y[indices[split:]]

    # 定义参数网格
    param_grid = {
        'hidden_dims': [[64, 32], [128, 64]],
        'learning_rate': [0.01, 0.001],
        'weight_decay': [0.0, 1e-4],
        'activation': ['relu', 'tanh']
    }

    # 执行网格搜索
    best_params, best_score = grid_search(
        X_train, y_train, X_val, y_val,
        input_dim=100,
        output_dim=5,
        param_grid=param_grid,
        epochs=20,
        batch_size=32,
        verbose=True
    )

    print(f"\n最佳参数：{best_params}")
    print(f"最佳分数：{best_score:.4f}")

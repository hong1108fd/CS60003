"""
训练循环模块
实现 SGD 优化器、学习率衰减、L2 正则化和完整的训练流程
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
import copy

from model import MLP, cross_entropy_loss, softmax


class SGD:
    """
    随机梯度下降优化器 (支持动量和 L2 正则化)
    """

    def __init__(
        self,
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0
    ):
        """
        初始化优化器

        Args:
            lr: 学习率
            momentum: 动量系数
            weight_decay: L2 正则化系数 (weight decay)
        """
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

        # 动量缓存
        self.velocities = None

    def step(self, model: MLP):
        """
        执行一步参数更新

        Args:
            model: 模型
        """
        if self.velocities is None:
            # 初始化动量缓存
            self.velocities = []
            for layer in model.layers:
                self.velocities.append({
                    'W': np.zeros_like(layer.W),
                    'b': np.zeros_like(layer.b)
                })

        for i, layer in enumerate(model.layers):
            if layer.dW is None:
                continue

            # 更新动量
            self.velocities[i]['W'] = self.momentum * self.velocities[i]['W'] + layer.dW
            self.velocities[i]['b'] = self.momentum * self.velocities[i]['b'] + layer.db

            # L2 正则化 (weight decay)
            dw = self.velocities[i]['W'] + self.weight_decay * layer.W
            db = self.velocities[i]['b']

            # 参数更新
            layer.W -= self.lr * dw
            layer.b -= self.lr * db


class LearningRateScheduler:
    """
    学习率衰减策略
    """

    def __init__(
        self,
        initial_lr: float,
        decay_type: str = 'step',
        decay_rate: float = 0.1,
        decay_epochs: int = 10,
        min_lr: float = 1e-6
    ):
        """
        初始化学习率调度器

        Args:
            initial_lr: 初始学习率
            decay_type: 衰减类型 ('step', 'exponential', 'cosine')
            decay_rate: 衰减率
            decay_epochs: 衰减周期
            min_lr: 最小学习率
        """
        self.initial_lr = initial_lr
        self.decay_type = decay_type
        self.decay_rate = decay_rate
        self.decay_epochs = decay_epochs
        self.min_lr = min_lr
        self.current_lr = initial_lr

    def step(self, epoch: int) -> float:
        """
        更新学习率

        Args:
            epoch: 当前 epoch

        Returns:
            新的学习率
        """
        if self.decay_type == 'step':
            # 每 decay_epochs 个 epoch 衰减一次
            self.current_lr = self.initial_lr * (self.decay_rate ** (epoch // self.decay_epochs))
        elif self.decay_type == 'exponential':
            # 指数衰减
            self.current_lr = self.initial_lr * (self.decay_rate ** epoch)
        elif self.decay_type == 'cosine':
            # 余弦退火
            import math
            self.current_lr = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * \
                             (1 + math.cos(math.pi * epoch / self.decay_epochs))

        self.current_lr = max(self.current_lr, self.min_lr)
        return self.current_lr

    def get_lr(self) -> float:
        """获取当前学习率"""
        return self.current_lr


class Trainer:
    """
    模型训练器
    """

    def __init__(
        self,
        model: MLP,
        optimizer: SGD,
        lr_scheduler: Optional[LearningRateScheduler] = None,
        checkpoint_path: str = 'best_model.npy'
    ):
        """
        初始化训练器

        Args:
            model: 模型
            optimizer: 优化器
            lr_scheduler: 学习率调度器
            checkpoint_path: 最优模型保存路径
        """
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.checkpoint_path = checkpoint_path

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }

        self.best_val_acc = 0.0
        self.best_params = None

    def train_epoch(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        batch_size: int
    ) -> Tuple[float, float]:
        """
        训练一个 epoch

        Args:
            X_train: 训练数据
            y_train: 训练标签
            batch_size: batch 大小

        Returns:
            (平均损失，准确率)
        """
        n_samples = len(y_train)
        indices = np.random.permutation(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        epoch_loss = 0.0
        epoch_correct = 0

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            X_batch = X_shuffled[start_idx:end_idx]
            y_batch = y_batch = y_shuffled[start_idx:end_idx]

            # 前向传播
            logits = self.model.forward(X_batch)
            probs = softmax(logits)

            # 计算损失
            loss = cross_entropy_loss(probs, y_batch)
            epoch_loss += loss * len(y_batch)

            # 计算正确数
            preds = np.argmax(logits, axis=1)
            epoch_correct += np.sum(preds == y_batch)

            # 反向传播
            self.model.backward(y_batch, probs)

            # 参数更新
            self.optimizer.step(self.model)

        avg_loss = epoch_loss / n_samples
        accuracy = epoch_correct / n_samples

        return avg_loss, accuracy

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[float, float]:
        """
        评估模型

        Args:
            X: 数据
            y: 标签

        Returns:
            (损失，准确率)
        """
        logits = self.model.forward(X)
        probs = softmax(logits)
        loss = cross_entropy_loss(probs, y)
        preds = self.model.predict(X)
        accuracy = np.mean(preds == y)

        return loss, accuracy

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        batch_size: int,
        verbose: bool = True
    ) -> Dict:
        """
        完整训练流程

        Args:
            X_train: 训练数据
            y_train: 训练标签
            X_val: 验证数据
            y_val: 验证标签
            epochs: 训练轮数
            batch_size: batch 大小
            verbose: 是否打印进度

        Returns:
            训练历史
        """
        for epoch in range(epochs):
            # 更新学习率
            if self.lr_scheduler is not None:
                current_lr = self.lr_scheduler.step(epoch)
            else:
                current_lr = self.optimizer.lr

            self.optimizer.lr = current_lr

            # 训练
            train_loss, train_acc = self.train_epoch(X_train, y_train, batch_size)

            # 验证
            val_loss, val_acc = self.evaluate(X_val, y_val)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            # 保存最优模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_params = self.model.get_params()
                if verbose:
                    print(f"  [保存最优模型] Val Acc: {val_acc:.4f}")

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} - "
                      f"LR: {current_lr:.6f}")

        # 加载最优参数
        if self.best_params is not None:
            self.model.set_params(self.best_params)

        return self.history

    def save_best_model(self, path: Optional[str] = None):
        """保存最优模型"""
        if path is None:
            path = self.checkpoint_path
        if self.best_params is not None:
            np.save(path, self.best_params)
            print(f"模型已保存到 {path}")

    def load_best_model(self, path: Optional[str] = None):
        """加载最优模型"""
        if path is None:
            path = self.checkpoint_path
        params = np.load(path, allow_pickle=True).item()
        self.model.set_params(params)
        print(f"模型已从 {path} 加载")


if __name__ == "__main__":
    # 测试训练器
    from model import MLP

    np.random.seed(42)
    X = np.random.randn(1000, 786)
    y = np.random.randint(0, 10, 1000)

    model = MLP(input_dim=786, hidden_dims=[256, 128], output_dim=10, activation='relu')
    optimizer = SGD(lr=0.01, momentum=0.9, weight_decay=1e-4)
    lr_scheduler = LearningRateScheduler(initial_lr=0.01, decay_type='step', decay_epochs=10)

    trainer = Trainer(model, optimizer, lr_scheduler)
    history = trainer.train(X, y, X, y, epochs=50, batch_size=32, verbose=True)

    print(f"\n最终验证准确率：{trainer.best_val_acc:.4f}")

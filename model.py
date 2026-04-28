"""
模型定义模块
实现三层神经网络 (MLP)，支持自定义隐藏层大小和多种激活函数
包含自主实现的自动微分与反向传播
"""

import numpy as np
from typing import Tuple, Dict, Optional


# ============== 激活函数 ==============

def relu(x: np.ndarray) -> np.ndarray:
    """ReLU 激活函数"""
    return np.maximum(0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """ReLU 导数"""
    return (x > 0).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid 激活函数"""
    # 防止数值溢出
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    """Sigmoid 导数"""
    s = sigmoid(x)
    return s * (1 - s)


def tanh(x: np.ndarray) -> np.ndarray:
    """Tanh 激活函数"""
    return np.tanh(x)


def tanh_derivative(x: np.ndarray) -> np.ndarray:
    """Tanh 导数"""
    return 1 - np.tanh(x) ** 2


ACTIVATION_FUNCTIONS = {
    'relu': (relu, relu_derivative),
    'sigmoid': (sigmoid, sigmoid_derivative),
    'tanh': (tanh, tanh_derivative)
}


# ============== 线性层 ==============

class LinearLayer:
    """全连接层 (线性变换)"""

    def __init__(self, input_dim: int, output_dim: int, seed: int = None):
        """
        初始化线性层

        Args:
            input_dim: 输入维度
            output_dim: 输出维度
            seed: 随机种子
        """
        if seed is not None:
            np.random.seed(seed)

        # Xavier 初始化
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros((1, output_dim))

        # 缓存用于反向传播
        self.cache = None

        # 梯度
        self.dW = None
        self.db = None

        # 动量项 (用于 SGD with momentum)
        self.vW = None
        self.vb = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        前向传播

        Args:
            X: 输入 (batch_size, input_dim)

        Returns:
            输出 (batch_size, output_dim)
        """
        self.cache = X
        return np.dot(X, self.W) + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        反向传播

        Args:
            dout: 上游梯度 (batch_size, output_dim)

        Returns:
            对输入的梯度 (batch_size, input_dim)
        """
        X = self.cache
        batch_size = X.shape[0]

        # 权重梯度
        self.dW = np.dot(X.T, dout) / batch_size
        # 偏置梯度
        self.db = np.mean(dout, axis=0, keepdims=True)
        # 对输入的梯度
        dx = np.dot(dout, self.W.T)

        return dx

    def get_params(self) -> Dict:
        """获取参数"""
        return {'W': self.W.copy(), 'b': self.b.copy()}

    def set_params(self, params: Dict):
        """设置参数"""
        self.W = params['W'].copy()
        self.b = params['b'].copy()

    def zero_grad(self):
        """清零梯度"""
        self.dW = None
        self.db = None


# ============== MLP 模型 ==============

class MLP:
    """
    三层神经网络 (MLP) 分类器

    结构：Input -> Hidden Layer 1 -> Activation -> Hidden Layer 2 -> Activation -> Output
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        output_dim: int,
        activation: str = 'relu',
        seed: int = None
    ):
        """
        初始化 MLP

        Args:
            input_dim: 输入维度
            hidden_dims: 隐藏层维度列表
            output_dim: 输出维度 (类别数)
            activation: 激活函数名称 ('relu', 'sigmoid', 'tanh')
            seed: 随机种子
        """
        if activation not in ACTIVATION_FUNCTIONS:
            raise ValueError(f"不支持的激活函数：{activation}，支持的有：{list(ACTIVATION_FUNCTIONS.keys())}")

        self.activation_name = activation
        self.activation_fn, self.activation_deriv = ACTIVATION_FUNCTIONS[activation]

        # 构建网络层
        self.layers = []
        layer_dims = [input_dim] + hidden_dims + [output_dim]

        for i in range(len(layer_dims) - 1):
            layer_seed = None if seed is None else seed + i
            self.layers.append(LinearLayer(layer_dims[i], layer_dims[i + 1], seed=layer_seed))

        # 缓存用于反向传播
        self.z_cache = []  # 线性输出
        self.a_cache = []  # 激活输出

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        前向传播

        Args:
            X: 输入 (batch_size, input_dim)

        Returns:
            输出 logits (batch_size, output_dim)
        """
        self.z_cache = []
        self.a_cache = [X]  # a[0] = X

        current = X
        for i, layer in enumerate(self.layers):
            z = layer.forward(current)
            self.z_cache.append(z)

            # 最后一层不使用激活函数 (输出 logits)
            if i < len(self.layers) - 1:
                current = self.activation_fn(z)
            else:
                current = z

            self.a_cache.append(current)

        return current

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        反向传播 (使用交叉熵损失)

        Args:
            y_true: 真实标签 (batch_size,) 整数标签
            y_pred: 预测概率 (batch_size, output_dim) softmax 输出

        Returns:
            梯度字典
        """
        batch_size = y_true.shape[0]
        num_classes = y_pred.shape[1]

        # 将整数标签转为 one-hot
        y_onehot = np.zeros((batch_size, num_classes))
        y_onehot[np.arange(batch_size), y_true] = 1

        # 输出层梯度 (交叉熵损失 + softmax 的梯度)
        # dL/dz = y_pred - y_onehot
        delta = y_pred - y_onehot

        grads = {}

        # 从后向前反向传播
        for i in range(len(self.layers) - 1, -1, -1):
            if i < len(self.layers) - 1:
                # 隐藏层需要乘以激活函数导数
                delta = delta * self.activation_deriv(self.z_cache[i])

            # 线性层反向传播
            delta = self.layers[i].backward(delta)

        return grads

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别

        Args:
            X: 输入

        Returns:
            预测类别 (batch_size,)
        """
        logits = self.forward(X)
        return np.argmax(logits, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率

        Args:
            X: 输入

        Returns:
            预测概率 (batch_size, num_classes)
        """
        logits = self.forward(X)
        return softmax(logits)

    def get_params(self) -> Dict:
        """获取所有参数"""
        return {f'layer_{i}': layer.get_params() for i, layer in enumerate(self.layers)}

    def set_params(self, params: Dict):
        """加载参数"""
        for i, layer in enumerate(self.layers):
            if f'layer_{i}' in params:
                layer.set_params(params[f'layer_{i}'])

    def zero_grad(self):
        """清零所有梯度"""
        for layer in self.layers:
            layer.zero_grad()


# ============== 辅助函数 ==============

def softmax(x: np.ndarray) -> np.ndarray:
    """
    Softmax 函数 (数值稳定版本)

    Args:
        x: 输入 logits (batch_size, num_classes)

    Returns:
        softmax 概率
    """
    # 减去最大值防止数值溢出
    x_shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def cross_entropy_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    交叉熵损失

    Args:
        y_pred: 预测概率 (batch_size, num_classes)
        y_true: 真实标签 (batch_size,) 整数标签

    Returns:
        损失值
    """
    batch_size = len(y_true)
    # 提取正确类别的预测概率
    correct_probs = y_pred[np.arange(batch_size), y_true]
    # 防止 log(0)
    correct_probs = np.clip(correct_probs, 1e-15, 1 - 1e-15)
    loss = -np.mean(np.log(correct_probs))
    return loss


if __name__ == "__main__":
    # 测试模型
    np.random.seed(42)
    X = np.random.randn(32, 64 * 64 * 3)  # batch_size=32, 输入维度=64*64*3
    y = np.random.randint(0, 10, 32)  # 10 个类别

    model = MLP(input_dim=64 * 64 * 3, hidden_dims=[256, 128], output_dim=10, activation='relu')
    logits = model.forward(X)
    print(f"Logits 形状：{logits.shape}")

    probs = model.predict_proba(X)
    print(f"概率形状：{probs.shape}")

    loss = cross_entropy_loss(probs, y)
    print(f"初始损失：{loss:.4f}")

    model.backward(y, probs)
    print("反向传播完成")

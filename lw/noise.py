import numpy as np
from typing import Tuple


class NonGaussianNoiseGenerator:
    """非高斯噪声生成器"""

    def __init__(self, seed: int = 42):
        """初始化噪声生成器"""
        np.random.seed(seed)

    def generate_gaussian_noise(
        self, n: int, mean: float = 0.0, std: float = 1.0
    ) -> np.ndarray:
        """生成高斯噪声"""
        return np.random.normal(mean, std, n)

    def generate_mixture_gaussian_noise(
        self,
        n: int,
        weights: Tuple[float, float] = (0.9, 0.1),
        means: Tuple[float, float] = (0.0, 0.0),
        stds: Tuple[float, float] = (1.0, 5.0),
    ) -> np.ndarray:
        """
        生成混合高斯噪声
        Args:
            n: 样本数
            weights: 两个高斯分布的权重
            means: 两个高斯分布的均值
            stds: 两个高斯分布的标准差
        """
        # 生成第一个高斯分布（背景噪声）
        n1 = int(n * weights[0])
        noise1 = np.random.normal(means[0], stds[0], n1)

        # 生成第二个高斯分布（脉冲噪声）
        n2 = n - n1
        noise2 = np.random.normal(means[1], stds[1], n2)

        # 合并
        noise = np.concatenate([noise1, noise2])
        np.random.shuffle(noise)
        return noise

    def generate_impulse_noise(
        self, n: int, p_impulse: float = 0.1, impulse_magnitude: float = 10.0
    ) -> np.ndarray:
        """
        生成脉冲噪声（伯努利-高斯模型）
        Args:
            n: 样本数
            p_impulse: 脉冲概率
            impulse_magnitude: 脉冲幅度
        """
        # 生成背景高斯噪声
        bg_noise = np.random.normal(0, 1, n)

        # 生成脉冲
        impulse_mask = np.random.rand(n) < p_impulse
        impulse = np.random.normal(0, impulse_magnitude, n) * impulse_mask

        return bg_noise + impulse

    def generate_laplace_noise(
        self, n: int, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """生成拉普拉斯噪声（重尾分布）"""
        return np.random.laplace(loc, scale, n)

    def generate_student_t_noise(self, n: int, df: float = 3.0) -> np.ndarray:
        """
        生成学生t分布噪声（重尾分布）
        Args:
            n: 样本数
            df: 自由度，越小尾越重
        """
        return np.random.standard_t(df, n)

    def generate_alpha_stable_noise(
        self,
        n: int,
        alpha: float = 1.5,
        beta: float = 0.0,
        scale: float = 1.0,
        loc: float = 0.0,
    ) -> np.ndarray:
        """
        生成alpha稳定分布噪声（使用scipy的levy_stable分布）
        Args:
            alpha: 特征指数 (0<α≤2)，控制尾部厚度
            beta: 对称参数 (-1≤β≤1)，控制偏斜度
        """
        try:
            from scipy.stats import levy_stable

            return levy_stable.rvs(alpha, beta, loc=loc, scale=scale, size=n)
        except ImportError:
            print("警告: 未找到levy_stable分布，使用学生t分布替代")
            return self.generate_student_t_noise(n, df=1.0)

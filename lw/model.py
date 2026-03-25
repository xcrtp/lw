import numpy as np
from typing import Tuple, Optional
from scipy import optimize


class LinearRegressionModel:
    """线性回归模型（用于参数估计测试）"""

    def __init__(self, n_features: int = 5):
        self.n_features = n_features
        self.true_theta = np.random.randn(n_features)  # 真实参数
        self.estimated_theta = None

    def generate_data(
        self,
        n_samples: int,
        noise_generator,
        noise_type: str = "gaussian",
        **noise_kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成线性回归数据
        y = X * theta + noise
        """
        # 导入避免循环依赖
        from lw.noise import NonGaussianNoiseGenerator

        # 生成设计矩阵
        X = np.random.randn(n_samples, self.n_features)

        # 生成噪声
        if noise_type == "gaussian":
            noise = noise_generator.generate_gaussian_noise(n_samples, **noise_kwargs)
        elif noise_type == "mixture_gaussian":
            noise = noise_generator.generate_mixture_gaussian_noise(
                n_samples, **noise_kwargs
            )
        elif noise_type == "impulse":
            noise = noise_generator.generate_impulse_noise(n_samples, **noise_kwargs)
        elif noise_type == "laplace":
            noise = noise_generator.generate_laplace_noise(n_samples, **noise_kwargs)
        elif noise_type == "student_t":
            noise = noise_generator.generate_student_t_noise(n_samples, **noise_kwargs)
        elif noise_type == "alpha_stable":
            noise = noise_generator.generate_alpha_stable_noise(
                n_samples, **noise_kwargs
            )
        else:
            raise ValueError(f"不支持的噪声类型: {noise_type}")

        # 生成观测值
        y = X @ self.true_theta + noise

        return X, y, noise

    def ols_estimate(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """普通最小二乘估计"""
        return np.linalg.pinv(X.T @ X) @ X.T @ y

    def huber_estimate(
        self, X: np.ndarray, y: np.ndarray, delta: float = 1.345
    ) -> np.ndarray:
        """Huber-M估计"""
        n_samples, n_features = X.shape

        def huber_loss(theta):
            residuals = y - X @ theta
            loss = np.zeros_like(residuals)

            # Huber损失函数
            mask = np.abs(residuals) <= delta
            loss[mask] = 0.5 * residuals[mask] ** 2
            loss[~mask] = delta * (np.abs(residuals[~mask]) - 0.5 * delta)

            return np.sum(loss)

        # 使用OLS结果作为初始值
        theta_init = self.ols_estimate(X, y)
        result = optimize.minimize(huber_loss, theta_init, method="BFGS")

        return result.x

    def mcc_estimate(
        self, X: np.ndarray, y: np.ndarray, kernel_width: float = 1.0
    ) -> np.ndarray:
        """最大相关熵准则估计（固定核宽）"""
        n_samples, n_features = X.shape

        def mcc_loss(theta):
            residuals = y - X @ theta
            # 高斯核函数
            kernel_vals = np.exp(-(residuals**2) / (2 * kernel_width**2))
            return -np.sum(kernel_vals)  # 最大化相关熵等价于最小化负相关熵

        # 使用OLS结果作为初始值
        theta_init = self.ols_estimate(X, y)
        result = optimize.minimize(mcc_loss, theta_init, method="BFGS")

        return result.x

    def adaptive_mcc_estimate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        kernel_width_init: float = 1.0,
        learning_rate: float = 0.1,
        max_iter: int = 100,
    ) -> np.ndarray:
        """
        自适应最大相关熵准则估计
        带有简单的核宽自适应机制
        """
        n_samples, n_features = X.shape
        sigma = kernel_width_init

        def mcc_loss_with_sigma(theta, sigma):
            residuals = y - X @ theta
            return -np.sum(np.exp(-(residuals**2) / (2 * sigma**2)))

        # 使用OLS结果作为初始值
        theta = self.ols_estimate(X, y)

        for _ in range(max_iter):
            # 计算当前残差
            residuals = y - X @ theta

            # 根据残差统计特性调整核宽
            residual_std = np.std(residuals)
            sigma = kernel_width_init + learning_rate * residual_std

            # 固定sigma，优化theta
            def current_loss(theta_opt):
                return mcc_loss_with_sigma(theta_opt, sigma)

            result = optimize.minimize(
                current_loss, theta, method="BFGS", options={"maxiter": 10}
            )
            theta = result.x

            # 简单的收敛判断
            if result.nit < 2:
                break

        return theta

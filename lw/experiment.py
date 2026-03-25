import numpy as np
from typing import Tuple, List, Optional
import time
from tqdm import tqdm

from lw.noise import NonGaussianNoiseGenerator
from lw.model import LinearRegressionModel
from lw.visualizer import ExperimentVisualizer


class MonteCarloExperiment:
    """蒙特卡洛仿真实验"""

    def __init__(self, n_features: int = 5, n_samples: int = 1000, n_trials: int = 100):
        self.n_features = n_features
        self.n_samples = n_samples
        self.n_trials = n_trials
        self.noise_generator = NonGaussianNoiseGenerator()
        self.visualizer = ExperimentVisualizer()

    def run_single_experiment(
        self, noise_type: str = "gaussian", noise_params: dict = None
    ) -> dict:
        """运行单次实验，返回各种算法的估计结果"""
        if noise_params is None:
            noise_params = {}

        # 初始化模型
        model = LinearRegressionModel(self.n_features)

        # 生成数据
        X, y, noise = model.generate_data(
            self.n_samples, self.noise_generator, noise_type, **noise_params
        )

        # 不同算法的参数估计
        results = {}

        # OLS估计
        start_time = time.time()
        theta_ols = model.ols_estimate(X, y)
        results["OLS"] = {"theta": theta_ols, "time": time.time() - start_time}

        # Huber估计
        start_time = time.time()
        theta_huber = model.huber_estimate(X, y)
        results["Huber"] = {"theta": theta_huber, "time": time.time() - start_time}

        # MCC估计（固定核宽）
        start_time = time.time()
        theta_mcc = model.mcc_estimate(X, y, kernel_width=1.0)
        results["MCC"] = {"theta": theta_mcc, "time": time.time() - start_time}

        # 自适应MCC估计
        start_time = time.time()
        theta_amcc = model.adaptive_mcc_estimate(X, y, kernel_width_init=1.0)
        results["AMCC"] = {"theta": theta_amcc, "time": time.time() - start_time}

        return results, model.true_theta

    def run_monte_carlo(
        self, noise_type: str = "impulse", noise_params: dict = None
    ) -> dict:
        """运行蒙特卡洛仿真"""
        if noise_params is None:
            noise_params = {}

        # 存储结果
        all_thetas = {"OLS": [], "Huber": [], "MCC": [], "AMCC": []}
        all_times = {"OLS": [], "Huber": [], "MCC": [], "AMCC": []}
        mse_results = {"OLS": [], "Huber": [], "MCC": [], "AMCC": []}

        print(f"开始蒙特卡洛仿真 ({self.n_trials}次实验，噪声类型: {noise_type})...")

        for trial in tqdm(range(self.n_trials)):
            results, true_theta = self.run_single_experiment(noise_type, noise_params)

            for algo_name, algo_result in results.items():
                all_thetas[algo_name].append(algo_result["theta"])
                all_times[algo_name].append(algo_result["time"])

                # 计算MSE
                mse = np.mean((algo_result["theta"] - true_theta) ** 2)
                mse_results[algo_name].append(mse)

        # 转换为numpy数组
        for algo_name in all_thetas.keys():
            all_thetas[algo_name] = np.array(all_thetas[algo_name])
            all_times[algo_name] = np.array(all_times[algo_name])
            mse_results[algo_name] = np.array(mse_results[algo_name])

        return {
            "thetas": all_thetas,
            "times": all_times,
            "mse": mse_results,
            "true_theta": true_theta,
        }

    def run_noise_level_experiment(
        self,
        noise_type: str = "impulse",
        noise_levels: np.ndarray = None,
        base_params: dict = None,
    ) -> dict:
        """运行不同噪声水平下的实验"""
        if noise_levels is None:
            noise_levels = np.linspace(1, 10, 10)
        if base_params is None:
            base_params = {}

        mse_vs_noise = {"OLS": [], "Huber": [], "MCC": [], "AMCC": []}

        print(
            f"运行噪声水平实验 ({len(noise_levels)}个水平，噪声类型: {noise_type})..."
        )

        for level in tqdm(noise_levels):
            # 根据噪声类型调整参数
            noise_params = base_params.copy()

            if noise_type == "impulse":
                noise_params["impulse_magnitude"] = level
            elif noise_type == "mixture_gaussian":
                noise_params["stds"] = (1.0, level)
            elif noise_type == "student_t":
                # 对于t分布，自由度越小噪声越重尾
                noise_params["df"] = max(0.1, 10 / level)  # 确保自由度为正

            # 运行蒙特卡洛实验
            results = self.run_monte_carlo(noise_type, noise_params)

            # 记录平均MSE
            for algo_name in mse_vs_noise.keys():
                avg_mse = np.mean(results["mse"][algo_name])
                mse_vs_noise[algo_name].append(avg_mse)

        return mse_vs_noise, noise_levels

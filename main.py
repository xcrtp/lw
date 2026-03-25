import numpy as np
import matplotlib.pyplot as plt

import seaborn as sns
from scipy import stats, optimize
import pandas as pd
from typing import Tuple, List, Callable, Optional
import time
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# 设置Seaborn风格
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams["font.family"] = ["DejaVu Sans",'SimHei', 'Microsoft YaHei']
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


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


class LinearRegressionModel:
    """线性回归模型（用于参数估计测试）"""

    def __init__(self, n_features: int = 5):
        self.n_features = n_features
        self.true_theta = np.random.randn(n_features)  # 真实参数
        self.estimated_theta = None

    def generate_data(
        self,
        n_samples: int,
        noise_generator: NonGaussianNoiseGenerator,
        noise_type: str = "gaussian",
        **noise_kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成线性回归数据
        y = X * theta + noise
        """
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


class ExperimentVisualizer:
    """实验可视化工具"""

    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize

    def plot_noise_distributions(self, noise_dict: dict, titles: List[str] = None):
        """
        绘制不同噪声分布的对比图
        Args:
            noise_dict: 字典，key为噪声类型名称，value为噪声数据
        """
        n_noises = len(noise_dict)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        colors = sns.color_palette("husl", n_noises)

        for idx, ((noise_name, noise_data), color) in enumerate(
            zip(noise_dict.items(), colors)
        ):
            if idx >= len(axes):
                break

            ax = axes[idx]

            # 直方图
            sns.histplot(noise_data, kde=True, ax=ax, color=color, alpha=0.6)

            # 添加统计信息
            stats_text = (
                f"均值: {np.mean(noise_data):.2f}\n"
                f"标准差: {np.std(noise_data):.2f}\n"
                f"峰度: {stats.kurtosis(noise_data):.2f}\n"
                f"偏度: {stats.skew(noise_data):.2f}"
            )

            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

            ax.set_xlabel("噪声幅值")
            ax.set_ylabel("频数")
            title = titles[idx] if titles and idx < len(titles) else noise_name
            ax.set_title(f"{title}分布", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3)

        # 隐藏多余的子图
        for idx in range(len(noise_dict), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        return fig

    def plot_estimation_performance(
        self,
        mse_results: dict,
        noise_levels: np.ndarray,
        xlabel: str = "噪声水平",
        ylabel: str = "均方误差(MSE)",
    ):
        """绘制不同算法的MSE性能对比曲线"""
        fig, ax = plt.subplots(figsize=self.figsize)

        markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
        colors = sns.color_palette("husl", len(mse_results))

        for (algo_name, mse_values), marker, color in zip(
            mse_results.items(), markers, colors
        ):
            ax.semilogy(
                noise_levels,
                mse_values,
                marker=marker,
                linewidth=2,
                markersize=8,
                label=algo_name,
                color=color,
            )

        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title("不同估计算法性能对比（MSE）", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        return fig

    def plot_parameter_convergence(
        self, true_theta: np.ndarray, estimated_thetas: dict, algo_names: List[str]
    ):
        """绘制参数估计值的收敛情况（箱线图）"""
        n_params = len(true_theta)
        n_algos = len(algo_names)

        fig, axes = plt.subplots(1, n_params, figsize=(4 * n_params, 8))
        if n_params == 1:
            axes = [axes]

        colors = sns.color_palette("husl", n_algos)

        for param_idx in range(n_params):
            ax = axes[param_idx]

            data_to_plot = []
            labels = []

            for algo_idx, algo_name in enumerate(algo_names):
                if algo_name in estimated_thetas:
                    param_estimates = estimated_thetas[algo_name][:, param_idx]
                    data_to_plot.append(param_estimates)
                    labels.append(algo_name)

            # 绘制箱线图
            bp = ax.boxplot(data_to_plot, patch_artist=True, labels=labels)

            # 设置颜色
            for patch, color in zip(bp["boxes"], colors[: len(data_to_plot)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)

            # 绘制真实参数线
            ax.axhline(
                y=true_theta[param_idx],
                color="r",
                linestyle="--",
                linewidth=2,
                label=f"真实值: {true_theta[param_idx]:.3f}",
            )

            ax.set_xlabel("估计算法", fontsize=10)
            ax.set_ylabel(f"参数$\\theta_{{{param_idx+1}}}$估计值", fontsize=10)
            ax.set_title(f"参数{param_idx+1}估计分布", fontsize=12, fontweight="bold")
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        return fig

    def plot_computation_time(self, time_results: dict):
        """绘制计算时间对比图"""
        fig, ax = plt.subplots(figsize=(10, 6))

        algorithms = list(time_results.keys())
        avg_times = [np.mean(times) for times in time_results.values()]
        std_times = [np.std(times) for times in time_results.values()]

        colors = sns.color_palette("husl", len(algorithms))

        bars = ax.bar(
            range(len(algorithms)),
            avg_times,
            yerr=std_times,
            capsize=5,
            color=colors,
            alpha=0.7,
            edgecolor="black",
        )

        # 添加数值标签
        for bar, avg in zip(bars, avg_times):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.001,
                f"{avg:.4f}s",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_xlabel("估计算法", fontsize=12)
        ax.set_ylabel("平均计算时间(s)", fontsize=12)
        ax.set_title("不同算法计算时间对比", fontsize=14, fontweight="bold")
        ax.set_xticks(range(len(algorithms)))
        ax.set_xticklabels(algorithms, rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")

        return fig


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


# 使用示例
def main():
    """主函数：演示如何使用整个测试环境"""
    print("=" * 60)
    print("非高斯噪声干扰下的参数估计方法研究 - 测试与可视化环境")
    print("=" * 60)

    # 1. 初始化组件
    noise_gen = NonGaussianNoiseGenerator(seed=42)
    visualizer = ExperimentVisualizer(figsize=(10, 6))

    # 2. 生成并可视化不同噪声类型
    print("\n1. 生成并可视化不同非高斯噪声分布...")

    n_samples = 10000
    noise_dict = {
        "高斯噪声": noise_gen.generate_gaussian_noise(n_samples, std=1.0),
        "混合高斯噪声": noise_gen.generate_mixture_gaussian_noise(
            n_samples, stds=(1.0, 5.0)
        ),
        "脉冲噪声": noise_gen.generate_impulse_noise(
            n_samples, p_impulse=0.1, impulse_magnitude=10.0
        ),
        "拉普拉斯噪声": noise_gen.generate_laplace_noise(n_samples, scale=1.0),
        "学生t分布噪声": noise_gen.generate_student_t_noise(n_samples, df=3.0),
    }

    # 尝试生成alpha稳定分布噪声
    try:
        noise_dict["Alpha稳定噪声"] = noise_gen.generate_alpha_stable_noise(
            n_samples, alpha=1.5
        )
    except:
        print("警告: 无法生成Alpha稳定分布噪声，已跳过")

    titles = ["高斯噪声", "混合高斯噪声", "脉冲噪声", "拉普拉斯噪声", "学生t分布噪声"]
    fig1 = visualizer.plot_noise_distributions(noise_dict, titles)
    plt.savefig("noise_distributions.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 3. 运行蒙特卡洛实验
    print("\n2. 运行蒙特卡洛仿真实验（脉冲噪声环境）...")

    experiment = MonteCarloExperiment(n_features=5, n_samples=200, n_trials=50)
    results = experiment.run_monte_carlo(
        noise_type="impulse", noise_params={"p_impulse": 0.1, "impulse_magnitude": 5.0}
    )

    # 打印结果统计
    print("\n算法性能统计 (平均MSE):")
    for algo_name, mse_values in results["mse"].items():
        mean_mse = np.mean(mse_values)
        std_mse = np.std(mse_values)
        mean_time = np.mean(results["times"][algo_name])
        print(
            f"{algo_name:8s}: MSE = {mean_mse:.6f} ± {std_mse:.6f}, "
            f"时间 = {mean_time:.4f}s"
        )

    # 4. 可视化参数估计结果
    print("\n3. 可视化参数估计结果...")

    fig2 = visualizer.plot_parameter_convergence(
        results["true_theta"], results["thetas"], ["OLS", "Huber", "MCC", "AMCC"]
    )
    plt.savefig("parameter_convergence.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 5. 运行不同噪声水平实验
    print("\n4. 运行不同噪声水平实验...")

    mse_vs_noise, noise_levels = experiment.run_noise_level_experiment(
        noise_type="impulse",
        noise_levels=np.linspace(1, 20, 10),
        base_params={"p_impulse": 0.1},
    )

    fig3 = visualizer.plot_estimation_performance(
        mse_vs_noise, noise_levels, "脉冲噪声幅度", "均方误差(MSE)"
    )
    plt.savefig("mse_vs_noise.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 6. 可视化计算时间
    print("\n5. 可视化计算时间对比...")
    fig4 = visualizer.plot_computation_time(results["times"])
    plt.savefig("computation_time.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 7. 保存实验结果到CSV
    print("\n6. 保存实验结果到CSV文件...")

    # 创建结果DataFrame
    results_df = pd.DataFrame()
    for algo_name in results["mse"].keys():
        algo_data = {
            f"{algo_name}_MSE": results["mse"][algo_name],
            f"{algo_name}_Time": results["times"][algo_name],
        }
        for i in range(experiment.n_features):
            algo_data[f"{algo_name}_theta{i+1}"] = results["thetas"][algo_name][:, i]

        algo_df = pd.DataFrame(algo_data)
        if results_df.empty:
            results_df = algo_df
        else:
            results_df = pd.concat([results_df, algo_df], axis=1)

    # 添加真实参数
    for i, theta in enumerate(results["true_theta"]):
        results_df[f"true_theta{i+1}"] = theta

    results_df.to_csv("experiment_results.csv", index=False)
    print("结果已保存到 experiment_results.csv")

    print("\n" + "=" * 60)
    print("实验环境演示完成！")
    print("=" * 60)

    return {
        "noise_dict": noise_dict,
        "experiment_results": results,
        "mse_vs_noise": (mse_vs_noise, noise_levels),
    }


if __name__ == "__main__":
    # 运行演示
    demo_results = main()

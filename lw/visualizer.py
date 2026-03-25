import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Tuple, List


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

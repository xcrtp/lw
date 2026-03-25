"""
项目入口点 - 通过 `uv run -m lw` 运行
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import warnings

# 设置Seaborn风格
import seaborn as sns

sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams["font.family"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei"]
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

warnings.filterwarnings("ignore")

from lw.noise import NonGaussianNoiseGenerator
from lw.model import LinearRegressionModel
from lw.visualizer import ExperimentVisualizer
from lw.experiment import MonteCarloExperiment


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
    plt.savefig("doc/image/noise_distributions.png", dpi=300, bbox_inches="tight")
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
    plt.savefig("doc/image/parameter_convergence.png", dpi=300, bbox_inches="tight")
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
    plt.savefig("doc/image/mse_vs_noise.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 6. 可视化计算时间
    print("\n5. 可视化计算时间对比...")
    fig4 = visualizer.plot_computation_time(results["times"])
    plt.savefig("doc/image/computation_time.png", dpi=300, bbox_inches="tight")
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
    demo_results = main()

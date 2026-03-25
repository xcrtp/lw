# 相关参考阅读

本项目研究非高斯噪声下的参数估计，以下是相关的学术论文供参考。

---

## Maximum Correntropy Criterion (MCC)

### 核心论文

1. **Maximum Correntropy Criterion with Variable Center**
   - 作者：Badong Chen, Xin Wang, Yingsong Li, Jose C. Principe
   - 年份：2019
   - arXiv：1904.06501
   - 链接：https://arxiv.org/abs/1904.06501
   - 摘要：提出可变中心的 MCC 扩展版本，核函数中心可以位于任意位置，并提出了一种优化核宽和中心位置的有效方法。

2. **Maximum Correntropy Criterion Regression models with tending-to-zero scale parameters**
   - 作者：Ying Jing, Lianqiang Yang
   - 年份：2021
   - arXiv：2110.12751
   - 链接：https://arxiv.org/abs/2110.12751
   - 摘要：研究 MCC 回归模型在尺度参数趋于零时的渐近学习率，比较了 MCC、Huber 和最小二乘回归的鲁棒性。

3. **Maximum Correntropy Kalman Filter**
   - 作者：Badong Chen, Xi Liu, Haiquan Zhao, Jose C. Principe
   - 年份：2015
   - arXiv：1509.04580
   - 链接：https://arxiv.org/abs/1509.04580
   - 摘要：将 MCC 应用于卡尔曼滤波器，提出在非高斯特别是脉冲噪声下提高鲁棒性的新方法。

4. **Constrained Maximum Correntropy Adaptive Filtering**
   - 作者：Siyuan Peng, Badong Chen, Lei Sun, Zhiping Lin, Wee Ser
   - 年份：2016
   - arXiv：1610.01766
   - 链接：https://arxiv.org/abs/1610.01766
   - 摘要：提出约束 MCC 自适应滤波算法，在重尾脉冲噪声下显著优于 MSE 方法。

---

## Huber 鲁棒估计

### 核心论文

1. **A Statistical Learning Assessment of Huber Regression**
   - 作者：Yunlong Feng, Qiang Wu
   - 年份：2020
   - arXiv：2009.12755
   - 链接：https://arxiv.org/abs/2009.12755
   - 摘要：从统计学习角度评估 Huber 回归，证明了在 (1+ε) 矩条件下的一致收敛率。

2. **Online Updating Huber Robust Regression for Big Data Streams**
   - 作者：Chunbai Tao, Shanshan Wang
   - 年份：2022
   - arXiv：2209.01718
   - 链接：https://arxiv.org/abs/2209.01718
   - 摘要：提出大数据流的在线更新 Huber 鲁棒回归算法，无需存储历史数据。

3. **Logistic-aided Huber M-estimator for robust GNSS positioning**
   - 作者：Zhengdao Li, Penggao Yan, Li-Ta Hsu
   - 年份：2026
   - arXiv：2603.19640
   - 链接：https://arxiv.org/abs/2603.19640
   - 摘要：提出基于 logistic 误差假设的改进 Huber 估计器，用于 GNSS 定位。

---

## 非高斯噪声与脉冲噪声

### 核心论文

1. **Information Measures, Inequalities and Performance Bounds for Parameter Estimation in Impulsive Noise Environments**
   - 作者：Jihad Fahs, Ibrahim Abou-Faycal
   - 年份：2016
   - arXiv：1609.00832
   - 链接：https://arxiv.org/abs/1609.00832
   - 摘要：研究 alpha-stable 噪声环境下的参数估计问题，发展了广义"功率"度和广义 Fisher 信息。

2. **ROSA: Robust Sparse Adaptive Channel Estimation in the presence of impulsive noises**
   - 作者：Guan Gui, Li Xu, Nobuhiro Shimoi
   - 年份：2015
   - arXiv：1503.01105
   - 链接：https://arxiv.org/abs/1503.01105
   - 摘要：研究脉冲噪声环境下的稀疏自适应信道估计，使用 alpha-stable 噪声建模。

3. **Merging the Bernoulli-Gaussian and Symmetric Alpha-Stable Models for Impulsive Noises**
   - 作者：Bin Han, Yang Lu, Kai Wan, Hans D. Schotten
   - 年份：2017
   - arXiv：1710.09171
   - 链接：https://arxiv.org/abs/1710.09171
   - 摘要：证明 Bernoulli-Gaussian 和对称 alpha-stable 模型在一定约束下可以近似相互转换。

---

## 其他相关论文

1. **Regularized maximum correntropy machine**
   - 作者：Jim Jing-Yan Wang et al.
   - 年份：2015
   - arXiv：1501.04282
   - 链接：https://arxiv.org/abs/1501.04282

2. **Robust Principal Component Analysis Based On Maximum Correntropy Power Iterations**
   - 作者：Jean P. Chereau et al.
   - 年份：2019
   - arXiv：1910.11374
   - 链接：https://arxiv.org/abs/1910.11374

3. **Partial Maximum Correntropy Regression for Robust Trajectory Decoding**
   - 作者：Yuanhao Li et al.
   - 年份：2021
   - arXiv：2106.13086
   - 链接：https://arxiv.org/abs/2106.13086

4. **Robust Sparse Reduced Rank Regression in High Dimensions**
   - 作者：Kean Ming Tan et al.
   - 年份：2018
   - arXiv：1810.07913
   - 链接：https://arxiv.org/abs/1810.07913

---

## 阅读建议

- **入门级**：先阅读 2009.12755 (Huber 回归理论分析) 和 2110.12751 (MCC 回归)
- **进阶**：阅读 1609.00832 了解 alpha-stable 噪声的理论基础
- **实践参考**：1509.04580 和 1610.01766 包含 MCC 的实现细节
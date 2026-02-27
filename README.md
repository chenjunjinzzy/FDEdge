# FDEdge Implementation
This repo is an implementation of our paper "**Enhancing QoE in Collaborative Edge Systems with Feedback Diffusion Generative Scheduling**", **Accepted by IEEE Transactions on Mobile Computing**. In this repo, we implement the proposed FDEdge method and baselines in our paper.
> 中文注释：本仓库实现了我们的论文《Enhancing QoE in Collaborative Edge Systems with Feedback Diffusion Generative Scheduling》（已被 IEEE Transactions on Mobile Computing 接收）中的方法。仓库中包含所提出的 FDEdge 方法及论文中的基线方法实现。

## I. FDEdge Framework
we propose the FDEdge method by designing a feedback diffusion model-based DRL framework, which can generate better task-scheduling solutions with multi-step decision-making.
> 中文注释：我们提出了 FDEdge 方法，构建了一个基于反馈扩散模型的深度强化学习（DRL）框架，通过多步决策生成更优的任务调度方案。
<div align=center>
<img src="results/FDEdge_framework.jpg" width="500px">
</div>
The overall architecture of our FDEdge method, in which a Feedback Diffusion Network (FDN) model is designed and is used as the actor integrated into the basic SAC model. For each task arriving at the master node, the scheduler will offload it to a suitable ES for processing by the actor. The history data of task offloading is stored in an experienced pool. The FDN model is trained using the experience pool's history samples. The historical action probability $\boldsymbol{x}_{t,n}$ is recorded or updated in memory for feedback as the input of the diffusion process.
> 中文注释：这是 FDEdge 的整体架构。其中设计了反馈扩散网络（FDN）并将其作为 Actor 融合到基础 SAC 模型中。对于每个到达主节点的任务，调度器通过 Actor 将其卸载到合适的边缘服务器（ES）处理。任务卸载历史会存入经验池，FDN 使用经验池中的历史样本进行训练。历史动作概率 $\boldsymbol{x}_{t,n}$ 会在内存中记录或更新，作为扩散过程的反馈输入。

## II. Actor Structure
The actor structure is a multi-step decision-making process that is designed by an FDN model, a softmax unit, and a sampling unit.
> 中文注释：Actor 结构是一个多步决策过程，由 FDN 模型、softmax 单元和采样单元组成。
<div align=center>
<img src="results/actor_structure.jpg" width="600px">
</div>
The actor structure with proposed FDN model. The actor input are the timestep $I$, potential action probability $\boldsymbol{x}_{t,n,I}$, and system state $\boldsymbol{s}_{t,n}$. The output is the action decision $\boldsymbol{a}_{t,n}$. The historical action probability $\boldsymbol{x}_{t,n,0}$ is stored (or updated) into the array $X_{t}[n]$.
> 中文注释：该图展示了结合所提 FDN 的 Actor 结构。Actor 的输入包括时间步 $I$、潜在动作概率 $\boldsymbol{x}_{t,n,I}$ 和系统状态 $\boldsymbol{s}_{t,n}$；输出为动作决策 $\boldsymbol{a}_{t,n}$。历史动作概率 $\boldsymbol{x}_{t,n,0}$ 会被存入（或更新到）数组 $X_{t}[n]$。

## III. Comparison Performance 
<div align=center>
<img src="results/comparison_performance.jpg" width="350px">
</div>
Our FDEdge method achieves the lowest delay, outperforming 87.57%, 86.37%, 84.22%, 79.93%, 75.81%, and 63.28% compared to the Rand, RR, SAC, DQN, LDQN, and D2SAC methods, respectively, and closely approximates the optimal method's delay. Moreover, our FDEdge converges at episode E = 16, demonstrating 2.50×, 1.25×, and 1.87× faster convergence than SAC, LDQN, and D2SAC, respectively.
> 中文注释：我们提出的 FDEdge 方法获得了最低时延；与 Rand、RR、SAC、DQN、LDQN 和 D2SAC 相比，时延分别降低 87.57%、86.37%、84.22%、79.93%、75.81% 和 63.28%，并且接近最优方法的时延。同时，FDEdge 在训练轮次 E = 16 时收敛，收敛速度分别比 SAC、LDQN 和 D2SAC 快 2.50 倍、1.25 倍和 1.87 倍。

## IV. FDEdge's Code implementation
The code of the FDEdge method mainly includes the following four files: 
> 中文注释：FDEdge 方法的代码主要包含以下四个文件：

- `feedback_diffusion.py`: This file implements the feedback diffusion processing.
> 中文注释：`feedback_diffusion.py`：实现反馈扩散处理流程。

- `edge_environment.py`: This file implements the collaborative edge computing environment that is initialized according to the given parameters in fdedge_main.py. 
> 中文注释：`edge_environment.py`：实现协同边缘计算环境，并根据 `fdedge_main.py` 中给定参数进行初始化。

- `fdsac_model.py`: This file implements the Mulit-Layer Perception (MLP) network, Actor, Target network, Critic network, and Network training processing.
> 中文注释：`fdsac_model.py`：实现多层感知机（MLP）网络、Actor、Target 网络、Critic 网络及网络训练过程。

- `fdedge_main.py`: This file implements the FDEdge algorithm's procedure. In this file, some key environment and model parameters are given. User can set by yourself. For instance, you can set the variable NUM_TASKS = 100 that represents the number of tasks arrived to the master node is in the range [1, 100] at a time slot t.
> 中文注释：`fdedge_main.py`：实现 FDEdge 算法主流程。该文件给出了关键环境与模型参数，用户可自行设置。例如可设置 `NUM_TASKS = 100`，表示在时间槽 `t` 内到达主节点的任务数量范围为 `[1, 100]`。

### Test Usage
User can run the `fdedge_main.py` to achieve the corresponding experimental results.
> 中文注释：用户可运行 `fdedge_main.py` 复现实验结果。
```sh
python3 fdedge_main.py
```

### Install
To run this code, please install some key packages: torch, NumPy, and matplotlib
> 中文注释：运行本代码前，请安装关键依赖包：`torch`、`NumPy` 和 `matplotlib`。

## V. Baselines Implementation
In our paper, we use four baselines: Rand, DQN, SAC, D2SAC, and Opt.
> 中文注释：在本文中，我们使用了四种基线方法：Rand、DQN、SAC、D2SAC 和 Opt。
The baselines are implemented in the Baselines directory.
> 中文注释：这些基线方法的实现位于 `Baselines` 目录中。

(1) Rand baseline: Rand is a traditional heuristic method that randomly selects an ES to process for each task offloading. This method is a classic offloading solution often used as a comparison in edge computing studies.
> 中文注释：(1) Rand 基线：Rand 是一种传统启发式方法，对每个卸载任务随机选择一个 ES 进行处理。该方法是边缘计算研究中常用的经典对比方案。

(2) RR baseline: The Round Robin (RR) [1] method allocates tasks in cyclical order. This method generates favorable scheduling decisions when tasks are well-balanced, but it does not consider the significant differences among tasks.
> 中文注释：(2) RR 基线：轮询（Round Robin, RR）[1] 按循环顺序分配任务。当任务负载较均衡时，该方法能得到较好的调度结果，但不考虑任务之间的显著差异。

(3) DQN baseline: The Deep Q-Network (DQN) [2] is a widely recognized DRL method that has been successfully applied in various domains. In our experiments, we faithfully implement the DQN method for task scheduling as a baseline, ensuring that it uses the same setup and configuration as our proposed method. User can run the `dqn_main.py` to achieve experimental results. 
> 中文注释：(3) DQN 基线：深度 Q 网络（DQN）[2] 是广泛认可且已在多个领域成功应用的 DRL 方法。在实验中，我们按与所提方法一致的配置实现 DQN 任务调度基线，以保证公平对比。用户可运行 `dqn_main.py` 获取实验结果。

(4) SAC baseline: The SAC [3] a state-of-the-art DRL algorithm known for its stability and efficiency in continuous action spaces. We implement SAC for task scheduling as another baseline, maintaining consistency in the experimental setup for a fair comparison. User can run the `sac_main.py` to achieve experimental results.
> 中文注释：(4) SAC 基线：SAC [3] 是一种先进 DRL 算法，以在连续动作空间中的稳定性和效率著称。我们将 SAC 作为另一项任务调度基线，并保持实验设置一致以实现公平比较。用户可运行 `sac_main.py` 获取实验结果。

(5) LDQN baseline: This LDQN [4] method is based on the DQN model integrated with a Long Short-Term Memory (LSTM) network.  This code implementation can refer the [release code](https://github.com/ChangfuXu/Deep-Q-learning-for-mobile-edge-computing).
> 中文注释：(5) LDQN 基线：LDQN [4] 基于 DQN 并结合长短期记忆网络（LSTM）。代码实现可参考其[公开代码](https://github.com/ChangfuXu/Deep-Q-learning-for-mobile-edge-computing)。

(6) D2SAC [5] baseline: D2SAC is the state-of-the-art scheduling method based on the diffusion model. This code implementation can refer the [release code](https://github.com/Lizonghang/AGOD).
> 中文注释：(6) D2SAC [5] 基线：D2SAC 是一种基于扩散模型的先进调度方法。该方法的代码实现可参考其[公开代码](https://github.com/Lizonghang/AGOD)。

(7) Opt baseline: The Opt method selects the best ES for each task by exhaustively evaluating all possible action combinations, representing an upper bound on task scheduling performance in our experiments. However, while it provides the theoretical best solution, it is impractical in real-world scenarios, as it requires prior knowledge of the available computing and network resources for each ES. User can run the `opt_main.py` to achieve experimental results.
> 中文注释：(7) Opt 基线：Opt 通过穷举所有可能动作组合，为每个任务选择最优 ES，在实验中可视为任务调度性能上界。但该方法虽有理论最优性，在真实场景中并不实用，因为需要预先知道每个 ES 的可用计算与网络资源。用户可运行 `opt_main.py` 获取实验结果。

### Install
To run this code, please install some key packages: torch, NumPy, and matplotlib
> 中文注释：运行基线代码同样需要安装关键依赖包：`torch`、`NumPy` 和 `matplotlib`。

# References
[1] R. Beraldi and G. P. Mattia, “Power of random choices made efficient for fog computing,” IEEE Transactions on Cloud Computing, vol. 10, no. 2, pp. 1130–1141, 2022.

[2] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski et al., “Human-level control through deep reinforcement learning,” nature, vol. 518, no. 7540, pp. 529–533, 2015. [Code](https://github.com/LiSir-HIT/Reinforcement-Learning/tree/main/Model/1.%20DQN)

[3] T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, “Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor,” in Proceedings of the 35th International Conference on Machine Learning (PMLR), vol. 80. PMLR, 2018, pp. 1861–1870. [Code](https://github.com/LiSir-HIT/Reinforcement-Learning/tree/main/Model/8.%20SAC_Discrete)

[4] M. Tang and V. W. Wong, “Deep reinforcement learning for task offloading in mobile edge computing systems,” IEEE Transactions on Mobile Computing, vol. 21, no. 6, pp. 1985–1997, 2022. [code](https://github.com/ChangfuXu/Deep-Q-learning-for-mobile-edge-computing)

[5] H. Du, Z. Li, D. Niyato, J. Kang, Z. Xiong, H. Huang, and S. Mao, “Diffusion-based reinforcement learning for edge-enabled ai-generated content services,” IEEE Transactions on Mobile Computing, 2024. [Code](https://github.com/Lizonghang/AGOD)

# Citation
If our method can be used in your paper, please help cite:
> 中文注释：如果你在论文中使用了我们的方法，请引用以下文献：

@article{xu2025enhancing, title={Enhancing QoE in Collaborative Edge Systems with Feedback Diffusion Generative Scheduling}, author={Xu, Changfu and Guo, Jianxiong and Liang, Yuzhu and Zou, Haodong and Zeng, Jiandian and Dai, Haipeng and Jia, Weijia and Cao, Jiannong and Wang, Tian}, journal={IEEE Transactions on Mobile Computing}, year={2025}, publisher={IEEE}}

@article{xu2024dynamic, title={Dynamic Parallel Multi-Server Selection and Allocation in Collaborative Edge Computing}, author={Xu, Changfu and Guo, Jianxiong and Li, Yupeng and Zou, Haodong and Jia, Weijia and Wang, Tian}, journal={IEEE Transactions on Mobile Computing}, year={2024, doi: 10.1109/TMC.2024.3376550.}, publisher={IEEE}}

@inproceedings{xu2024enhancing, title={Enhancing AI-Generated Content Efficiency through Adaptive Multi-Edge Collaboration}, author={Xu, Changfu and Guo, Jianxiong and Zeng, Jiandian and Meng, Shengguang and Chu, Xiaowen and Cao, Jiannong and Wang, Tian}, booktitle={204 IEEE 44th International Conference on Distributed Computing Systems (ICDCS)}, pages={960-970}, year={2024}, publisher={IEEE}}

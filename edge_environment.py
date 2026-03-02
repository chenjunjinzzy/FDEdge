import numpy as np
import collections

import torch
from scipy import stats


class OffloadEnvironment:
    def __init__(self, num_tasks, bit_range, num_BSs, time_slots_, es_capacities):
        """
        中文说明：初始化任务卸载环境。

        参数说明：
        - num_tasks: int，单个时隙内任务数（代码注释中称移动设备数）。
        - bit_range: tuple/list，任务大小范围，格式为 [min_bit, max_bit]，单位通常为 Mbit。
        - num_BSs: int，边缘服务器/基站数量。
        - time_slots_: int，时隙总数。
        - es_capacities: array-like，各 ES 的计算能力，单位为 GHz 或 Gigacycles/s。
        """
        # INPUT DATA
        self.n_tasks = num_tasks  # 中文：任务数（或移动设备数）
        self.n_BSs = num_BSs  # 中文：基站/边缘服务器数量
        self.time_slots = time_slots_  # 中文：时隙数量
        self.state_dim = 2 + self.n_BSs  # 中文：状态维度 = 2 个任务特征 + n_BSs 个队列特征
        self.action_dim = num_BSs  # 中文：动作维度，等于可选 ES 数量
        self.duration = 1  # 中文：每个时隙长度（秒）
        self.ES_capacities = es_capacities  # 中文：各 ES 的计算能力（GHz 或 Gigacycles/s）
        np.random.seed(5)
        self.tran_rate_BSs = np.random.randint(400, 501, size=[self.n_BSs])  # 中文：各 ES 传输速率（Mbits/s）
        # 中文：设置每个任务的计算密度，范围约对应 100~300 Cycles/Mbit
        np.random.seed(1)
        self.comp_density = np.random.uniform(0.1024, 0.3072, size=[self.n_tasks])  # 中文：计算密度（Gigacycles/Mbit）

        # 中文：存放系统内每个时隙到达任务的数据量（bit/Mbit）
        self.tasks_bit = []
        self.min_bit = bit_range[0]  # 中文：任务最小数据量
        self.max_bit = bit_range[1]  # 中文：任务最大数据量

        # 中文：各时隙各 ES 的队列剩余工作量（Gigacycles）
        self.proc_queue_len = np.zeros([self.time_slots + 1, self.n_BSs])  # Gigacycles
        # 中文：当前时隙内，处理到当前任务前累计到队列中的新增工作量（Gigacycles）
        self.proc_queue_bef = np.zeros([self.time_slots + 1, self.n_BSs])  # Gigacycles
        self.wait_delay = 0  # 中文：当前任务的排队等待时延（秒）

        # 中文：潜在动作概率空间，形状 [time_slots, n_tasks, action_dim]
        self.latent_action_prob_space = np.random.normal(size=[self.time_slots, self.n_tasks, self.action_dim])

    def reset_env(self, tasks_bit):
        """
        中文说明：重置环境状态。

        参数说明：
        - tasks_bit: list/ndarray，任务数据量集合，通常按 [时隙][任务索引] 访问。
        """
        self.tasks_bit = tasks_bit  # 中文：重置任务数据
        # 中文：重置各 ES 队列工作量
        self.proc_queue_len = np.zeros([self.time_slots + 1, self.n_BSs])  # Gigacycles
        # 中文：重置当前时隙内累计新增工作量
        self.proc_queue_bef = np.zeros([self.time_slots + 1, self.n_BSs])  # Gigacycles
        self.wait_delay = 0  # 中文：重置等待时延

    def step(self, t, n, action):
        """
        中文说明：在时隙 t 为第 n 个任务执行一次卸载动作，并返回下一状态与奖励。

        参数说明：
        - t: int，当前时隙索引。
        - n: int，当前时隙内任务索引。
        - action: int，选择的 ES 索引（动作）。

        返回值说明：
        - next_state: ndarray，下一状态向量。
        - next_potential_action: ndarray，下一步潜在动作概率向量。
        - reward: float，奖励值（这里定义为 -delay）。
        - delay: float，当前任务总服务时延。
        """
        # 中文：等待时延 = 当前队列剩余工作量 / ES 计算能力
        self.wait_delay = (self.proc_queue_len[t][action] + self.proc_queue_bef[t][action]) / self.ES_capacities[action]
        # 中文：计算任务 n 的“传输时延 + 计算时延”
        tran_comp_delays = (self.tasks_bit[t][n] / self.tran_rate_BSs[action] +
                            self.comp_density[n] * self.tasks_bit[t][n] / self.ES_capacities[action])

        # 中文：总服务时延 = 传输与计算时延 + 等待时延
        delay = tran_comp_delays + self.wait_delay
        reward = - delay  # 中文：奖励定义为时延的相反数（时延越小奖励越高）
        # 中文：把当前任务引入的计算工作量累加到所选 ES 的当前时隙工作量中
        self.proc_queue_bef[t][action] = self.proc_queue_bef[t][action] + self.comp_density[n] * self.tasks_bit[t][n]

        # 中文：构造下一状态与下一潜在动作
        if n == len(self.tasks_bit[t]) - 1:
            # 中文：如果当前是本时隙最后一个任务，则下一状态切到下一时隙第一个任务
            next_state = np.hstack([self.tasks_bit[t + 1][0],
                                    self.comp_density[0] * self.tasks_bit[t+1][0],
                                    self.proc_queue_len[t + 1]])
            next_potential_action = self.latent_action_prob_space[t + 1][0]
        else:
            # 中文：否则下一状态是同一时隙的下一个任务
            next_state = np.hstack([self.tasks_bit[t][n + 1],
                                    self.comp_density[n + 1] * self.tasks_bit[t][n+1],
                                    self.proc_queue_len[t]])
            next_potential_action = self.latent_action_prob_space[t][n + 1]

        return next_state, next_potential_action, reward, delay

    def update_proc_queues(self, t):
        """
        中文说明：在时隙结束时更新所有 ES 到下一时隙的队列工作量。

        参数说明：
        - t: int，当前时隙索引。
        """
        for b_ in range(self.n_BSs):
            # 中文：下一时隙队列 = 上一时隙剩余 + 当前时隙新增 - 当前时隙可处理量；最小为 0
            self.proc_queue_len[t + 1][b_] = np.max(
                [self.proc_queue_len[t][b_] + self.proc_queue_bef[t][b_] - self.ES_capacities[b_] * self.duration, 0])

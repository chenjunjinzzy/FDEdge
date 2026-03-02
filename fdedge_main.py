from edge_environment import OffloadEnvironment
from fdsac_model import *
import matplotlib.pyplot as plt


def FDScheduling_algorithm():
    """
    中文说明：FDEdge 主流程（在线调度 + 经验回放训练）。

    关键参数说明（本函数内定义）：
    - NUM_BSs: 基站/边缘服务器数量（动作空间大小）。
    - NUM_TASKS_max: 每个时隙最多到达任务数。
    - BIT_RANGE: 任务数据量范围 [min_bit, max_bit]（单位 Mbits）。
    - NUM_TIME_SLOTS: 每轮（episode）包含的时隙数。
    - ES_capacity_max: ES 最大计算能力上限（用于随机生成 ES_capacity）。
    - ES_capacity: 各 ES 计算能力数组。
    - actor_lr / critic_lr: Actor/Critic 学习率。
    - alpha: 熵正则温度系数（探索强度）。
    - alpha_lr: 温度参数学习率。
    - episodes: 训练轮数。
    - denoising_steps: 扩散策略去噪步数。
    - hidden_dim: 网络隐藏层维度。
    - gamma: 折扣因子。
    - tau: 目标网络软更新系数。
    - train_buffer_size: 经验回放池容量。
    - batch_size: 每次采样训练批大小。
    - target_entropy: 目标熵。
    - device: 训练设备（GPU/CPU）。
    """
    # 中文：初始化环境参数
    NUM_BSs = 10  # 中文：基站（BS）/边缘服务器（ES）数量
    NUM_TASKS_max = 100  # 中文：主节点每个时隙最多到达任务数
    BIT_RANGE = [10, 40]  # 中文：任务大小范围 [10, 40] Mbits
    NUM_TIME_SLOTS = 100  # 中文：时隙数量
    ES_capacity_max = 50  # 中文：ES 最大计算能力上限
    np.random.seed(2)
    ES_capacity = np.random.randint(10, ES_capacity_max + 1, size=[NUM_BSs])  # 中文：随机生成各 ES 计算能力

    # 中文：初始化 DRL 模型参数
    actor_lr = 1e-4  # 中文：Actor（扩散策略网络）学习率
    critic_lr = 1e-3  # 中文：Critic 学习率
    alpha = 0.05  # 中文：动作熵正则温度系数
    alpha_lr = 3e-4  # 中文：温度参数学习率
    episodes = 100  # 中文：训练轮数
    denoising_steps = 5  # 中文：扩散调度模型的去噪步数
    hidden_dim = 128  # 中文：扩散网络/价值网络隐藏层神经元数
    gamma = 0.95  # 中文：奖励折扣因子
    tau = 0.005  # 中文：目标网络软更新系数
    train_buffer_size = 10000  # 中文：经验池容量
    batch_size = 64  # 中文：经验采样批大小
    target_entropy = -1  # 中文：目标熵参数
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    env = OffloadEnvironment(NUM_TASKS_max, BIT_RANGE, NUM_BSs, NUM_TIME_SLOTS, ES_capacity)  # 中文：创建环境
    agent = FDSAC(env.state_dim, hidden_dim, env.action_dim, actor_lr, critic_lr, alpha, alpha_lr,
                  target_entropy, tau, gamma, denoising_steps, device)  # 中文：初始化智能体
    train_buffer = ReplayBuffer(train_buffer_size)  # 中文：初始化经验回放池

    # 中文：FDSAC 在线任务调度 + 并行网络训练
    average_delays = []  # 中文：记录每轮平均服务时延
    for i_episode in range(episodes):
        # 中文：生成当前轮的任务到达序列（按时隙）
        arrival_tasks = []
        for i in range(env.time_slots):
            # 中文：task_dim 表示该时隙的任务数量（1 到 n_tasks 之间随机）
            task_dim = np.random.randint(1, env.n_tasks + 1)
            # 中文：为该时隙随机生成 task_dim 个任务大小
            arrival_tasks.append(np.random.uniform(env.min_bit, env.max_bit, size=[task_dim]))

        env.reset_env(arrival_tasks)  # 中文：重置环境
        episode_delays = []  # 中文：记录当前轮所有任务的服务时延
        exe_count = 0  # 中文：任务卸载执行计数
        for t in range(env.time_slots - 1):
            # 中文：在线任务调度
            task_set_len = len(env.tasks_bit[t])
            for n in range(task_set_len):
                # 中文：状态向量 = [当前任务大小, 当前任务计算量, 各 ES 当前队列长度]
                state = np.hstack([env.tasks_bit[t][n],
                                   env.comp_density[n] * env.tasks_bit[t][n],
                                   env.proc_queue_len[t]])  # 中文：观测系统状态
                latent_action_probs = env.latent_action_prob_space[t][n]  # 中文：观测潜在动作概率
                action, action_probs = agent.take_action(state, latent_action_probs)  # 中文：Actor 生成卸载动作
                env.latent_action_prob_space[t][n] = action_probs  # 中文：更新潜在动作空间
                next_state, next_latent_action, reward, delay = env.step(t, n, action)  # 中文：执行任务处理
                # 中文：经验字段含义
                # state: 当前状态；action: 当前动作；latent_action_probs: 当前潜在动作
                # reward: 即时奖励；next_state: 下一状态；next_latent_action: 下一潜在动作
                train_buffer.add(state, action, latent_action_probs, reward, next_state, next_latent_action)
                episode_delays.append(delay)  # 中文：记录任务总服务时延
                exe_count = exe_count + 1  # 中文：更新执行计数
            env.update_proc_queues(t)  # 中文：更新所有 ES 到下一时隙的处理队列

            # 中文：并行网络训练（经验池样本足够时）
            # 中文：历史上也可用 exe_count % batch_size 控制训练间隔，这里仅按经验池大小阈值触发
            if train_buffer.size() > 500:
                # 中文：采样一个 batch
                # b_s: states, b_a: actions, b_p: latent_action_probs
                # b_r: rewards, b_ns: next_states, b_np: next_latent_action_probs
                b_s, b_a, b_p, b_r, b_ns, b_np = train_buffer.sample(batch_size)
                transition_dict = {'states': b_s, 'actions': b_a, 'latent_action_probs': b_p,
                                   'rewards': b_r, 'next_states': b_ns, 'next_latent_action_probs': b_np}
                agent.update(transition_dict)  # 中文：更新网络参数

        average_delays.append(np.mean(episode_delays))  # 中文：保存该轮平均时延
        print({'Episode': '%d' % (i_episode + 1), 'average delay': '%.4f' % average_delays[-1]})

    print('============ Finish all tasks offloading and model training with FDEdge method ==========')

    # 中文：保存并绘制“平均时延-训练轮次”曲线
    episodes_list = list(range(len(average_delays)))
    np.savetxt('results/AveDelay_FDEdge_BS' + str(NUM_BSs) +
               '_tasks' + str(NUM_TASKS_max) +
               '_f' + str(ES_capacity_max) +
               '_steps' + str(denoising_steps) +
               '_episode' + str(episodes) + '.csv', average_delays, delimiter=',', fmt='%.4f')
    plt.figure(1)
    plt.plot(episodes_list, average_delays)
    plt.ylabel('Average service delay')  # 中文：纵轴为平均服务时延
    plt.xlabel('Episode')  # 中文：横轴为训练轮次
    plt.savefig('results/AveDelay_FDEdge_BS' + str(NUM_BSs) +
                '_tasks' + str(NUM_TASKS_max) +
                '_f' + str(ES_capacity_max) +
                '_steps' + str(denoising_steps) +
                '_episode' + str(episodes) + '.png')
    plt.close()


if __name__ == '__main__':
    FDScheduling_algorithm()

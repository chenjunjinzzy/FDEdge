import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers import (
    cosine_beta_schedule,
    linear_beta_schedule,
    vp_beta_schedule,
    extract_into_tensor,
    Losses
)


class Diffusion(nn.Module):
    def __init__(self, state_dim, action_dim, model, beta_schedule='linear', denoising_steps=5,
                 loss_type='l1', clip_denoised=False, predict_epsilon=True):
        """
        中文说明：扩散策略模块初始化。

        参数说明：
        - state_dim: int，状态向量维度。
        - action_dim: int，动作维度（离散动作数量）。
        - model: nn.Module，去噪模型（通常为策略网络），输入 (x_t, t, state)。
        - beta_schedule: str，beta 调度类型，可选 'linear'/'cosine'/'vp'。
        - denoising_steps: int，反向去噪步数 T。
        - loss_type: str，训练损失类型（在 Losses 字典中查找）。
        - clip_denoised: bool，是否对重建结果裁剪到 [-1, 1]。
        - predict_epsilon: bool，True 表示模型预测噪声 epsilon；False 表示直接预测 x0。
        """
        super(Diffusion, self).__init__()

        # 中文：记录基本维度与网络
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model = model

        # 中文：根据配置选择 beta 调度策略
        if beta_schedule == 'linear':
            betas = linear_beta_schedule(denoising_steps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(denoising_steps)
        elif beta_schedule == 'vp':
            betas = vp_beta_schedule(denoising_steps)

        # 中文：alpha 及其累计乘积
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        # 中文：扩散过程超参数
        self.n_timesteps = int(denoising_steps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        # 中文：将常量注册为 buffer，便于自动迁移到 device 且不参与梯度更新
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # 中文：前向扩散 q(x_t | x_{t-1}) 及相关公式中的系数
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # 中文：后验分布 q(x_{t-1} | x_t, x_0) 的方差
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        # 中文：链起点后验方差可能接近 0，log 前进行裁剪避免数值问题
        self.register_buffer('posterior_log_variance_clipped',
                             torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                             betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        self.loss_fn = Losses[loss_type]()

    # def predict_start_from_noise(self, x_t, t, noise):
    #     """
    #         if self.predict_epsilon, model output is (scaled) noise;
    #         otherwise, model predicts x0 directly
    #     """
    #     if self.predict_epsilon:
    #         return (
    #                 extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
    #                 extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
    #         )
    #     else:
    #         return noise

    def predict_start_from_noise(self, x_t, t, noise):
        """
        中文说明：根据 x_t 与预测噪声重建 x0。

        参数说明：
        - x_t: Tensor，扩散第 t 步的样本。
        - t: Tensor，时间步索引（batch 维）。
        - noise: Tensor，模型预测噪声。

        返回值：
        - Tensor，重建得到的 x0。
        """
        return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_start_from_t_v(self, x_t, t, noise):
        """
        中文说明：兼容两种预测目标（预测噪声或直接预测 x0）。

        参数说明：
        - x_t: Tensor，扩散第 t 步样本。
        - t: Tensor，时间步索引。
        - noise: Tensor，模型输出（可能是噪声也可能是 x0）。

        返回值：
        - Tensor，若 predict_epsilon=True 则返回重建 x0；否则直接返回 noise（即 x0）。
        """
        if self.predict_epsilon:
            return (
                    extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                    extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise


    def q_posterior(self, x_start, x_t, t):
        """
        中文说明：计算后验 q(x_{t-1} | x_t, x_0) 的均值与方差。

        参数说明：
        - x_start: Tensor，重建的 x0。
        - x_t: Tensor，当前步样本。
        - t: Tensor，时间步索引。

        返回值：
        - posterior_mean: Tensor，后验均值。
        - posterior_variance: Tensor，后验方差。
        - posterior_log_variance_clipped: Tensor，后验对数方差（裁剪后）。
        """
        posterior_mean = (
                extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, s):
        """
        中文说明：反向采样中，估计 p(x_{t-1}|x_t, s) 的均值和方差。

        参数说明：
        - x: Tensor，当前 x_t。
        - t: Tensor，当前时间步。
        - s: Tensor，条件状态 state。
        """
        x_recon = self.predict_start_from_noise(x, t=t, noise=self.model(x, t, s))
        if self.clip_denoised:
            x_recon.clamp_(-1, 1)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    def p_sample(self, x, t, s):
        """
        中文说明：执行一次反向去噪采样（t -> t-1）。

        参数说明：
        - x: Tensor，当前 x_t。
        - t: Tensor，当前时间步。
        - s: Tensor，条件状态。
        """
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s)
        probs = torch.randn_like(x)
        # probs = x
        # 中文：t=0 时不再注入噪声
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * probs

    # def p_sample_loop(self, state, shape):
    #     device = self.betas.device
    #     batch_size = shape[0]
    #     x = torch.randn(shape, device=device)
    #     for i in reversed(range(0, self.n_timesteps)):
    #         timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
    #         x = self.p_sample(x, timesteps, state)
    #     return x

    def p_sample_loop(self, state, latent_action_probs):
        """
        中文说明：执行完整反向去噪链，得到动作 logits。

        参数说明：
        - state: Tensor，条件状态，形状通常为 [B, state_dim]。
        - latent_action_probs: Tensor，潜在动作概率输入，当前实现主要用于对齐采样形状。
        """
        device = self.betas.device
        batch_size = state.shape[0]
        # x = torch.randn(batch_size, self.action_dim, device=device)
        # x = latent_action_probs
        # 中文：当前实现从高斯噪声开始反向去噪
        x = torch.randn_like(latent_action_probs)
        for i in reversed(range(0, self.n_timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, timesteps, state)
        return x

    # def sample(self, state, *args, **kwargs):
    #     batch_size = state.shape[0]
    #     shape = (batch_size, self.action_dim)
    #     action = self.p_sample_loop(state, shape, *args, **kwargs)
    #     return F.softmax(action, dim=-1)

    def sample(self, state, latent_action_probs, *args, **kwargs):
        """
        中文说明：采样动作分布。

        参数说明：
        - state: Tensor，状态输入。
        - latent_action_probs: Tensor，潜在动作概率输入。
        - *args, **kwargs: 透传参数（保留扩展接口）。

        返回值：
        - Tensor，softmax 后的动作概率。
        """
        action = self.p_sample_loop(state, latent_action_probs, *args, **kwargs)
        return F.softmax(action, dim=-1)

    def q_sample(self, x_start, t, noise=None):
        """
        中文说明：前向扩散采样 q(x_t | x_0)。

        参数说明：
        - x_start: Tensor，原始样本 x0。
        - t: Tensor，时间步索引。
        - noise: Tensor/None，外部噪声；None 时内部随机生成。
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
                extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
        return sample

    def p_losses(self, x_start, state, t, weights=1.0):
        """
        中文说明：单步训练损失计算。

        参数说明：
        - x_start: Tensor，训练目标（动作概率/动作表示）。
        - state: Tensor，条件状态。
        - t: Tensor，随机采样时间步。
        - weights: float/Tensor，损失权重。
        """
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_recon = self.model(x_noisy, t, state)
        assert noise.shape == x_recon.shape
        if self.predict_epsilon:
            return self.loss_fn(x_recon, noise, weights)
        else:
            return self.loss_fn(x_recon, x_start, weights)

    def loss(self, x, state, weights=1.0):
        """
        中文说明：扩散训练总入口，随机采样 t 并调用 p_losses。

        参数说明：
        - x: Tensor，目标样本。
        - state: Tensor，条件状态。
        - weights: float/Tensor，损失权重。
        """
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        return self.p_losses(x, state, t, weights)

    def forward(self, state, latent_action_probs, *args, **kwargs):
        """
        中文说明：前向接口，等价于 sample。

        参数说明：
        - state: Tensor，状态输入。
        - latent_action_probs: Tensor，潜在动作概率输入。
        """
        return self.sample(state, latent_action_probs, *args, **kwargs)

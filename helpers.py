import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        """
        中文说明：正弦位置编码（用于扩散时间步嵌入）。

        参数说明：
        - dim: int，输出嵌入维度。
        """
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """
        中文说明：将时间步张量映射为正弦/余弦嵌入。

        参数说明：
        - x: Tensor，形状通常为 [B] 的时间步索引/标量。

        返回值：
        - emb: Tensor，形状 [B, dim] 的位置编码。
        """
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def extract_into_tensor(a, t, x_shape):
    """
    中文说明：按时间步索引从系数向量中提取值，并广播到目标形状。

    参数说明：
    - a: Tensor，长度为 T 的系数表（如 betas 或 alphas 相关系数）。
    - t: Tensor，时间步索引，形状通常为 [B]。
    - x_shape: tuple/list，目标张量形状（用于确定广播维度）。

    返回值：
    - Tensor，形状 [B, 1, 1, ...]，可与目标张量按元素运算。
    """
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps, s=0.008, dtype=torch.float32):
    """
    中文说明：余弦 beta 调度。

    参数说明：
    - timesteps: int，扩散总步数 T。
    - s: float，余弦调度平滑项。
    - dtype: torch.dtype，返回张量数据类型。

    返回值：
    - Tensor，长度为 T 的 beta 序列。
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas_clipped = np.clip(betas, a_min=0, a_max=0.999)
    return torch.tensor(betas_clipped, dtype=dtype)


def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=2e-2, dtype=torch.float32):
    """
    中文说明：线性 beta 调度。

    参数说明：
    - timesteps: int，扩散总步数 T。
    - beta_start: float，起始 beta。
    - beta_end: float，结束 beta。
    - dtype: torch.dtype，返回张量数据类型。
    """
    betas = np.linspace(
        beta_start, beta_end, timesteps
    )
    return torch.tensor(betas, dtype=dtype)


def vp_beta_schedule(timesteps, dtype=torch.float32):
    """
    中文说明：VP（Variance Preserving）形式的 beta 调度。

    参数说明：
    - timesteps: int，扩散总步数 T。
    - dtype: torch.dtype，返回张量数据类型。
    """
    t = np.arange(1, timesteps + 1)
    b_max = 10.
    b_min = 0.1
    alpha = np.exp(-b_min / timesteps - 0.5 * (b_max - b_min) * (2 * t - 1) / timesteps ** 2)
    betas = 1 - alpha
    return torch.tensor(betas, dtype=dtype)


class WeightedLoss(nn.Module):

    def __init__(self):
        """
        中文说明：加权损失基类。
        """
        super().__init__()

    def forward(self, pred, targ, weights=1.0):
        """
        中文说明：计算加权后的平均损失。

        参数说明：
        - pred: Tensor，预测值。
        - targ: Tensor，目标值。
        - weights: float/Tensor，逐元素权重或标量权重。
        """
        loss = self._loss(pred, targ)
        weighted_loss = (loss * weights).mean()
        return weighted_loss


class WeightedL1(WeightedLoss):

    def _loss(self, predict_values, target_values):
        """
        中文说明：L1 逐元素损失。
        """
        return torch.abs(predict_values - target_values)


class WeightedL2(WeightedLoss):

    def _loss(self, predict_values, target_values):
        """
        中文说明：L2（MSE）逐元素损失。
        """
        return F.mse_loss(predict_values, target_values, reduction='none')


Losses = {
    'l1': WeightedL1,
    'l2': WeightedL2
}

class EMA:

    def __init__(self, beta):
        """
        中文说明：指数滑动平均（EMA）工具。

        参数说明：
        - beta: float，滑动系数，越接近 1 越平滑。
        """
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        """
        中文说明：用当前模型参数更新 EMA 模型参数。

        参数说明：
        - ma_model: nn.Module，EMA 模型（被更新）。
        - current_model: nn.Module，当前训练模型（提供新参数）。
        """
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        """
        中文说明：计算 EMA 更新值。

        参数说明：
        - old: Tensor/None，旧参数。
        - new: Tensor，新参数。
        """
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

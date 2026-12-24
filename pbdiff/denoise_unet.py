# -----------------------------------------------------------------------------------
# 参考实现：
# iddpm: https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/unet.py
# -----------------------------------------------------------------------------------

from abc import abstractmethod
import math
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from .pclcg import PCLCGBlock


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + th.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self):
        return f'drop_prob={self.drop_prob:.4f}'


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)

def normalization(channels):
    """
    构建一个标准归一化层。

    :param channels: 输入通道数。
    :return: 用于归一化的 nn.Module。
    """
    return GroupNorm32(32, channels)

def zero_module(module):
    """
    保持模块参数不做清零处理。
    """
    # for p in module.parameters():
    #     p.detach().zero_()
    return module

def conv_nd(dims, *args, **kwargs):
    """
    创建 1D、2D 或 3D 卷积模块。
    """
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


def linear(*args, **kwargs):
    """
    创建线性层模块。
    """
    return nn.Linear(*args, **kwargs)


def avg_pool_nd(dims, *args, **kwargs):
    """
    创建 1D、2D 或 3D 平均池化模块。
    """
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    elif dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    elif dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")

def timestep_embedding(timesteps, dim, max_period=10000):
    """
    创建正弦形式的时间步嵌入。

    :param timesteps: 形状为一维的 Tensor，包含 N 个时间步索引，
                      每个批次元素对应一个，可为小数。
    :param dim: 输出维度。
    :param max_period: 控制嵌入允许的最低频率。
    :return: 形状为 [N x dim] 的位置嵌入张量。
    """
    half = dim // 2
    freqs = th.exp(
        -math.log(max_period) * th.arange(start=0, end=half, dtype=th.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def _safe_interpolate(x, *args, **kwargs):
    if x.is_cuda and x.dtype == th.bfloat16:
        out = F.interpolate(x.float(), *args, **kwargs)
        return out.to(dtype=x.dtype)
    return F.interpolate(x, *args, **kwargs)


class TimestepBlock(nn.Module):
    """
    前向时以时间步嵌入作为第二个参数的模块基类。
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        在给定时间步嵌入 `emb` 时，对输入 `x` 应用当前模块。
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    顺序容器，会把时间步嵌入作为额外输入传给支持该参数的子模块。
    """

    def forward(self, x, emb, correction_prior=None):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            elif isinstance(layer, PCLCGBlock):
                x = layer(x, correction_prior=correction_prior)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    带可选卷积的上采样层。

    :param channels: 输入与输出的通道数。
    :param use_conv: 是否在上采样后追加卷积。
    :param dims: 信号维度，可为 1D、2D 或 3D；若为 3D，仅对后两个空间维
                 执行上采样。
    """

    def __init__(self, channels, use_conv, dims=2):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, channels, channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = _safe_interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = _safe_interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    带可选卷积的下采样层。

    :param channels: 输入与输出的通道数。
    :param use_conv: 是否使用卷积完成下采样。
    :param dims: 信号维度，可为 1D、2D 或 3D；若为 3D，仅对后两个空间维
                 执行下采样。
    """

    def __init__(self, channels, use_conv, dims=2):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(dims, channels, channels, 3, stride=stride, padding=1)
        else:
            self.op = avg_pool_nd(stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    可选通道变换的残差块。

    :param channels: 输入通道数。
    :param emb_channels: 时间步嵌入通道数。
    :param dropout: dropout 比例。
    :param out_channels: 指定时表示输出通道数。
    :param use_conv: 若为 True 且指定了 out_channels，则跳连分支使用
        空间卷积，而不是更小的 1x1 卷积来调整通道数。
    :param dims: 信号维度，可为 1D、2D 或 3D。
    :param use_checkpoint: 若为 True，则在该模块上启用梯度检查点。
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        drop_path=0.,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_scale_shift_norm = use_scale_shift_norm
        self.use_checkpoint = bool(use_checkpoint)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def _forward_impl(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        h = self.drop_path(h)
        return self.skip_connection(x) + h

    def forward(self, x, emb):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, emb, use_reentrant=False)
        return self._forward_impl(x, emb)


class AttentionBlock(nn.Module):
    """
    允许空间位置彼此建立注意力的模块。

    最初移植自下述实现，并适配到 N 维场景：
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(self, channels, num_heads=1, use_checkpoint=False):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.use_checkpoint = bool(use_checkpoint)

        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        self.attention = QKVAttention()
        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def _forward_impl(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b * self.num_heads, -1, qkv.shape[2])
        h = self.attention(qkv)
        h = h.reshape(b, -1, h.shape[-1])
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class QKVAttention(nn.Module):
    """
    执行 QKV 注意力计算的模块。
    """

    def forward(self, qkv):
        """
        执行 QKV 注意力计算。

        :param qkv: 形状为 [N x (C * 3) x T] 的张量，包含 Q、K、V。
        :return: 经过注意力后的 [N x C x T] 张量。
        """
        ch = qkv.shape[1] // 3
        q, k, v = th.split(qkv, ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        return th.einsum("bts,bcs->bct", weight, v)

    @staticmethod
    def count_flops(model, _x, y):
        """
        为 `thop` 提供的 FLOPs 统计函数，用于计算注意力层的运算量。

        用法示例：
            macs, params = thop.profile(
                model,
                inputs=(inputs, timestamps),
                custom_ops={QKVAttention: QKVAttention.count_flops},
            )
        """
        b, c, *spatial = y[0].shape
        num_spatial = int(np.prod(spatial))
        # 这里包含两次同量级矩阵乘法：
        # 第一次计算注意力权重，第二次完成 value 向量加权汇聚。
        matmul_ops = 2 * b * (num_spatial ** 2) * c
        model.total_ops += th.DoubleTensor([matmul_ops])


class ContextCrossAttentionBlock(nn.Module):
    """用外部上下文 token 调制 2D 特征图的轻量 cross-attention。"""

    def __init__(self, channels, context_dim=None, num_heads=4, use_checkpoint=False):
        super().__init__()
        self.channels = int(channels)
        self.context_dim = int(context_dim or channels)
        self.num_heads = int(num_heads)
        self.use_checkpoint = bool(use_checkpoint)
        self.norm = normalization(self.channels)
        self.ctx_norm = nn.LayerNorm(self.context_dim)
        self.to_q = nn.Linear(self.channels, self.channels)
        self.to_k = nn.Linear(self.context_dim, self.channels)
        self.to_v = nn.Linear(self.context_dim, self.channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.channels,
            num_heads=self.num_heads,
            batch_first=True,
        )
        self.proj = zero_module(nn.Linear(self.channels, self.channels))

    def _forward_impl(self, x, context_tokens):
        if context_tokens is None or context_tokens.numel() == 0:
            return x
        b, c, h, w = x.shape
        q = self.norm(x).reshape(b, c, h * w).transpose(1, 2)
        ctx = self.ctx_norm(context_tokens)
        q = self.to_q(q)
        k = self.to_k(ctx)
        v = self.to_v(ctx)
        attn_out, _ = self.attn(q, k, v, need_weights=False)
        attn_out = self.proj(attn_out).transpose(1, 2).reshape(b, c, h, w)
        return x + attn_out

    def forward(self, x, context_tokens=None):
        if context_tokens is None:
            return x
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, context_tokens, use_reentrant=False)
        return self._forward_impl(x, context_tokens)


class DenoiseUNet(nn.Module):
    """
    带注意力与时间步嵌入的完整 UNet。

    :param in_channels: 输入张量通道数。
    :param model_channels: 模型基础通道数。
    :param out_channels: 输出张量通道数。
    :param num_res_blocks: 每次下采样阶段包含的残差块数量。
    :param attention_resolutions: 触发注意力的下采样倍率集合，可为 set、
        list 或 tuple。例如包含 4 时，表示在 4 倍下采样尺度上启用注意力。
    :param dropout: dropout 概率。
    :param channel_mult: UNet 各层级的通道倍率。
    :param conv_resample: 若为 True，则在上采样与下采样中使用可学习卷积。
    :param dims: 信号维度，可为 1D、2D 或 3D。
    :param num_heads: 每个注意力层的头数。
    :param num_heads_upsample: 解码阶段的注意力头数；为 -1 时继承 `num_heads`。
    :param learn_time_embd: 是否使用可学习的时间步嵌入。
    :param return_logits: 是否跳过输出层并直接返回中间特征。
    :param use_scale_shift_norm: 是否启用 scale-shift 归一化。
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_strides,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_heads=1,
        num_heads_upsample=-1,
        num_timesteps=6,
        learn_time_embd=False,
        return_logits=False,
        use_scale_shift_norm=False,
        use_checkpoint=False,
        attention_type='self-attention',
        enable_context_cross_attn=False,
        context_dim=None,
        context_num_heads=4,
        pclcg_prior_channels=8,
        pclcg_strip_kernel=9,
        feedback_channels=0,
        drop_path_rate=0.0,
    ):
        super().__init__()
        if num_heads_upsample == -1:
            num_heads_upsample = num_heads
        
        self.return_logits = return_logits

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_strides
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_heads = num_heads
        self.num_heads_upsample = num_heads_upsample
        self.num_timesteps = num_timesteps
        self.use_checkpoint = bool(use_checkpoint)
        self.attention_type = str(attention_type)
        self.enable_context_cross_attn = bool(enable_context_cross_attn)
        self.context_dim = int(context_dim or model_channels)
        self.context_num_heads = int(context_num_heads)
        self.pclcg_prior_channels = int(pclcg_prior_channels)
        self.pclcg_strip_kernel = int(pclcg_strip_kernel)
        self.feedback_channels = int(max(0, feedback_channels))
        self.max_ds = 2 ** (len(channel_mult) - 1)
        self.drop_path_rate = float(drop_path_rate)
        self._dp_rates = self._build_dp_rates() if self.drop_path_rate > 0 else []
        self._dp_idx = 0

        if self.attention_type not in {'self-attention', 'pclcg'}:
            raise ValueError(f'Unsupported attention_type: {self.attention_type}')

        time_embed_dim = model_channels * 4
        self.learn_time_embd = learn_time_embd
        if learn_time_embd:
            self.time_embed = nn.Embedding(num_timesteps, time_embed_dim)
        else:
            self.time_embed = nn.Sequential(
                linear(model_channels, time_embed_dim),
                nn.SiLU(),
                linear(time_embed_dim, time_embed_dim))


        self.input_blocks = nn.ModuleList()
        self.input_blocks.append(TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, stride=1, padding=1),))
        self.down_chs = []

        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_scale_shift_norm=use_scale_shift_norm,
                        use_checkpoint=self.use_checkpoint,
                        drop_path=self._next_dp_rate(),
                    )
                ]
                ch = mult * model_channels
                if ds in attention_strides:
                    layers.append(
                        self._build_attention_block(
                            ch,
                            num_heads=num_heads,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                self.input_blocks.append(
                    TimestepEmbedSequential(Downsample(ch, conv_resample, dims=dims))
                )
                input_block_chans.append(ch)
                ds *= 2
                self.down_chs.append(ch)

        middle_layers = [
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_scale_shift_norm=use_scale_shift_norm,
                use_checkpoint=self.use_checkpoint,
                drop_path=self._next_dp_rate(),
            )
        ]
        if ds in attention_strides:
            middle_layers.append(self._build_attention_block(ch, num_heads=num_heads))
        middle_layers.append(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_scale_shift_norm=use_scale_shift_norm,
                use_checkpoint=self.use_checkpoint,
                drop_path=self._next_dp_rate(),
            )
        )
        self.middle_block = TimestepEmbedSequential(*middle_layers)
        self.middle_context_block = ContextCrossAttentionBlock(
            ch,
            context_dim=self.context_dim,
            num_heads=self.context_num_heads,
            use_checkpoint=self.use_checkpoint,
        ) if self.enable_context_cross_attn else None

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                layers = [
                    ResBlock(
                        ch + input_block_chans.pop(),
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_scale_shift_norm=use_scale_shift_norm,
                        use_checkpoint=self.use_checkpoint,
                        drop_path=self._next_dp_rate(),
                    )
                ]
                ch = model_channels * mult
                if ds in attention_strides:
                    layers.append(
                        self._build_attention_block(
                            ch,
                            num_heads=num_heads_upsample,
                        )
                    )
                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, conv_resample, dims=dims))
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
        self.output_context_block = ContextCrossAttentionBlock(
            ch,
            context_dim=self.context_dim,
            num_heads=self.context_num_heads,
            use_checkpoint=self.use_checkpoint,
        ) if self.enable_context_cross_attn else None

        self.feedback_proj = conv_nd(
            dims,
            self.feedback_channels,
            model_channels,
            3,
            padding=1,
        ) if self.feedback_channels > 0 else None

        if not return_logits:                
            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)))

    @staticmethod
    def _collect_context_tokens(feat: th.Tensor) -> th.Tensor:
        pooled_1 = F.adaptive_avg_pool2d(feat, output_size=1).flatten(2).transpose(1, 2)
        pooled_2 = F.adaptive_avg_pool2d(feat, output_size=2).flatten(2).transpose(1, 2)
        return th.cat([pooled_1, pooled_2], dim=1)

    def _build_dp_rates(self):
        n_levels = len(self.channel_mult)
        nr = self.num_res_blocks
        total = n_levels * nr + 2 + n_levels * (nr + 1)
        return [self.drop_path_rate * i / max(total - 1, 1) for i in range(total)]

    def _next_dp_rate(self):
        if not self._dp_rates:
            return 0.
        rate = self._dp_rates[self._dp_idx]
        self._dp_idx += 1
        return rate

    def _build_attention_block(self, channels, num_heads):
        if self.attention_type == 'pclcg':
            return PCLCGBlock(
                channels=channels,
                prior_channels=self.pclcg_prior_channels,
                strip_kernel=self.pclcg_strip_kernel,
                use_checkpoint=self.use_checkpoint,
            )
        return AttentionBlock(
            channels,
            num_heads=num_heads,
            use_checkpoint=self.use_checkpoint,
        )

    def forward(
        self,
        x,
        timesteps,
        context_tokens=None,
        feedback_map=None,
        correction_prior=None,
        return_features=False,
    ):
        """
        对一个输入批次执行前向计算。

        :param x: 形状为 [N x C x ...] 的输入张量。
        :param timesteps: 一维时间步张量。
        :return: 形状为 [N x C x ...] 的输出张量。
        """
        hs = []
        if self.learn_time_embd:
            emb = self.time_embed(timesteps)
        else:
            emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        h = x
        for block_idx, module in enumerate(self.input_blocks):
            h = module(h, emb, correction_prior=correction_prior)
            if block_idx == 0 and self.feedback_proj is not None and feedback_map is not None:
                feedback = feedback_map
                if feedback.shape[-2:] != h.shape[-2:]:
                    feedback = _safe_interpolate(
                        feedback, size=h.shape[-2:], mode='bilinear', align_corners=False
                )
                h = h + self.feedback_proj(feedback.to(dtype=h.dtype))
            hs.append(h)
        h = self.middle_block(h, emb, correction_prior=correction_prior)
        if self.middle_context_block is not None and context_tokens is not None:
            h = self.middle_context_block(h, context_tokens=context_tokens)
        middle_feat = h
        for block_idx, module in enumerate(self.output_blocks):
            cat_in = th.cat([h, hs.pop()], dim=1)
            h = module(cat_in, emb, correction_prior=correction_prior)
        if self.output_context_block is not None and context_tokens is not None:
            h = self.output_context_block(h, context_tokens=context_tokens)
        logits = self.out(h)
        if not return_features:
            return logits
        aux = {
            'middle_feat': middle_feat,
            'context_tokens': self._collect_context_tokens(middle_feat),
            'decoder_feat': h,
        }
        return logits, aux

# Modified from https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

import glob
import json
import math
import os
import types
import warnings
from typing import Any, Dict, Optional, Union,Tuple

import numpy as np
import torch
import torch.cuda.amp as amp
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.single_file_model import FromOriginalModelMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import is_torch_version, logging
from torch import nn
from diffusers.models.embeddings import PixArtAlphaTextProjection, TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed
from ..dist import (get_sequence_parallel_rank,
                    get_sequence_parallel_world_size, get_sp_group,
                    usp_attn_forward, xFuserLongContextAttention)
from ..utils import cfg_skip
from .attention_utils import attention
from .cache_utils import TeaCache
from .wan_camera_adapter import SimpleAdapter
import pdb
from diffusers.models.attention_processor import Attention
import torch.nn.functional as F

class WanAttnProcessor2_0:
    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

        

        def apply_rotary_emb(hidden_states: torch.Tensor, freqs: torch.Tensor):
            
            x_rotated = torch.view_as_complex(hidden_states.to(torch.float64).unflatten(3, (-1, 2)))
            x_out = torch.view_as_real(x_rotated * freqs).flatten(3, 4)
            return x_out.type_as(hidden_states)
        
        query = apply_rotary_emb(query, rotary_emb)
        key = apply_rotary_emb(key, rotary_emb)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


# modified from https://github.com/thu-ml/RIFLEx/blob/main/riflex_utils.py
@amp.autocast(enabled=False)
def get_1d_rotary_pos_embed_riflex(
    pos: Union[np.ndarray, int],
    dim: int,
    theta: float = 10000.0,
    use_real=False,
    k: Optional[int] = None,
    L_test: Optional[int] = None,
    L_test_scale: Optional[int] = None,
):
    """
    RIFLEx: Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim' and the end
    index 'end'. The 'theta' parameter scales the frequencies. The returned tensor contains complex values in complex64
    data type.

    Args:
        dim (`int`): Dimension of the frequency tensor.
        pos (`np.ndarray` or `int`): Position indices for the frequency tensor. [S] or scalar
        theta (`float`, *optional*, defaults to 10000.0):
            Scaling factor for frequency computation. Defaults to 10000.0.
        use_real (`bool`, *optional*):
            If True, return real part and imaginary part separately. Otherwise, return complex numbers.
        k (`int`, *optional*, defaults to None): the index for the intrinsic frequency in RoPE
        L_test (`int`, *optional*, defaults to None): the number of frames for inference
    Returns:
        `torch.Tensor`: Precomputed frequency tensor with complex exponentials. [S, D/2]
    """
    assert dim % 2 == 0

    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)  # type: ignore  # [S]

    freqs = 1.0 / torch.pow(theta,
        torch.arange(0, dim, 2).to(torch.float64).div(dim))

    # === Riflex modification start ===
    # Reduce the intrinsic frequency to stay within a single period after extrapolation (see Eq. (8)).
    # Empirical observations show that a few videos may exhibit repetition in the tail frames.
    # To be conservative, we multiply by 0.9 to keep the extrapolated length below 90% of a single period.
    if k is not None:
        freqs[k-1] = 0.9 * 2 * torch.pi / L_test
    # === Riflex modification end ===
    if L_test_scale is not None:
        freqs[k-1] = freqs[k-1] / L_test_scale

    freqs = torch.outer(pos, freqs)  # type: ignore   # [S, D/2]
    if use_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1).float()  # [S, D]
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1).float()  # [S, D]
        return freqs_cos, freqs_sin
    else:
        # lumina
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64     # [S, D/2]
        return freqs_cis


# Similar to diffusers.pipelines.hunyuandit.pipeline_hunyuandit.get_resize_crop_region_for_grid
def get_resize_crop_region_for_grid(src, tgt_width, tgt_height):
    tw = tgt_width
    th = tgt_height
    h, w = src
    r = h / w
    if r > (th / tw):
        resize_height = th
        resize_width = int(round(th / h * w))
    else:
        resize_width = tw
        resize_height = int(round(tw / w * h))

    crop_top = int(round((th - resize_height) / 2.0))
    crop_left = int(round((tw - resize_width) / 2.0))

    return (crop_top, crop_left), (crop_top + resize_height, crop_left + resize_width)


@amp.autocast(enabled=False)
@torch.compiler.disable()
def rope_apply(x, grid_sizes, freqs, t_offset=0):
    """
    Apply rotary position embedding.
    
    Args:
        x: input tensor
        grid_sizes: (F, H, W) grid sizes
        freqs: precomputed frequency tensor
        t_offset: time dimension offset for position encoding (default 0)
                  e.g., t_offset=0 uses positions 0~F-1
                        t_offset=F uses positions F~2F-1
    """
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(
            seq_len, n, -1, 2))
        # 使用 t_offset 来选取时间维度的位置编码: t_offset ~ t_offset+f
        freqs_i = torch.cat([
            freqs[0][t_offset:t_offset+f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).to(x.dtype)


def rope_apply_qk(q, k, grid_sizes, freqs, t_offset=0):
    q = rope_apply(q, grid_sizes, freqs, t_offset=t_offset)
    k = rope_apply(k, grid_sizes, freqs, t_offset=t_offset)
    return q, k


def rope_apply_multi_segment(x_list, grid_sizes_list, freqs, t_offsets):
    """
    Apply rotary position embedding to multiple segments with different time offsets.
    
    Args:
        x_list: list of input tensors, each [B, L, n, d]
        grid_sizes_list: list of (F, H, W) grid sizes for each segment
        freqs: precomputed frequency tensor
        t_offsets: list of time offsets for each segment
                   e.g., [0, t, 2t] for hidden_states, cond_video, cond_image
    
    Returns:
        list of tensors with rope applied
    """
    outputs = []
    for x, grid_sizes, t_offset in zip(x_list, grid_sizes_list, t_offsets):
        out = rope_apply(x, grid_sizes, freqs, t_offset=t_offset)
        outputs.append(out)
    return outputs


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, t=0, cond_t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            extra_inputs: Optional list of extra tensors to add (each [B, L, C])
                          e.g., [cond_video_emb, cond_image_emb]
            extra_grid_sizes: Optional list of grid_sizes for each extra input
            extra_t_offsets: Optional list of time offsets for each extra input
                            e.g., [F, 2F] means cond_video uses pos F~2F-1, cond_image uses 2F~3F-1
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x.to(dtype))).view(b, s, n, d)
            k = self.norm_k(self.k(x.to(dtype))).view(b, s, n, d)
            v = self.v(x.to(dtype)).view(b, s, n, d)
            return q, k, v
        

        

        q, k, v = qkv_fn(x)
        # q = apply_rotary_emb(q, rotary_emb)
        # k = apply_rotary_emb(k, rotary_emb)
        
        # Apply rope to main input (t_offset=0)
        q, k = rope_apply_qk(q, k, grid_sizes, freqs)
        


        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v=v.to(dtype),
            k_lens=seq_lens,
            window_size=self.window_size)
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)

        # compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img.to(dtype))).view(b, -1, n, d)
        v_img = self.v_img(context_img.to(dtype)).view(b, -1, n, d)

        img_x = attention(
            q.to(dtype), 
            k_img.to(dtype), 
            v_img.to(dtype), 
            k_lens=None
        )
        img_x = img_x.to(dtype)
        # compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):
    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        # compute attention
        x = attention(q.to(dtype), k.to(dtype), v.to(dtype), k_lens=context_lens)
        # output
        x = x.flatten(2)
        x = self.o(x.to(dtype))
        return x


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
    'cross_attn': WanCrossAttention,
}


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        # self.self_attn = Attention(
        #     query_dim=dim,
        #     heads=num_heads,
        #     kv_heads=num_heads,
        #     dim_head=dim // num_heads,
        #     qk_norm=qk_norm,
        #     eps=eps,
        #     bias=True,
        #     cross_attention_dim=None,
        #     out_bias=True,
        #     processor=WanAttnProcessor2_0(),

        # )
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states,
        temb,
        cond_temb,
        seq_lens,
        grid_sizes,
        freqs,
        encoder_hidden_states,
        context_lens,
        dtype=torch.bfloat16,
        t=0,
        cond_t=None,
        # 新增：condition_video 和 condition_image 相关参数
        cond_image_hidden_states=None,    # [B, L, C]
        cond_video_hidden_states=None,

    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            cond_video_hidden_states: condition video embedding [B, L, C]
            cond_image_hidden_states: condition image embedding [B, L, C]  
            cond_video_grid_sizes: grid sizes for condition video
            cond_image_grid_sizes: grid sizes for condition image
            num_frames: number of frames (F), used to compute t_offsets
        """
        if temb.dim() > 3:
            temb = (self.modulation.unsqueeze(0) + temb).chunk(6, dim=2)
            temb = [temb.squeeze(2) for temb in temb]

            cond_temb = (self.modulation.unsqueeze(0) + cond_temb).chunk(6, dim=2)
            cond_temb = [cond_temb.squeeze(2) for cond_temb in cond_temb]
           
        else:        
            temb = (self.modulation + temb).chunk(6, dim=1)
            cond_temb = (self.modulation + cond_temb).chunk(6, dim=1)

        cond_token_idx = cond_image_hidden_states.shape[1]
        cond_video_token_idx = cond_video_hidden_states.shape[1]
            

        # self-attention
        norm_hidden_states= self.norm1(hidden_states) * (1 + temb[1]) + temb[0]
        norm_hidden_states = norm_hidden_states.to(dtype)

        cond_norm_hidden_states= self.norm1(cond_image_hidden_states) * (1 + cond_temb[1]) + cond_temb[0]
        cond_norm_hidden_states = cond_norm_hidden_states.to(dtype)


        cond_video_norm_hidden_states= self.norm1(cond_video_hidden_states) * (1 + cond_temb[1]) + cond_temb[0]
        cond_video_norm_hidden_states = cond_video_norm_hidden_states.to(dtype)

        norm_hidden_states_=torch.cat([cond_video_norm_hidden_states,cond_norm_hidden_states,norm_hidden_states],dim=1)

        # attn_output = self.attn1(hidden_states=norm_hidden_states_, rotary_emb=rotary_emb)

        attn_output = self.self_attn(
            norm_hidden_states_, seq_lens, grid_sizes, freqs, t=t,cond_t=cond_t
        )

        hidden_states_ = attn_output[:,cond_video_token_idx+cond_token_idx:,...]
        cond_image_hidden_states_ = attn_output[:,cond_video_token_idx:cond_video_token_idx+cond_token_idx,...]
        cond_video_hidden_states_ = attn_output[:,:cond_video_token_idx,...]

        hidden_states = hidden_states + hidden_states_ * temb[2]

        cond_image_hidden_states = cond_image_hidden_states + cond_image_hidden_states_ * cond_temb[2]
        cond_video_hidden_states = cond_video_hidden_states + cond_video_hidden_states_ * cond_temb[2]

        # cross-attention 
        hidden_states = hidden_states + self.cross_attn(self.norm3(hidden_states), encoder_hidden_states, context_lens, dtype, t=t)
        
        # cond_image_hidden_states = cond_image_hidden_states + self.cross_attn(self.norm2(cond_image_hidden_states), encoder_hidden_states, context_lens, dtype, t=cond_t)
        
        # ffn function
        norm_hidden_states = self.norm2(hidden_states) * (1 + temb[4]) + temb[3]
        norm_hidden_states = norm_hidden_states.to(dtype)
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = hidden_states + ff_output * temb[5]

        cond_norm_image_hidden_states = self.norm2(cond_image_hidden_states) * (1 + cond_temb[4]) + cond_temb[3]
        cond_norm_image_hidden_states = cond_norm_image_hidden_states.to(dtype)
        cond_ff_output = self.ffn(cond_norm_image_hidden_states)
        cond_image_hidden_states = cond_image_hidden_states + cond_ff_output * cond_temb[5]

        cond_norm_video_hidden_states = self.norm2(cond_video_hidden_states) * (1 + cond_temb[4]) + cond_temb[3]
        cond_norm_video_hidden_states = cond_norm_video_hidden_states.to(dtype)
        cond_video_ff_output = self.ffn(cond_norm_video_hidden_states)
        cond_norm_video_hidden_states = cond_norm_video_hidden_states + cond_video_ff_output * cond_temb[5]

        return cond_norm_video_hidden_states, cond_image_hidden_states,hidden_states


        # def cross_attn_ffn(x, context, context_lens, e):
        #     # cross-attention
        #     x = x + self.cross_attn(self.norm3(x), context, context_lens, dtype, t=t)

        #     # ffn function
        #     temp_x = self.norm2(x) * (1 + e[4]) + e[3]
        #     temp_x = temp_x.to(dtype)
            
        #     y = self.ffn(temp_x)
        #     x = x + y * e[5]
        #     return x

        # x = cross_attn_ffn(x, context, context_lens, e)
        # return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, hidden_states, temb):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        if temb.dim() > 2:
            temb = (self.modulation.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
            temb = [temb.squeeze(2) for temb in temb]
        else:
            temb = (self.modulation + temb.unsqueeze(1)).chunk(2, dim=1)
        
        hidden_states = (self.head(self.norm(hidden_states) * (1 + temb[1]) + temb[0]))
        return hidden_states


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens


class QwenRMSNorm(nn.Module):
    """Qwen2RMSNorm for Qwen embedding projection"""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class QwenProjectIn(nn.Module):
    """
    Two-layer MLP to project Qwen embedding directly to transformer dim.
    直接输出 dim，跳过 text_embedding (text_embedding 是为 T5 设计的)。
    参考 reference_pipe.py 的 TwoLayerMLP 实现。
    """
    def __init__(self, qwen_hidden_size, dim, hidden_mult=4):
        super().__init__()
        hidden_dim = qwen_hidden_size * hidden_mult
        self.ln = QwenRMSNorm(qwen_hidden_size, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(qwen_hidden_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),  # 直接输出 dim，不是 text_dim
        )

    def forward(self, x):
        return self.mlp(self.ln(x))



class WanTransformer3DModel(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=False,
        in_dim_control_adapter=24,
        downscale_factor_control_adapter=8,
        add_ref_conv=False,
        in_dim_ref_conv=16,
        cross_attn_type=None,
        # Qwen encoder 相关参数
        use_qwen_encoder=False,
        qwen_hidden_size=4096,  # Qwen3-VL-8B hidden_size (也匹配 T5 text_dim)
    ):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        # assert model_type in ['t2v', 'i2v', 'ti2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.attention_head_dim = int(dim/self.num_heads)
        # self.num_heads
        # 12
        # dim
        # 1536

        # self.rope = WanRotaryPosEmbed(attention_head_dim=self.attention_head_dim, patch_size=self.patch_size,max_seq_len=1024 )

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)

        

        
        # 条件输入的 embedding 层 (condition_video 和 condition_image)

        
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        # Qwen encoder 投影层: qwen_hidden_size -> dim (直接输出 transformer 内部维度，跳过 text_embedding)
        self.use_qwen_encoder = use_qwen_encoder
        if use_qwen_encoder:
            self.qwen_project_in = QwenProjectIn(
                qwen_hidden_size=qwen_hidden_size,
                dim=dim,  # 直接输出 dim，不是 text_dim
                hidden_mult=4
            )
        else:
            self.qwen_project_in = None

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        if cross_attn_type is None:
            cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])
        for layer_idx, block in enumerate(self.blocks):
            block.self_attn.layer_idx = layer_idx
            block.self_attn.num_layers = self.num_layers

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.d = d
        self.dim = dim
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6))
            ],
            dim=1
        )
        

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)
        
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:], downscale_factor=downscale_factor_control_adapter)
        else:
            self.control_adapter = None

        if add_ref_conv:
            self.ref_conv = nn.Conv2d(in_dim_ref_conv, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.ref_conv = None

        self.teacache = None
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None
        self.gradient_checkpointing = False
        self.all_gather = None
        self.sp_world_size = 1
        self.sp_world_rank = 0
        self.init_weights()

    def _set_gradient_checkpointing(self, *args, **kwargs):
        if "value" in kwargs:
            self.gradient_checkpointing = kwargs["value"]
            if hasattr(self, "motioner") and hasattr(self.motioner, "gradient_checkpointing"):
                self.motioner.gradient_checkpointing = kwargs["value"]
        elif "enable" in kwargs:
            self.gradient_checkpointing = kwargs["enable"]
            if hasattr(self, "motioner") and hasattr(self.motioner, "gradient_checkpointing"):
                self.motioner.gradient_checkpointing = kwargs["enable"]
        else:
            raise ValueError("Invalid set gradient checkpointing")

    def enable_teacache(
        self,
        coefficients,
        num_steps: int,
        rel_l1_thresh: float,
        num_skip_start_steps: int = 0,
        offload: bool = True,
    ):
        self.teacache = TeaCache(
            coefficients, num_steps, rel_l1_thresh=rel_l1_thresh, num_skip_start_steps=num_skip_start_steps, offload=offload
        )

    def share_teacache(
        self,
        transformer = None,
    ):
        self.teacache = transformer.teacache

    def disable_teacache(self):
        self.teacache = None

    def enable_cfg_skip(self, cfg_skip_ratio, num_steps):
        if cfg_skip_ratio != 0:
            self.cfg_skip_ratio = cfg_skip_ratio
            self.current_steps = 0
            self.num_inference_steps = num_steps
        else:
            self.cfg_skip_ratio = None
            self.current_steps = 0
            self.num_inference_steps = None

    def share_cfg_skip(
        self,
        transformer = None,
    ):
        self.cfg_skip_ratio = transformer.cfg_skip_ratio
        self.current_steps = transformer.current_steps
        self.num_inference_steps = transformer.num_inference_steps

    def disable_cfg_skip(self):
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None

    def enable_riflex(
        self,
        k = 6,
        L_test = 66,
        L_test_scale = 4.886,
    ):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                get_1d_rotary_pos_embed_riflex(2048, self.d - 4 * (self.d // 6), use_real=False, k=k, L_test=L_test, L_test_scale=L_test_scale),
                rope_params(2048, 2 * (self.d // 6)),
                rope_params(2048, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def disable_riflex(self):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                rope_params(1024, self.d - 4 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def enable_multi_gpus_inference(self,):
        self.sp_world_size = get_sequence_parallel_world_size()
        self.sp_world_rank = get_sequence_parallel_rank()
        self.all_gather = get_sp_group().all_gather

        # For normal model.
        for block in self.blocks:
            block.self_attn.forward = types.MethodType(
                usp_attn_forward, block.self_attn)

        # For vace model.
        if hasattr(self, 'vace_blocks'):
            for block in self.vace_blocks:
                block.self_attn.forward = types.MethodType(
                    usp_attn_forward, block.self_attn)

    @cfg_skip()
    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        y_camera=None,
        full_ref=None,
        subject_ref=None,
        cond_flag=True,
        # 新增条件输入
        condition_video=None,   
        condition_image=None,   
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x
            cond_flag (`bool`, *optional*, defaults to True):
                Flag to indicate whether to forward the condition input

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        print(f"Batch size: {x.shape[0]}")
        device = self.patch_embedding.weight.device
        dtype = x.dtype
        if self.freqs.device != device and torch.device(type="meta") != device:
            self.freqs = self.freqs.to(device)

        f = x.shape[2]

        # if y is not None:
        #     x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        # hidden_states_ = torch.cat([condition_image]*(f+1), dim=2)   # con  nosie 在c   cat
        condition_video = self.patch_embedding(condition_video)
        
        # x = torch.cat([condition_video, x], dim=1)  # [B, 2C, F, H, W]
        # x = self.patch_embedding(x)

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        # condition_image # [B, C, 1, H, W]
        
        condition_image = self.patch_embedding(condition_image) 

        
        grid_sizes = torch.stack([torch.tensor([u.shape[2], u.shape[3], u.shape[4]],
                                               dtype=torch.long, device=u.device) for u in x])
        
        grid_sizes_unpatchify = torch.stack([torch.tensor([u.shape[2], u.shape[3], u.shape[4]],
                                               dtype=torch.long, device=u.device) for u in x])
        

        # img_grid_sizes_unpatchify = torch.stack([torch.tensor([u.shape[2], u.shape[3], u.shape[4]],
        #                                        dtype=torch.long, device=u.device) for u in x])

       
        # x = x.flatten(2).transpose(1, 2)
        x = [u.flatten(2).transpose(1, 2) for u in x]
        # condition_video = condition_video.flatten(2).transpose(1, 2)

        # condition_image = condition_image.flatten(2).transpose(1, 2)
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)


        
        # seq_lens = torch.tensor([u.size(1)*2 + condition_image.size(1) for u in x], dtype=torch.long)

        
        # seq_lens = torch.tensor([u.size(1)*2+1 for u in x], dtype=torch.long)
        if self.sp_world_size > 1:
            seq_len = int(math.ceil(seq_len / self.sp_world_size)) * self.sp_world_size
        # assert seq_lens.max() <= seq_len
        
        x  = torch.cat(x,dim=0)
        # x = torch.cat([
        #     torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
        #               dim=1) for u in x
        # ])
        
        # time embeddings
        with amp.autocast(dtype=torch.float32):
            
            if t.dim() != 1:
                assert False, "Not implemented yet."
                if t.size(1) < seq_len:
                    pad_size = seq_len - t.size(1)
                    last_elements = t[:, -1].unsqueeze(1)
                    padding = last_elements.repeat(1, pad_size)
                    t = torch.cat([t, padding], dim=1)
                
                bt = t.size(0)
                ft = t.flatten()
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim,
                                            ft).unflatten(0, (bt, seq_len)).float())
                e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            else:
                
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t).float())
                e0 = self.time_projection(e).unflatten(1, (6, self.dim))
                cond_t = torch.zeros_like(t)
                
                # cond_e = self.time_embedding(
                #     sinusoidal_embedding_1d(self.freq_dim, cond_t).float())
                # cond_e0 = self.time_projection(cond_e).unflatten(1, (6, self.dim))

            # assert e.dtype == torch.float32 and e0.dtype == torch.float32
            # e0 = e0.to(dtype)
            # e = e.to(dtype)

        # context
        context_lens = None
        
        # 如果使用 Qwen encoder，通过投影层将 qwen_hidden_size -> dim (跳过 text_embedding)
        if self.use_qwen_encoder and self.qwen_project_in is not None:
            # context 已经是 Qwen embedding: list of [seq_len, qwen_hidden_size]
            # 需要截断或填充到 text_len
            processed_context = []
            for u in context:
                if u.size(0) > self.text_len:
                    # 截断超长序列
                    u = u[:self.text_len]
                elif u.size(0) < self.text_len:
                    # 填充短序列
                    pad = u.new_zeros(self.text_len - u.size(0), u.size(1))
                    u = torch.cat([u, pad], dim=0)
                processed_context.append(u)
            context = torch.stack(processed_context)  # [B, text_len, qwen_hidden_size]
            context = self.qwen_project_in(context)   # [B, text_len, dim] - 直接输出 dim，跳过 text_embedding
        else:
            # 原始 T5 路径: text_embedding 将 text_dim -> dim
            context = self.text_embedding(
                torch.stack([
                    torch.cat(
                        [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                    for u in context
                ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # Context Parallel
        if self.sp_world_size > 1:
            x = torch.chunk(x, self.sp_world_size, dim=1)[self.sp_world_rank]
            if t.dim() != 1:
                e0 = torch.chunk(e0, self.sp_world_size, dim=1)[self.sp_world_rank]
                e = torch.chunk(e, self.sp_world_size, dim=1)[self.sp_world_rank]
        
      

        
        # TeaCache deleted
       
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward
                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                condition_video, condition_image, x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x,
                    e0,
                    cond_e0,
                    seq_lens,
                    grid_sizes,
                    self.freqs,
                    context,
                    context_lens,
                    dtype,
                    t,
                    cond_t,
                    condition_image,
                    condition_video,
                    **ckpt_kwargs,
                )
            else:
                # arguments
                kwargs = dict(
                    temb=e0,
                    cond_temb=cond_e0,
                    seq_lens=seq_lens,
                    grid_sizes=grid_sizes,
                    freqs=self.freqs,
                    encoder_hidden_states=context,
                    context_lens=context_lens,
                    dtype=dtype,
                    t=t,
                    cond_t= cond_t,
                    cond_image_hidden_states=condition_image,
                    cond_video_hidden_states=condition_video,
                )
                condition_video,condition_image, x = block(x, **kwargs)


        # head
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            def create_custom_forward(module):
                def custom_forward(*inputs):
                    return module(*inputs)

                return custom_forward
            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
            x = torch.utils.checkpoint.checkpoint(create_custom_forward(self.head), x, e, **ckpt_kwargs)
        else:
            x = self.head(x, e)

        if self.sp_world_size > 1:
            x = self.all_gather(x, dim=1)


        # unpatchify
        x = self.unpatchify(x, grid_sizes_unpatchify)
        x = torch.stack(x)
        # if self.teacache is not None and cond_flag:
        #     self.teacache.cnt += 1
        #     if self.teacache.cnt == self.teacache.num_steps:
        #         self.teacache.reset()
        return x


    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # # init embeddings

        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        
        # init qwen_project_in if exists
        if self.qwen_project_in is not None:
            for m in self.qwen_project_in.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # init output layer
        nn.init.zeros_(self.head.head.weight)


    @staticmethod
    def _load_state_dict(pretrained_model_path, model_file, model_file_safetensors):
        """加载 state_dict，支持 .bin 和 .safetensors 格式"""
        if os.path.exists(model_file):
            return torch.load(model_file, map_location="cpu")
        elif os.path.exists(model_file_safetensors):
            from safetensors.torch import load_file
            return load_file(model_file_safetensors)
        else:
            from safetensors.torch import load_file
            model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
            state_dict = {}
            print(model_files_safetensors)
            for _model_file_safetensors in model_files_safetensors:
                _state_dict = load_file(_model_file_safetensors)
                state_dict.update(_state_dict)
            return state_dict

    @staticmethod
    def _prepare_patch_embeddings(state_dict):
        """复制 patch_embedding 权重到 patch_embedding_img 和 patch_embedding_"""
        patch_emb_weight = state_dict.get('patch_embedding.weight')
        patch_emb_bias = state_dict.get('patch_embedding.bias')
        

        
        return state_dict

    @staticmethod
    def _filter_state_dict(state_dict, model_state_dict):
        """筛选 state_dict，只保留与 model 匹配的 keys"""
        filtered = {}
        for key, value in state_dict.items():
            if key in model_state_dict and model_state_dict[key].size() == value.size():
                filtered[key] = value
            else:
                print(f"################# '{key}' Mismatch (skipped) #################")
        return filtered

    @staticmethod
    def _initialize_missing_parameters(missing_keys, model_state_dict, torch_dtype=None):
        """初始化缺失的参数"""
        initialized_dict = {}
        
        with torch.no_grad():
            for key in missing_keys:
                param_shape = model_state_dict[key].shape
                param_dtype = torch_dtype if torch_dtype is not None else model_state_dict[key].dtype
                if 'weight' in key:
                    if any(norm_type in key for norm_type in ['norm', 'ln_', 'layer_norm', 'group_norm', 'batch_norm']):
                        initialized_dict[key] = torch.ones(param_shape, dtype=param_dtype)
                    elif 'embedding' in key or 'embed' in key:
                        initialized_dict[key] = torch.randn(param_shape, dtype=param_dtype) * 0.02
                    elif 'head' in key or 'output' in key or 'proj_out' in key:
                        initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                    elif len(param_shape) >= 2:
                        initialized_dict[key] = torch.empty(param_shape, dtype=param_dtype)
                        nn.init.xavier_uniform_(initialized_dict[key])
                    else:
                        initialized_dict[key] = torch.randn(param_shape, dtype=param_dtype) * 0.02
                elif 'bias' in key:
                    initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                elif 'running_mean' in key:
                    initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                elif 'running_var' in key:
                    initialized_dict[key] = torch.ones(param_shape, dtype=param_dtype)
                elif 'num_batches_tracked' in key:
                    initialized_dict[key] = torch.zeros(param_shape, dtype=torch.long)
                else:
                    initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                
        return initialized_dict

    @classmethod
    def from_pretrained(
        cls, pretrained_model_path, subfolder=None, transformer_additional_kwargs={},
        low_cpu_mem_usage=False, torch_dtype=torch.bfloat16
    ):
        if subfolder is not None:
            pretrained_model_path = os.path.join(pretrained_model_path, subfolder)
        print(f"loaded 3D transformer's pretrained weights from {pretrained_model_path} ...")

        config_file = os.path.join(pretrained_model_path, 'config.json')
        if not os.path.isfile(config_file):
            raise RuntimeError(f"{config_file} does not exist")
        with open(config_file, "r") as f:
            config = json.load(f)

        from diffusers.utils import WEIGHTS_NAME
        model_file = os.path.join(pretrained_model_path, WEIGHTS_NAME)
        model_file_safetensors = model_file.replace(".bin", ".safetensors")

        if "dict_mapping" in transformer_additional_kwargs.keys():
            for key in transformer_additional_kwargs["dict_mapping"]:
                transformer_additional_kwargs[transformer_additional_kwargs["dict_mapping"][key]] = config[key]

        # 加载 state_dict（只加载一次）
        # state_dict = cls._prepare_patch_embeddings(state_dict)
        state_dict = cls._load_state_dict(pretrained_model_path, model_file, model_file_safetensors)
        
        # state_dict = cls._prepare_patch_embeddings(state_dict)


        if low_cpu_mem_usage:
            try:
                import re
                from diffusers import __version__ as diffusers_version
                if diffusers_version >= "0.33.0":
                    from diffusers.models.model_loading_utils import load_model_dict_into_meta
                else:
                    from diffusers.models.modeling_utils import load_model_dict_into_meta
                from diffusers.utils import is_accelerate_available
                if is_accelerate_available():
                    import accelerate
                
                # Instantiate model with empty weights
                with accelerate.init_empty_weights():
                    model = cls.from_config(config, **transformer_additional_kwargs)

                param_device = "cpu"
                filtered_state_dict = cls._filter_state_dict(state_dict, model.state_dict())
                
                model_keys = set(model.state_dict().keys())
                loaded_keys = set(filtered_state_dict.keys())
                missing_keys = model_keys - loaded_keys

                if missing_keys:
                    print(f"################# Missing keys will be initialized: {sorted(missing_keys)} ############### ")
                    initialized_params = cls._initialize_missing_parameters(
                        missing_keys, model.state_dict(), torch_dtype
                    )
                    filtered_state_dict.update(initialized_params)

                if diffusers_version >= "0.33.0":
                    load_model_dict_into_meta(
                        model,
                        filtered_state_dict,
                        dtype=torch_dtype,
                        model_name_or_path=pretrained_model_path,
                    )
                else:
                    model._convert_deprecated_attention_blocks(filtered_state_dict)
                    unexpected_keys = load_model_dict_into_meta(
                        model,
                        filtered_state_dict,
                        device=param_device,
                        dtype=torch_dtype,
                        model_name_or_path=pretrained_model_path,
                    )

                    if cls._keys_to_ignore_on_load_unexpected is not None:
                        for pat in cls._keys_to_ignore_on_load_unexpected:
                            unexpected_keys = [k for k in unexpected_keys if re.search(pat, k) is None]

                    if len(unexpected_keys) > 0:
                        print(
                            f"Some weights of the model checkpoint were not used when initializing {cls.__name__}: \n {[', '.join(unexpected_keys)]}"
                        )
                
                return model
            except Exception as e:
                print(
                    f"The low_cpu_mem_usage mode is not work because {e}. Use low_cpu_mem_usage=False instead."
                )
        
        # 普通模式（或 low_cpu_mem_usage 失败后的 fallback）
        model = cls.from_config(config, **transformer_additional_kwargs)
        filtered_state_dict = cls._filter_state_dict(state_dict, model.state_dict())

        m, u = model.load_state_dict(filtered_state_dict, strict=False)
        print(f"### missing keys: {len(m)}; \n### unexpected keys: {len(u)};")
        print(m)

        model = model.to(torch_dtype)
        return model


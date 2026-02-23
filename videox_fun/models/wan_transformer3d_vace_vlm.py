# Modified from https://github.com/ali-vilab/VACE/blob/main/vace/models/wan/wan_vace.py
# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
# Modified to use VLM (Qwen3VL) embeddings as the only condition input
from typing import Any, Dict, List, Optional, Union

import os
import math
import torch
import torch.cuda.amp as amp
import torch.nn as nn
from diffusers.configuration_utils import register_to_config
from diffusers.utils import is_torch_version
from PIL import Image

from .wan_transformer3d import (WanAttentionBlock, WanTransformer3DModel,
                                sinusoidal_embedding_1d)
from ..utils import cfg_skip


VIDEOX_OFFLOAD_VACE_LATENTS = os.environ.get("VIDEOX_OFFLOAD_VACE_LATENTS", False)

class VaceWanAttentionBlock(WanAttentionBlock):
    def __init__(
            self,
            cross_attn_type,
            dim,
            ffn_dim,
            num_heads,
            window_size=(-1, -1),
            qk_norm=True,
            cross_attn_norm=False,
            eps=1e-6,
            block_id=0
    ):
        super().__init__(cross_attn_type, dim, ffn_dim, num_heads, window_size, qk_norm, cross_attn_norm, eps)
        self.block_id = block_id
        if block_id == 0:
            self.before_proj = nn.Linear(self.dim, self.dim)
            nn.init.zeros_(self.before_proj.weight)
            nn.init.zeros_(self.before_proj.bias)
        self.after_proj = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.after_proj.weight)
        nn.init.zeros_(self.after_proj.bias)

    def forward(self, c, x, **kwargs):
        if self.block_id == 0:
            c = self.before_proj(c) + x
            all_c = []
        else:
            all_c = list(torch.unbind(c))
            c = all_c.pop(-1)

        if VIDEOX_OFFLOAD_VACE_LATENTS:
            c = c.to(x.device)

        c = super().forward(c, **kwargs)
        c_skip = self.after_proj(c)

        if VIDEOX_OFFLOAD_VACE_LATENTS:
            c_skip = c_skip.to("cpu")
            c = c.to("cpu")

        all_c += [c_skip, c]
        c = torch.stack(all_c)
        return c
    
    
class BaseWanAttentionBlock(WanAttentionBlock):
    def __init__(
        self,
        cross_attn_type,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
        block_id=None
    ):
        super().__init__(cross_attn_type, dim, ffn_dim, num_heads, window_size, qk_norm, cross_attn_norm, eps)
        self.block_id = block_id

    def forward(self, x, hints, context_scale=1.0, **kwargs):
        x = super().forward(x, **kwargs)
        # 只有当 hints 存在且 block_id 对应的 hint 不为 None 时才应用
        if self.block_id is not None and hints is not None:
            hint = hints[self.block_id] if self.block_id < len(hints) else None
            if hint is not None:
                if VIDEOX_OFFLOAD_VACE_LATENTS:
                    x = x + hint.to(x.device) * context_scale
                else:
                    x = x + hint * context_scale
        return x
    
    
class VaceWanTransformer3DModel(WanTransformer3DModel):
    """
    VACE Transformer 模型，使用 VLM (Qwen3VL) embedding 作为唯一的条件输入。
    
    这是一个 text-to-image/video 的框架，只需要 VLM 的特征 embedding。
    
    支持两种模式:
    - "t2v": Text-to-Video，纯文本生成视频
    - "edit": Video Editing，视频编辑（需要源视频和参考图像）
    """
    @register_to_config
    def __init__(self,
                 vace_layers=None,
                 vace_in_dim=None,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,  # VLM hidden size: Qwen3-VL-2B=2048, Qwen3-VL-4B/8B=4096, Qwen3-VL-32B=5120
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 vlm_mode: str = "t2v"):  # VLM 模式: "t2v" 或 "edit"
        model_type = "t2v"   # TODO: Hard code for both preview and official versions.
        super().__init__(model_type, patch_size, text_len, in_dim, dim, ffn_dim, freq_dim, text_dim, out_dim,
                         num_heads, num_layers, window_size, qk_norm, cross_attn_norm, eps)

        self.vace_layers = [i for i in range(0, self.num_layers, 2)] if vace_layers is None else vace_layers
        self.vace_in_dim = self.in_dim if vace_in_dim is None else vace_in_dim

        assert 0 in self.vace_layers
        self.vace_layers_mapping = {i: n for n, i in enumerate(self.vace_layers)}

        # blocks
        self.blocks = nn.ModuleList([
            BaseWanAttentionBlock('t2v_cross_attn', self.dim, self.ffn_dim, self.num_heads, self.window_size, self.qk_norm,
                                  self.cross_attn_norm, self.eps,
                                  block_id=self.vace_layers_mapping[i] if i in self.vace_layers else None)
            for i in range(self.num_layers)
        ])

        # vace blocks
        self.vace_blocks = nn.ModuleList([
            VaceWanAttentionBlock('t2v_cross_attn', self.dim, self.ffn_dim, self.num_heads, self.window_size, self.qk_norm,
                                     self.cross_attn_norm, self.eps, block_id=i)
            for i in self.vace_layers
        ])

        # vace patch embeddings
        self.vace_patch_embedding = nn.Conv3d(
            self.vace_in_dim, self.dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        
        # MLLM encoder (Qwen3VL) - 延迟初始化
        self.mllm_encoder = None
        
        # VLM 模式
        self.vlm_mode = vlm_mode
        if vlm_mode not in ["t2v", "edit"]:
            raise ValueError(f"Unsupported vlm_mode: {vlm_mode}. Use 't2v' or 'edit'.")
    
    def set_mllm_encoder(self, mllm_encoder, mode: str = None):
        """
        设置 MLLM encoder (Qwen3VL)。
        
        Args:
            mllm_encoder: MLLMInContext 实例
            mode: 可选，覆盖初始化时设置的 vlm_mode ("t2v" 或 "edit")
        """
        self.mllm_encoder = mllm_encoder
        if mode is not None:
            if mode not in ["t2v", "edit"]:
                raise ValueError(f"Unsupported mode: {mode}. Use 't2v' or 'edit'.")
            self.vlm_mode = mode
            print(f"[VACE] VLM mode set to: {mode}")
    
    def set_vlm_mode(self, mode: str):
        """
        设置 VLM 模式。
        
        Args:
            mode: "t2v" (text-to-video) 或 "edit" (video editing)
        """
        if mode not in ["t2v", "edit"]:
            raise ValueError(f"Unsupported mode: {mode}. Use 't2v' or 'edit'.")
        self.vlm_mode = mode
        print(f"[VACE] VLM mode changed to: {mode}")
    
    @torch.no_grad()
    def get_vlm_embeddings(
        self,
        prompts: Union[str, List[str]],
        images: Optional[List[List[Image.Image]]] = None,
        videos: Optional[List[List[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        mode: Optional[str] = None,  # 可选：覆盖 self.vlm_mode
    ):
        """
        使用 VLM (Qwen3VL) 提取特征 embedding。
        
        按照 univideo.py 中 get_mllm_prompt_embeddings 的方式实现。
        
        Args:
            prompts: 文本 prompt，可以是单个字符串或字符串列表
            images: [[PIL.Image.Image, ...] x batch_size]，可选的参考图像 (edit 模式需要)
            videos: [[torch.Tensor (F, H, W, C) 0-255] x batch_size]，可选的源视频 (edit 模式需要)
            device: 目标设备
            dtype: 目标数据类型
            mode: 可选，覆盖 self.vlm_mode ("t2v" 或 "edit")
        
        Returns:
            prompt_embeds: VLM 输出的 embedding，shape: (batch_size, seq_len, hidden_dim)
            prompt_attention_mask: 注意力掩码，shape: (batch_size, seq_len)
        
        Mode 说明:
            - "t2v": Text-to-Video 模式，只需要 prompts，images 和 videos 会被忽略
            - "edit": Video Editing 模式，需要 prompts + videos (源视频) + images (参考图像)
        """
        if self.mllm_encoder is None:
            raise ValueError("MLLM encoder not set. Call set_mllm_encoder() first.")
        
        if prompts is None:
            raise ValueError("prompts must be provided")
        
        # 确定当前使用的模式
        current_mode = mode if mode is not None else self.vlm_mode
        if current_mode not in ["t2v", "edit"]:
            raise ValueError(f"Unsupported mode: {current_mode}. Use 't2v' or 'edit'.")
        
        print(f"[VACE] get_vlm_embeddings with mode: {current_mode}")
        
        # 确保 prompts 是列表格式
        if isinstance(prompts, str):
            prompts = [prompts]
        
        # 获取 tokenizer 和 tokenize 函数
        tokenize_fn = self.mllm_encoder.get_tokenize_fn()
        tokenizer = self.mllm_encoder.get_tokenizer()
        
        # 根据模式处理输入
        if current_mode == "t2v":
            # T2V 模式：只使用文本，忽略视觉输入
            images = None
            videos = None
            print(f"[VACE] T2V mode: using text prompt only")
        else:
            # Edit 模式：需要视觉输入
            if not images:  # [] 或 None
                images = None
            if not videos:
                videos = None
            
            # 验证 edit 模式的输入
            if images is None and videos is None:
                print(f"[VACE] Warning: Edit mode but no visual inputs provided")
            else:
                print(f"[VACE] Edit mode: videos={'provided' if videos else 'None'}, images={'provided' if images else 'None'}")
        
        # Tokenize 输入
        batch = tokenize_fn(tokenizer, prompts, images, videos)
        
        # 将输入移动到目标设备
        inputs = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)
            else:
                inputs[k] = v
        
        # MLLM encoding -> prompt embeddings
        prompt_embeds, prompt_attention_mask = self.mllm_encoder.encode_condition(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            pixel_values_videos=inputs.get("pixel_values_videos"),
            video_grid_thw=inputs.get("video_grid_thw"),
            second_per_grid_ts=inputs.get("second_per_grid_ts"),
        )
        
        if dtype is not None:
            prompt_embeds = prompt_embeds.to(dtype)
        
        return prompt_embeds, prompt_attention_mask
    
    # =========================================================================
    # 便捷方法：更清晰的接口
    # =========================================================================
    
    @torch.no_grad()
    def encode_t2v(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """
        T2V 模式：纯文本生成视频。
        
        流程: raw text prompt → VLM → embedding → VACE
        
        Args:
            prompt: 文本描述，可以是单个字符串或字符串列表
                例如: "A cat playing with a ball in the garden"
            device: 目标设备
            dtype: 目标数据类型
        
        Returns:
            vlm_embeds: VLM 输出的 embedding，shape: (batch_size, seq_len, hidden_dim)
            vlm_attention_mask: 注意力掩码，shape: (batch_size, seq_len)
        
        使用示例:
            ```python
            vlm_embeds, vlm_mask = vace_model.encode_t2v(
                prompt="A beautiful sunset over the ocean with waves",
                device=device,
                dtype=torch.bfloat16
            )
            
            # 然后传入 forward
            output = vace_model(
                x=latents,
                t=timesteps,
                vlm_embeds=vlm_embeds,
                vlm_attention_mask=vlm_mask,
            )
            ```
        """
        return self.get_vlm_embeddings(
            prompts=prompt,
            images=None,
            videos=None,
            device=device,
            dtype=dtype,
            mode="t2v"
        )
    
    @torch.no_grad()
    def encode_edit(
        self,
        prompt: Union[str, List[str]],
        condition_video: Union[torch.Tensor, List[torch.Tensor], List[List[torch.Tensor]]],
        condition_image: Union[Image.Image, List[Image.Image], List[List[Image.Image]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """
        Edit 模式：视频编辑，需要条件视频和可选的条件图像。
        
        流程: raw text prompt + condition video + condition image → VLM → embedding → VACE
        
        Args:
            prompt: 编辑指令，可以是单个字符串或字符串列表
                例如: "Add a rainbow in the sky"
            condition_video: 条件视频，支持以下格式:
                - torch.Tensor: shape (F, H, W, C), dtype uint8, range 0-255
                - List[torch.Tensor]: 多个视频
                - List[List[torch.Tensor]]: batch 格式
            condition_image: 可选的条件/参考图像，支持以下格式:
                - PIL.Image.Image: 单张图像
                - List[PIL.Image.Image]: 多张图像
                - List[List[PIL.Image.Image]]: batch 格式
            device: 目标设备
            dtype: 目标数据类型
        
        Returns:
            vlm_embeds: VLM 输出的 embedding，shape: (batch_size, seq_len, hidden_dim)
            vlm_attention_mask: 注意力掩码，shape: (batch_size, seq_len)
        
        使用示例:
            ```python
            # 加载视频 (F, H, W, C), uint8, 0-255
            video_frames = torchvision.io.read_video("input.mp4")[0]
            
            # 可选：加载参考图像
            ref_image = Image.open("reference.png").convert("RGB")
            
            vlm_embeds, vlm_mask = vace_model.encode_edit(
                prompt="Replace the sky with a sunset",
                condition_video=video_frames,
                condition_image=ref_image,  # 可选
                device=device,
                dtype=torch.bfloat16
            )
            
            # 然后传入 forward
            output = vace_model(
                x=latents,
                t=timesteps,
                vlm_embeds=vlm_embeds,
                vlm_attention_mask=vlm_mask,
            )
            ```
        """
        # 确保 prompts 是列表格式
        if isinstance(prompt, str):
            prompts = [prompt]
        else:
            prompts = prompt
        batch_size = len(prompts)
        
        # 处理 condition_video 格式
        if isinstance(condition_video, torch.Tensor):
            # 单个视频 tensor -> [[video]]
            videos = [[condition_video]]
        elif isinstance(condition_video, list):
            if len(condition_video) > 0 and isinstance(condition_video[0], torch.Tensor):
                # [video1, video2, ...] -> [[video1, video2, ...]]
                videos = [condition_video]
            else:
                # 已经是 [[video1], [video2], ...] 格式
                videos = condition_video
        else:
            raise ValueError(f"condition_video must be torch.Tensor or List, got {type(condition_video)}")
        
        # 处理 condition_image 格式（如果提供）
        images = None
        if condition_image is not None:
            if isinstance(condition_image, Image.Image):
                # 单张图像 -> [[image]]
                images = [[condition_image]]
            elif isinstance(condition_image, list):
                if len(condition_image) > 0 and isinstance(condition_image[0], Image.Image):
                    # [image1, image2, ...] -> [[image1, image2, ...]]
                    images = [condition_image]
                else:
                    # 已经是 [[image1], [image2], ...] 格式
                    images = condition_image
        
        # 验证 batch size 一致性
        if len(videos) != batch_size:
            if len(videos) == 1:
                # 广播到 batch_size
                videos = videos * batch_size
            else:
                raise ValueError(f"videos batch size ({len(videos)}) != prompts batch size ({batch_size})")
        
        if images is not None and len(images) != batch_size:
            if len(images) == 1:
                images = images * batch_size
            else:
                raise ValueError(f"images batch size ({len(images)}) != prompts batch size ({batch_size})")
        
        return self.get_vlm_embeddings(
            prompts=prompts,
            images=images,
            videos=videos,
            device=device,
            dtype=dtype,
            mode="edit"
        )

    def forward_vace(
        self,
        x,
        vace_context,
        seq_len,
        kwargs
    ):
        # embeddings
        c = [self.vace_patch_embedding(u.unsqueeze(0)) for u in vace_context]
        c = [u.flatten(2).transpose(1, 2) for u in c]
        c = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in c
        ])
        # Context Parallel
        if self.sp_world_size > 1:
            c = torch.chunk(c, self.sp_world_size, dim=1)[self.sp_world_rank]

        # arguments
        new_kwargs = dict(x=x)
        new_kwargs.update(kwargs)
        
        for block in self.vace_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                def create_custom_forward(module, **static_kwargs):
                    def custom_forward(*inputs):
                        return module(*inputs, **static_kwargs)
                    return custom_forward
                ckpt_kwargs = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                c = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block, **new_kwargs),
                    c,
                    **ckpt_kwargs,
                )
            else:
                c = block(c, **new_kwargs)
        hints = torch.unbind(c)[:-1]
        return hints

    @cfg_skip()
    def forward(
        self,
        x,
        t,
        vlm_embeds,
        vlm_attention_mask=None,
        seq_len=None,
        vace_context=None,
        vace_context_scale=1.0,
        cond_flag=True
    ):
        r"""
        Forward pass through the diffusion model.
        
        使用 VLM (Qwen3VL) embedding 作为唯一的条件输入。

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            vlm_embeds (Tensor):
                VLM output embeddings with shape [B, L, C]
                这是从 Qwen3VL 提取的特征，作为 text-to-image/video 的条件
            vlm_attention_mask (Tensor, *optional*):
                Attention mask for VLM embeddings with shape [B, L]
            seq_len (`int`, *optional*):
                Maximum sequence length for positional encoding
            vace_context (List[Tensor], *optional*):
                Optional visual context (保留用于兼容性，但不再是必需的)
            vace_context_scale (float):
                Scale factor for vace context (if provided)
            cond_flag (bool):
                Conditional flag for TeaCache

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        # params
        device = self.patch_embedding.weight.device
        dtype = x.dtype
        if self.freqs.device != device and torch.device(type="meta") != device:
            self.freqs = self.freqs.to(device)

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        
        # 自动计算 seq_len
        if seq_len is None:
            seq_len = int(seq_lens.max().item())
        
        if self.sp_world_size > 1:
            seq_len = int(math.ceil(seq_len / self.sp_world_size)) * self.sp_world_size
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # ======================================================================
        # VLM Embeddings 作为 context（替代原来的 text_embedding）
        # ======================================================================
        # vlm_embeds: (B, L, C) - 来自 Qwen3VL 的输出
        # 需要经过 text_embedding 层进行投影以匹配 transformer 维度
        
        context_lens = None
        
        # 处理 VLM embeddings
        batch_size = vlm_embeds.shape[0]
        vlm_seq_len = vlm_embeds.shape[1]
        vlm_hidden_dim = vlm_embeds.shape[2]
        
        # Pad VLM embeddings to text_len
        if vlm_seq_len < self.text_len:
            padding = vlm_embeds.new_zeros(batch_size, self.text_len - vlm_seq_len, vlm_hidden_dim)
            vlm_embeds_padded = torch.cat([vlm_embeds, padding], dim=1)
        else:
            vlm_embeds_padded = vlm_embeds[:, :self.text_len, :]
        
        # 通过 text_embedding 投影到 transformer 维度
        context = self.text_embedding(vlm_embeds_padded)

        # Context Parallel
        if self.sp_world_size > 1:
            x = torch.chunk(x, self.sp_world_size, dim=1)[self.sp_world_rank]
            
        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            dtype=dtype,
            t=t)
        
        # VACE hints（如果提供了 vace_context）
        if vace_context is not None:
            hints = self.forward_vace(x, vace_context, seq_len, kwargs)
        else:
            # 没有 vace_context 时，使用空的 hints
            hints = [None] * len(self.vace_layers)

        kwargs['hints'] = hints
        kwargs['context_scale'] = vace_context_scale

        # TeaCache
        if self.teacache is not None:
            if cond_flag:
                if t.dim() != 1:
                    modulated_inp = e0[:, -1, :]
                else:
                    modulated_inp = e0
                skip_flag = self.teacache.cnt < self.teacache.num_skip_start_steps
                if skip_flag:
                    self.should_calc = True
                    self.teacache.accumulated_rel_l1_distance = 0
                else:
                    if cond_flag:
                        rel_l1_distance = self.teacache.compute_rel_l1_distance(self.teacache.previous_modulated_input, modulated_inp)
                        self.teacache.accumulated_rel_l1_distance += self.teacache.rescale_func(rel_l1_distance)
                    if self.teacache.accumulated_rel_l1_distance < self.teacache.rel_l1_thresh:
                        self.should_calc = False
                    else:
                        self.should_calc = True
                        self.teacache.accumulated_rel_l1_distance = 0
                self.teacache.previous_modulated_input = modulated_inp
                self.teacache.should_calc = self.should_calc
            else:
                self.should_calc = self.teacache.should_calc
        
        # TeaCache
        if self.teacache is not None:
            if not self.should_calc:
                previous_residual = self.teacache.previous_residual_cond if cond_flag else self.teacache.previous_residual_uncond
                x = x + previous_residual.to(x.device)[-x.size()[0]:,]
            else:
                ori_x = x.clone().cpu() if self.teacache.offload else x.clone()

                for block in self.blocks:
                    if torch.is_grad_enabled() and self.gradient_checkpointing:
                        def create_custom_forward(module, **static_kwargs):
                            def custom_forward(*inputs):
                                return module(*inputs, **static_kwargs)
                            return custom_forward
                        extra_kwargs = {
                            'e': e0,
                            'seq_lens': seq_lens,
                            'grid_sizes': grid_sizes,
                            'freqs': self.freqs,
                            'context': context,
                            'context_lens': context_lens,
                            'dtype': dtype,
                            't': t,
                        }

                        ckpt_kwargs = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}

                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block, **extra_kwargs),
                            x,
                            hints,
                            vace_context_scale,
                            **ckpt_kwargs,
                        )
                    else:
                        x = block(x, **kwargs)
                    
                if cond_flag:
                    self.teacache.previous_residual_cond = x.cpu() - ori_x if self.teacache.offload else x - ori_x
                else:
                    self.teacache.previous_residual_uncond = x.cpu() - ori_x if self.teacache.offload else x - ori_x
        else:
            for block in self.blocks:
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    def create_custom_forward(module, **static_kwargs):
                        def custom_forward(*inputs):
                            return module(*inputs, **static_kwargs)
                        return custom_forward
                    extra_kwargs = {
                        'e': e0,
                        'seq_lens': seq_lens,
                        'grid_sizes': grid_sizes,
                        'freqs': self.freqs,
                        'context': context,
                        'context_lens': context_lens,
                        'dtype': dtype,
                        't': t,
                    }

                    ckpt_kwargs = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}

                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block, **extra_kwargs),
                        x,
                        hints,
                        vace_context_scale,
                        **ckpt_kwargs,
                    )
                else:
                    x = block(x, **kwargs)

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
        x = self.unpatchify(x, grid_sizes)
        x = torch.stack(x)
        if self.teacache is not None and cond_flag:
            self.teacache.cnt += 1
            if self.teacache.cnt == self.teacache.num_steps:
                self.teacache.reset()
        return x
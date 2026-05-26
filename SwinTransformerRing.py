import argparse
import os
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as T

#モ�?ル関連

#utils
def to_2tuple(x):
    if isinstance(x, tuple):
        return x
    return (x, x)

def drop_path(x: torch.Tensor, drop_prob:float=0.0, training: bool=False):
    if drop_prob == 0.0 or not training:
        return x
    
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim -1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob: float=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)

class MLP(nn.Module):
    #fc GELU Drop fc Drop
    def __init__(
            self,
            in_features: int,
            hidden_features: Optional[int] = None,
            out_features: Optional[int] = None,
            drop: float = 0.0
    ):
        super().__init__()
        out_features = out_features if out_features is not None else in_features
        hidden_features = hidden_features if hidden_features is not None else in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)

        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)

        x = self.fc2(x)
        x = self.drop2(x)
        return x

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, H, W, C = x.shape
    
    x = x.view(B, H//window_size, window_size, W//window_size, window_size, C)

    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)

    return windows

def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    num_windows_per_img = (H//window_size) * (W//window_size)
    B = windows.shape[0] // num_windows_per_img

    x = windows.view(B, H//window_size, window_size, W//window_size, window_size, -1)

    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class WindowAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            window_size: Tuple[int, int],
            num_heads: int,
            qkv_bias: bool = True,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim*3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        #相対位置
        Wh, Ww = self.window_size
        self.relative_pos_bias_table = nn.Parameter(torch.zeros((2*Wh-1)*(2*Ww-1), num_heads))

        coords_h = torch.arange(Wh)
        coords_w = torch.arange(Ww)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += Wh - 1
        relative_coords[:, :, 1] += Ww - 1
        relative_coords[:, :, 0] *= (2 * Ww - 1)
        relative_pos_index = relative_coords.sum(-1)

        self.register_buffer("relative_pos_index", relative_pos_index)

        nn.init.trunc_normal_(self.relative_pos_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C//self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_pos_bias = self.relative_pos_bias_table[self.relative_pos_index.view(-1)].view(N, N, -1)
        relative_pos_bias = relative_pos_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_pos_bias.unsqueeze(0)

        #shiftwindow用
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B//nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            input_resolution: Tuple[int, int],
            num_heads: int,
            window_size: int = 7,
            shift_size: int = 0,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float = 0.0
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        H, W = input_resolution

        self.window_size = min(window_size, H, W)
        self.shift_size = 0 if self.window_size == min(H, W) and self.window_size < window_size else shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim=dim,
            window_size=(self.window_size, self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim*mlp_ratio),
            drop=drop,
        )

        #shiftwindow用
        if self.shift_size > 0:
            pad_r = (self.window_size - W % self.window_size) % self.window_size
            pad_b = (self.window_size - H % self.window_size) % self.window_size
            Hp, Wp, = H + pad_b, W + pad_r

            img_mask = torch.zeros((1, Hp, Wp, 1))
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for hs in h_slices:
                for ws in w_slices:
                    img_mask[:, hs, ws, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size*self.window_size)

            attn_mask = mask_windows.unsqueeze(1) -mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, 0.0)

            self.register_buffer("attn_mask", attn_mask)
        else:
            self.register_buffer("attn_mask", None)


    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape

        res = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))  # pad W, then H (BHWC)
        Hp, Wp = x.shape[1], x.shape[2]

        #サイクルシフト
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        #ウインドウ�?割
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        #atttention
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        #ウインドウ合�?
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        #サイクルシフト戻�?
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        #パディング消し
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        x = res + self.drop_path(x)

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class PatchMerging(nn.Module):
    def __init__(
            self,
            input_resolution: Tuple[int, int],
            dim: int,
            norm_layer: nn.Module = nn.LayerNorm
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        
        self.reduction = nn.Linear(4*dim, 2*dim, bias=False)
        self.norm = norm_layer(4*dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        x = torch.cat([x0, x1, x2, x3], dim=-1)

        x = x.view(B, -1, 4*C)

        x = self.norm(x)
        x = self.reduction(x)
        return x

class BasicLayer(nn.Module):
    def __init__(
            self,
            dim: int,
            input_resolution: Tuple[int, int],
            depth: int,
            num_heads: int,
            window_size: int,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float = 0.0,
            downsample: Optional[nn.Module] = None
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        #drop_pathがリスト�?�時用
        if isinstance(drop_path, (list, tuple)):
            assert len(drop_path) == depth, "drop_path list length must match depth"
            dpr = list(drop_path)
        else:
            dpr = [drop_path for _ in range(depth)]

        self.blocks = nn.ModuleList([
            RingSwinBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                ring_size=1,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=dpr[i],
            )
            for i in range(depth)
        ])

        self.downsample = downsample(input_resolution, dim) if downsample is not None else None

    def forward(self, x):
        for block in self.blocks:
            x = block(x)

        if self.downsample is not None:
            x = self.downsample(x)

        return x

class PatchEmbed(nn.Module):
    def __init__(
            self,
            img_size: int = 224,
            patch_size: int = 4,
            in_chn: int = 3,
            embed_dim: int = 96,
            norm_layer: Optional[nn.Module] = nn.LayerNorm
    ):
        super().__init__()

        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size

        self.grid_size = (img_size[0]//patch_size[0], img_size[1]//patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(in_chn, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.proj(x)

        x = x.flatten(2).transpose(1, 2)

        if self.norm is not None:
            x = self.norm(x)

        return x

class SwinTransformer(nn.Module):
    def __init__(
            self,
            img_size: int = 224,
            patch_size: int = 4,
            in_chn: int = 3,
            num_classes: int = 100,
            embed_dim: int = 96,
            depth: Tuple[int, int, int, int] = (1, 1, 3, 1),
            num_heads: Tuple[int, int, int, int] = (3, 6, 12, 24),
            window_size: int = 7,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            drop_path_rate: float = 0.1
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depth)
        self.embed_dim = embed_dim

        #PatchEmbed
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chn=in_chn,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.num_features = int(embed_dim*(2**(self.num_layers-1)))

        total_blocks = sum(depth)
        dpr = torch.linspace(0, drop_path_rate, total_blocks).tolist()

        self.layers = nn.ModuleList()
        resolution = self.patch_embed.grid_size  # (H/patch, W/patch) -> �?: (56,56)
        dim = embed_dim
        dp_idx = 0

        for stage in range(self.num_layers):
            stage_depth = depth[stage]
            heads = num_heads[stage]

            # stage1-3はPatchMergingあり、stage4は無�?
            downsample = PatchMerging if stage < self.num_layers - 1 else None

            layer = BasicLayer(
                dim=dim,
                input_resolution=resolution,
                depth=stage_depth,
                num_heads=heads,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[dp_idx: dp_idx + stage_depth],
                downsample=downsample,
            )
            self.layers.append(layer)

            dp_idx += stage_depth

            if downsample is not None:
                resolution = (resolution[0] // 2, resolution[1] // 2)
                dim = dim * 2

        self.norm = nn.LayerNorm(self.num_features)
        self.head = nn.Linear(self.num_features, num_classes)

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)

        x = x.mean(dim=1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

def window_partition_ring_kv(
    x: torch.Tensor,
    window_size: int,
    ring_size: int = 1,
) -> torch.Tensor:
    """
    x: (B, H, W, C)

    return:
        kv_windows: (B*num_windows, ext_size*ext_size, C)

    �?:
        window_size=7, ring_size=1
        ext_size = 9
        各windowごとに 9x9 のK/V候補を�?り�?��?
    """
    B, H, W, C = x.shape

    ext_size = window_size + 2 * ring_size

    # BHWC -> BCHW
    x = x.permute(0, 3, 1, 2).contiguous()

    # stride=window_size にすることで�?
    # 通常の window_partition と同じ個数のwindowを作る
    patches = F.unfold(
        x,
        kernel_size=ext_size,
        stride=window_size,
        padding=ring_size,
    )
    # patches: (B, C*ext_size*ext_size, num_windows)

    num_windows = patches.shape[-1]

    # (B, num_windows, C*ext_size*ext_size)
    patches = patches.transpose(1, 2).contiguous()

    # (B*num_windows, C, ext_size, ext_size)
    patches = patches.view(B * num_windows, C, ext_size, ext_size)

    # (B*num_windows, ext_size, ext_size, C)
    patches = patches.permute(0, 2, 3, 1).contiguous()

    # (B*num_windows, ext_size*ext_size, C)
    kv_windows = patches.view(B * num_windows, ext_size * ext_size, C)

    return kv_windows

class RingWindowAttention(nn.Module):
    """
    Q は通常 window �? token�?
    K, V は window の周囲1周を含む拡張 window token�?

    q_tokens:  (B*num_windows, ws*ws, C)
    kv_tokens: (B*num_windows, ext_size*ext_size, C)
    return:    (B*num_windows, ws*ws, C)
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        ring_size: int = 1,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.ring_size = ring_size
        self.ext_size = window_size + 2 * ring_size
        self.num_heads = num_heads

        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        # Q は中央の通常 window から作る
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)

        # K, V は一回り大きい window から作る
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # 最初�?�相対位置バイアスな�?
        # Q: ws*ws
        # K,V: ext_size*ext_size
        # なので通常の Swin の relative_position_bias とは形が違�?

    def forward(
        self,
        q_tokens: torch.Tensor,
        kv_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        q_tokens:
            (B_, ws*ws, C)

        kv_tokens:
            (B_, ext_size*ext_size, C)

        return:
            (B_, ws*ws, C)
        """

        B_, Nq, C = q_tokens.shape
        _, Nk, C_kv = kv_tokens.shape

        assert C == self.dim
        assert C_kv == self.dim
        assert Nq == self.window_size * self.window_size
        assert Nk == self.ext_size * self.ext_size

        # Q
        q = self.q_proj(q_tokens)
        q = q.view(B_, Nq, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)
        # q: (B_, heads, Nq, head_dim)

        # K
        k = self.k_proj(kv_tokens)
        k = k.view(B_, Nk, self.num_heads, self.head_dim)
        k = k.permute(0, 2, 1, 3)
        # k: (B_, heads, Nk, head_dim)

        # V
        v = self.v_proj(kv_tokens)
        v = v.view(B_, Nk, self.num_heads, self.head_dim)
        v = v.permute(0, 2, 1, 3)
        # v: (B_, heads, Nk, head_dim)

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # attn: (B_, heads, Nq, Nk)

        # 今回は shift を使わな�?想定なので mask は基本 None
        if mask is not None:
            attn = attn + mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # weighted sum
        x = attn @ v
        # x: (B_, heads, Nq, head_dim)

        x = x.transpose(1, 2).contiguous()
        x = x.view(B_, Nq, C)

        x = self.proj(x)
        x = self.proj_drop(x)

        return x

class RingSwinBlock(nn.Module):
    """
    Q は通常 window�?
    K, V は window の周囲1周を含む拡張 window�?

    入�?:
        x: (B, H*W, C)

    出�?:
        x: (B, H*W, C)
    """

    def __init__(
        self,
        dim: int,
        input_resolution: Tuple[int, int],
        num_heads: int,
        window_size: int = 7,
        ring_size: int = 1,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        H, W = input_resolution
        self.window_size = min(window_size, H, W)
        self.ring_size = ring_size

        self.norm1 = nn.LayerNorm(dim)

        self.attn = RingWindowAttention(
            dim=dim,
            window_size=self.window_size,
            num_heads=num_heads,
            ring_size=self.ring_size,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)

        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape

        assert L == H * W, "input feature has wrong size"
        assert C == self.dim, "input channel has wrong dim"

        shortcut = x

        # norm
        x = self.norm1(x)

        # (B, H*W, C) -> (B, H, W, C)
        x = x.view(B, H, W, C)

        # window_size で割り�??れるようにpadding
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size

        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))

        Hp, Wp = x.shape[1], x.shape[2]

        # -----------------------------
        # Q用?��通常 window
        # -----------------------------
        q_windows = window_partition(x, self.window_size)
        q_windows = q_windows.view(
            -1,
            self.window_size * self.window_size,
            C,
        )

        # -----------------------------
        # K,V用?��周囲1周を含む拡張 window
        # -----------------------------
        kv_windows = window_partition_ring_kv(
            x,
            window_size=self.window_size,
            ring_size=self.ring_size,
        )
        # kv_windows:
        # (B*num_windows, (window_size+2*ring_size)^2, C)

        # -----------------------------
        # Ring Window Attention
        # -----------------------------
        attn_windows = self.attn(
            q_tokens=q_windows,
            kv_tokens=kv_windows,
            mask=None,
        )
        # attn_windows:
        # (B*num_windows, window_size*window_size, C)

        # -----------------------------
        # windowを�??に戻�?
        # 出力�?�Q側と同じwindow_size x window_size
        # -----------------------------
        attn_windows = attn_windows.view(
            -1,
            self.window_size,
            self.window_size,
            C,
        )

        x = window_reverse(
            attn_windows,
            self.window_size,
            Hp,
            Wp,
        )

        # paddingを削除
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        # (B, H, W, C) -> (B, H*W, C)
        x = x.view(B, H * W, C)

        # residual connection
        x = shortcut + self.drop_path(x)

        # MLP
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

#学習データ関連
def CIFAR10_Loader(data_dir: str, batch_size: int, num_workers: int):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = T.Compose([
        T.Resize(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader

def ImageNet100_Loader(batch_size: int, num_workers: int):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_tf = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    val_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.ImageFolder(
        root=r"C:\Users\kuron\zikken_tra",
        transform=train_tf
    )

    test_set = torchvision.datasets.ImageFolder(
        root=r"C:\Users\kuron\zikken_tes",
        transform=val_tf
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print("num_classes =", len(train_set.classes))
    print("train =", len(train_set))
    print("test =", len(test_set))

    return train_loader, test_loader

#学習�?�評価関連
def train_one_epoch(model, loader, optimizer, scaler, device, use_amp: bool):
    model.train()
    total, correct, loss_sum =0, 0, 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = F.cross_entropy(logits, y)

        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return loss_sum/total, correct/total

def run_experiment(args, run_id: int):
    # seed?�?run ごとにずらす�?
    seed = args.seed + run_id
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device)

    train_loader, test_loader = ImageNet100_Loader(args.batch_size, args.num_workers)

    model = SwinTransformer(
        img_size=224,
        patch_size=4,
        in_chn=3,
        num_classes=100,
        embed_dim=96,
        depth=(1, 1, 3, 1),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        drop_path_rate=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    use_amp = (not args.no_amp) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_acc = 0.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scaler, device, use_amp
        )
        test_loss, test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        best_acc = max(best_acc, test_acc)

        print(
            f"[Run {run_id}] "
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train acc {train_acc:.4f} | test acc {test_acc:.4f}"
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t0

    return {
        "run": run_id,
        "best_acc": best_acc,
        "final_acc": test_acc,
        "time": total_time,
    }

def main():
    # 実行時オプション
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--hidden_dim", type=int, default=1024)
    p.add_argument("--drop", type=float, default=0.0)

    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--save_dir", type=str, default="./checkpoints_mlp")
    p.add_argument("--log_file", type=str, default="imagenet100_logteian1e3noamp.txt")

    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)

    train_loader, test_loader = ImageNet100_Loader(args.batch_size, args.num_workers)

    model = SwinTransformer(
        img_size=224,
        patch_size=4,
        in_chn=3,
        num_classes=100,
        embed_dim=96,
        depth=(1,1,3,1),  # �? Ring版ならこれ推奨
        num_heads=(3,6,12,24),
        window_size=7,
        drop_path_rate=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = (not args.no_amp) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    os.makedirs(args.save_dir, exist_ok=True)

    best_acc = 0.0
    log_path = os.path.join(args.save_dir, args.log_file)

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(
            "epoch,"
            "train_loss,"
            "train_acc,"
            "test_loss,"
            "test_acc,"
            "best_acc,"
            "epoch_time\n"
        )
    #合計時間計測
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_sum = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        test_loss, test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "acc": best_acc, "args": vars(args)},
                os.path.join(args.save_dir, "best.pt"),
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        epoch_time = t1 - t0

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.4f} | "
            f"best {best_acc:.4f} | "
            f"time {epoch_time:.2f}s"
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},"
                f"{train_loss:.6f},"
                f"{train_acc:.6f},"
                f"{test_loss:.6f},"
                f"{test_acc:.6f},"
                f"{best_acc:.6f},"
                f"{epoch_time:.2f}\n"
        )
        # =======================

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1_sum = time.perf_counter()
    total_time = t1_sum - t0_sum
    print("Done. Best test acc:", best_acc)
    print(f"Total time: {total_time:.2f} s | Avg/epoch: {total_time/args.epochs:.2f} s")

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(
            f"\nBestAcc,{best_acc:.6f}\n"
            f"TotalTime,{total_time:.2f}\n"
            f"AvgEpoch,{total_time/args.epochs:.2f}\n"
        )

if __name__ == "__main__":
    main()
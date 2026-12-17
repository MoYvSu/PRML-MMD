"""Multimodal Zero-Conv residual injection wrapper for D-FINE-XLarge (RGB + IR + Physical Depth)."""

import copy
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from transformers import AutoConfig, DFineForObjectDetection


MAX_DEPTH_MM = 20_000.0
LOG_MAX_DEPTH_M = math.log1p(MAX_DEPTH_MM / 1000.0)


def encode_physical_depth(raw_depth: np.ndarray, include_raw_int: bool = False) -> np.ndarray:
    """Convert raw uint16 (mm) or uint8 depth image to float32 depth channels.

    - Channel 0 (valid_mask): 1.0 where sensor depth > 0, else 0.0.
    - Channel 1 (near_log_depth): smooth [0, 1] representation where closer valid objects have higher
      response (~1.0), far objects (~20m) decay smoothly toward ~0.15, and invalid pixels are 0.0.
    - Optional Channel 2 (depth_int_norm, when include_raw_int=True): exact integer physical depth
      scaled by 1/32768.0 so GPU DepthRECStem can recover exact 15-bit Gray-code bit planes.
      Both .png (uint16 mm) and .jpg (uint8, shifted << 6 into b6..b13) share the same polarity
      (small non-zero = near, large = far).
    """
    if raw_depth.ndim == 3:
        if raw_depth.shape[2] == 1:
            raw_depth = raw_depth[:, :, 0]
        elif raw_depth.shape[2] == 3:
            raw_depth = cv2.cvtColor(raw_depth, cv2.COLOR_BGR2GRAY)
        elif raw_depth.shape[2] == 4:
            raw_depth = cv2.cvtColor(raw_depth, cv2.COLOR_BGRA2GRAY)

    valid = (raw_depth > 0).astype(np.float32)
    if raw_depth.dtype == np.uint16:
        depth_m = np.minimum(raw_depth.astype(np.float32), MAX_DEPTH_MM) / 1000.0
        log_norm = np.log1p(depth_m) / LOG_MAX_DEPTH_M  # [0, 1]
        near_depth = (1.0 - 0.85 * log_norm) * valid
        raw_int = np.minimum(raw_depth.astype(np.int32), int(MAX_DEPTH_MM))
    else:
        # 8-bit depth (.jpg domain): keep normalized [0, 1] masked by valid readings.
        near_depth = (raw_depth.astype(np.float32) / 255.0) * valid
        # Align 8-bit values into b6..b13 (same polarity: small=near, large=far; b0..b5=0).
        raw_int = raw_depth.astype(np.int32) << 6

    if include_raw_int:
        depth_int_norm = (raw_int.astype(np.float32) / 32768.0) * valid
        return np.stack([valid, near_depth, depth_int_norm], axis=-1).astype(np.float32)
    return np.stack([valid, near_depth], axis=-1).astype(np.float32)


def read_three_modal_arrays(visible_path: Path, include_raw_int: bool = False):
    """Load spatially aligned RGB (H,W,3 uint8), IR (H,W,3 uint8), and physical depth (H,W,2|3 float32)."""
    parts = list(visible_path.parts)
    if "visible" not in parts[:-1]:
        raise ValueError(f"Expected image inside a 'visible' directory: {visible_path}")
    idx = max(i for i, part in enumerate(parts[:-1]) if part == "visible")

    def _peer(modality: str) -> Path:
        copied = parts.copy()
        copied[idx] = modality
        p = Path(*copied)
        if not p.is_file():
            raise FileNotFoundError(f"Missing {modality} image: {p}")
        return p

    vis_bgr = cv2.imread(str(visible_path), cv2.IMREAD_COLOR)
    ir_bgr = cv2.imread(str(_peer("infrared")), cv2.IMREAD_COLOR)
    raw_depth = cv2.imread(str(_peer("depth")), cv2.IMREAD_UNCHANGED)
    if vis_bgr is None or ir_bgr is None or raw_depth is None:
        raise ValueError(f"Failed to decode multimodal triplet for {visible_path}")

    rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    ir = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB)
    depth_ch = encode_physical_depth(raw_depth, include_raw_int=include_raw_int)

    h, w = rgb.shape[:2]
    if ir.shape[:2] != (h, w):
        ir = cv2.resize(ir, (w, h), interpolation=cv2.INTER_LINEAR)
    if depth_ch.shape[:2] != (h, w):
        depth_ch = cv2.resize(depth_ch, (w, h), interpolation=cv2.INTER_NEAREST)
    return rgb, ir, depth_ch


class ConvGNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, g: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=k // 2, groups=g, bias=False)
        groups = min(32, c_out)
        while c_out % groups != 0:
            groups //= 2
        self.norm = nn.GroupNorm(groups, c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class AuxResStage(nn.Module):
    """Downsample by 2x followed by a residual refinement block."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.down = ConvGNAct(c_in, c_out, k=3, s=2)
        self.block = nn.Sequential(
            ConvGNAct(c_out, c_out, k=3, s=1),
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(min(32, c_out), c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        return self.act(x + self.block(x))


class AuxModalityPyramid(nn.Module):
    """Lightweight decoupled-stem encoder for IR (3ch) + Physical Depth (2ch).

    Produces stride 8 / 16 / 32 feature maps matching D-FINE's stage2 / stage3 / stage4 resolutions.
    """

    def __init__(self, out_channels=(128, 256, 512)):
        super().__init__()
        # Decoupled stems preserve physical distinction between thermal radiance and metric geometry.
        self.ir_stem = nn.Sequential(
            ConvGNAct(3, 32, k=3, s=2),   # stride 2
            ConvGNAct(32, 48, k=3, s=2),  # stride 4
        )
        self.depth_stem = nn.Sequential(
            ConvGNAct(2, 24, k=3, s=2),   # stride 2
            ConvGNAct(24, 32, k=3, s=2),  # stride 4
        )
        self.stem_merge = ConvGNAct(80, 96, k=3, s=1)

        self.stage2 = AuxResStage(96, out_channels[0])               # stride 8
        self.stage3 = AuxResStage(out_channels[0], out_channels[1])  # stride 16
        self.stage4 = AuxResStage(out_channels[1], out_channels[2])  # stride 32

    def forward(self, ir: torch.Tensor, depth: torch.Tensor):
        f_ir = self.ir_stem(ir)
        f_d = self.depth_stem(depth)
        f = self.stem_merge(torch.cat([f_ir, f_d], dim=1))
        s2 = self.stage2(f)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return [s2, s3, s4]


class CrossModalGatedZeroFusion(nn.Module):
    """Spatial + channel gated Zero-Conv residual injection from aux modality features into RGB features.

    - A 3x3 depthwise + 1x1 projection aligns slight cross-sensor parallax.
    - A bidirectional RGB+Aux gate dynamically weights where thermal/depth should contribute.
    - A zero-initialized 1x1 projection ensures step-0 output is identical to pretrained RGB D-FINE.
    """

    def __init__(self, rgb_channels: int, aux_channels: int, gate_dim: int = 64):
        super().__init__()
        self.aux_align = nn.Sequential(
            ConvGNAct(aux_channels, aux_channels, k=3, s=1, g=aux_channels),
            ConvGNAct(aux_channels, rgb_channels, k=1, s=1),
        )
        self.rgb_reduce = ConvGNAct(rgb_channels, gate_dim, k=1, s=1)
        self.aux_reduce = ConvGNAct(aux_channels, gate_dim, k=1, s=1)

        self.spatial_gate = nn.Sequential(
            ConvGNAct(gate_dim * 2, gate_dim, k=3, s=1),
            nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_dim * 2, gate_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_dim, rgb_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.zero_conv = nn.Conv2d(rgb_channels, rgb_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)

        self.last_rel_energy = 0.0

    def forward(self, rgb_feat: torch.Tensor, aux_feat: torch.Tensor) -> torch.Tensor:
        if aux_feat.shape[-2:] != rgb_feat.shape[-2:]:
            aux_feat = nn.functional.interpolate(
                aux_feat, size=rgb_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        aligned = self.aux_align(aux_feat)
        joint = torch.cat([self.rgb_reduce(rgb_feat), self.aux_reduce(aux_feat)], dim=1)
        g_spatial = self.spatial_gate(joint)
        g_channel = self.channel_gate(joint)
        delta = self.zero_conv(aligned * g_spatial * g_channel)
        with torch.no_grad():
            denom = rgb_feat.detach().float().norm().clamp_min(1e-6)
            self.last_rel_energy = float(delta.detach().float().norm() / denom)
        return rgb_feat + delta


class ZeroConvThreeModalBackbone(nn.Module):
    """Drop-in replacement for DFineConvEncoder that accepts 8-channel [RGB(3), IR(3), Depth(2)] inputs."""

    def __init__(self, rgb_backbone: nn.Module, rgb_channels=(512, 1024, 2048), aux_channels=(128, 256, 512)):
        super().__init__()
        self.rgb_backbone = rgb_backbone
        self.aux_encoder = AuxModalityPyramid(out_channels=aux_channels)
        self.fusions = nn.ModuleList(
            [CrossModalGatedZeroFusion(c_rgb, c_aux) for c_rgb, c_aux in zip(rgb_channels, aux_channels, strict=True)]
        )

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        if pixel_values.shape[1] != 8:
            raise ValueError(f"Expected 8 channels [RGB(3), IR(3), Depth(2)], got {pixel_values.shape[1]}")
        rgb = pixel_values[:, 0:3]
        ir = pixel_values[:, 3:6]
        depth = pixel_values[:, 6:8]

        rgb_outs = self.rgb_backbone(rgb, pixel_mask)
        aux_feats = self.aux_encoder(ir, depth)

        fused_outs = []
        for (rgb_feat, mask), aux_feat, fusion in zip(rgb_outs, aux_feats, self.fusions, strict=True):
            fused_outs.append((fusion(rgb_feat, aux_feat), mask))
        return fused_outs

    def injection_energies(self):
        return [round(f.last_rel_energy, 4) for f in self.fusions]


class DepthStem(nn.Module):
    """Tiny stride-8 encoder for the 2-channel physical depth input."""

    def __init__(self, c_out: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            ConvGNAct(2, 16, k=3, s=2),
            ConvGNAct(16, 32, k=3, s=2),
            ConvGNAct(32, c_out, k=3, s=2),
            ConvGNAct(c_out, c_out, k=3, s=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DepthRECStem(nn.Module):
    """OWL-Net-inspired Bit-Plane Depth Encoder (REC) using 12 Gray-code bit planes (b3..b14).

    Decomposes exact integer physical depth (0..20,000 mm; .jpg uint8 shifted << 6 into b6..b13)
    into Gray-code binary bit planes spanning 8 mm -> 16.4 m in log-2 steps. Computes per-image
    bit variability beta = 4*rho*(1-rho) and spatial coherence phi = clip(1 - d/(2*rho*(1-rho)+eps))
    to form bit significance r = beta * phi, refined by a tiny MLP to dynamically reweight bit planes
    before stride-8 convolutional encoding.
    """

    def __init__(self, c_out: int = 64, bit_start: int = 3, bit_end: int = 14):
        super().__init__()
        shifts = torch.arange(bit_start, bit_end + 1, dtype=torch.int32).view(1, -1, 1, 1)
        self.register_buffer("bit_shifts", shifts, persistent=False)
        n_bits = int(bit_end - bit_start + 1)
        self.bit_mlp = nn.Sequential(
            nn.Linear(n_bits, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, n_bits),
        )
        # Start near neutral modulation so step-0 weighting equals exact physical r = beta * phi.
        nn.init.zeros_(self.bit_mlp[-1].weight)
        nn.init.zeros_(self.bit_mlp[-1].bias)
        self.net = nn.Sequential(
            ConvGNAct(2 + n_bits, 24, k=1, s=1),
            ConvGNAct(24, 24, k=3, s=2),
            ConvGNAct(24, 32, k=3, s=2),
            ConvGNAct(32, c_out, k=3, s=2),
            ConvGNAct(c_out, c_out, k=3, s=1),
        )
        self.last_bit_weights = [0.0] * n_bits

    def forward(self, depth_3ch: torch.Tensor) -> torch.Tensor:
        valid = depth_3ch[:, 0:1]
        near = depth_3ch[:, 1:2]
        d_norm = depth_3ch[:, 2]

        with torch.no_grad():
            d_int = torch.round(d_norm.float() * 32768.0).to(torch.int32).clamp_(0, 32767)
            d_int = d_int * (valid[:, 0] > 0.5).to(torch.int32)
            # Gray code flips only 1 bit across adjacent depth boundaries.
            g_int = d_int ^ (d_int >> 1)
            bp_f = ((g_int.unsqueeze(1) >> self.bit_shifts) & 1).float()  # [B, 12, H, W]

            rho = bp_f.mean(dim=(-2, -1))
            beta = 4.0 * rho * (1.0 - rho)
            dx = (bp_f[..., :, 1:] - bp_f[..., :, :-1]).abs().mean(dim=(-2, -1))
            dy = (bp_f[..., 1:, :] - bp_f[..., :-1, :]).abs().mean(dim=(-2, -1))
            d_var = 0.5 * (dx + dy)
            phi = (1.0 - d_var / (2.0 * rho * (1.0 - rho) + 1e-5)).clamp_(0.0, 1.0)
            sig_r = beta * phi  # [B, 12]

        sig_r_t = sig_r.to(depth_3ch.dtype)
        bit_w = sig_r_t * (1.0 + torch.tanh(self.bit_mlp(sig_r_t)))  # [B, 12]
        with torch.no_grad():
            self.last_bit_weights = [round(float(x), 3) for x in bit_w.detach().float().mean(dim=0).tolist()]

        bp_weighted = bp_f.to(depth_3ch.dtype) * bit_w[:, :, None, None]
        x = torch.cat([valid, near, bp_weighted], dim=1)
        return self.net(x)


class DepthRECStemV2(nn.Module):
    """Depth-REC v2: valid-masked OWL-Net bit significance + continuous soft Gray-code bit-waves.

    Fixes two v1 flaws:
    1. Computes occupancy rho, Bernoulli variability beta, and spatial coherence phi STRICTLY over
       valid depth pixels (valid > 0.5) and adjacent valid pixel pairs, preventing sparse/local-tile
       zero-depth regions from inflating phi on noisy low bits.
    2. Applies bit significance weights to continuous triangular bit-waves B_k^soft(d) in [0, 1]
       (continuous counterpart of Gray-code bit planes), preserving 2^k mm log-scale boundary
       sensitivity without creating discontinuous 0->1 zebra contour edges on smooth sloped ground.
    """

    def __init__(self, c_out: int = 64, bit_start: int = 3, bit_end: int = 14):
        super().__init__()
        shifts = torch.arange(bit_start, bit_end + 1, dtype=torch.int32).view(1, -1, 1, 1)
        scales = (2.0 ** torch.arange(bit_start, bit_end + 1, dtype=torch.float32)).view(1, -1, 1, 1)
        self.register_buffer("bit_shifts", shifts, persistent=False)
        self.register_buffer("bit_scales", scales, persistent=False)
        n_bits = int(bit_end - bit_start + 1)
        self.bit_mlp = nn.Sequential(
            nn.Linear(n_bits, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, n_bits),
        )
        nn.init.zeros_(self.bit_mlp[-1].weight)
        nn.init.zeros_(self.bit_mlp[-1].bias)
        self.net = nn.Sequential(
            ConvGNAct(2 + n_bits, 24, k=1, s=1),
            ConvGNAct(24, 24, k=3, s=2),
            ConvGNAct(24, 32, k=3, s=2),
            ConvGNAct(32, c_out, k=3, s=2),
            ConvGNAct(c_out, c_out, k=3, s=1),
        )
        self.last_bit_weights = [0.0] * n_bits

    def forward(self, depth_3ch: torch.Tensor) -> torch.Tensor:
        valid = (depth_3ch[:, 0:1] > 0.5).to(depth_3ch.dtype)
        near = depth_3ch[:, 1:2] * valid
        d_norm = depth_3ch[:, 2]

        with torch.no_grad():
            valid_f = valid.float()
            valid_cnt = valid_f.sum(dim=(-2, -1)).clamp_min(1.0)  # [B, 1]
            has_valid = (valid_f.sum(dim=(-2, -1)) >= 64.0).float()  # [B, 1]

            d_float = torch.round(d_norm.float() * 32768.0).clamp_(0.0, 32767.0) * valid_f[:, 0]
            d_int = d_float.to(torch.int32)
            # Discrete Gray-code bit planes for valid-masked (beta, phi) significance estimation.
            g_int = d_int ^ (d_int >> 1)
            bp_bin = ((g_int.unsqueeze(1) >> self.bit_shifts) & 1).float()  # [B, 12, H, W]

            rho = (bp_bin * valid_f).sum(dim=(-2, -1)) / valid_cnt  # [B, 12]
            beta = 4.0 * rho * (1.0 - rho)

            vx = valid_f[..., :, 1:] * valid_f[..., :, :-1]
            vy = valid_f[..., 1:, :] * valid_f[..., :-1, :]
            vx_cnt = vx.sum(dim=(-2, -1)).clamp_min(1.0)
            vy_cnt = vy.sum(dim=(-2, -1)).clamp_min(1.0)
            dx = ((bp_bin[..., :, 1:] - bp_bin[..., :, :-1]).abs() * vx).sum(dim=(-2, -1)) / vx_cnt
            dy = ((bp_bin[..., 1:, :] - bp_bin[..., :-1, :]).abs() * vy).sum(dim=(-2, -1)) / vy_cnt
            d_var = 0.5 * (dx + dy)
            phi = (1.0 - d_var / (2.0 * rho * (1.0 - rho) + 1e-5)).clamp_(0.0, 1.0)
            sig_r = beta * phi * has_valid  # [B, 12]

            # Continuous soft Gray-code bit-waves: zero step-edge artifacts on smooth sloped ground.
            bp_soft = (1.0 - (torch.remainder(d_float.unsqueeze(1) / self.bit_scales, 2.0) - 1.0).abs()) * valid_f

        sig_r_t = sig_r.to(depth_3ch.dtype)
        bit_w = sig_r_t * (1.0 + torch.tanh(self.bit_mlp(sig_r_t)))
        with torch.no_grad():
            self.last_bit_weights = [round(float(x), 3) for x in bit_w.detach().float().mean(dim=0).tolist()]

        bp_weighted = bp_soft.to(depth_3ch.dtype) * bit_w[:, :, None, None]
        x = torch.cat([valid, near, bp_weighted], dim=1)
        return self.net(x)


class DecoupledMidFusion(nn.Module):
    """Decoupled IR + Valid-Depth-Gated Zero-Conv fusion at stride 8.

    Separates IR (un-normalized pretrained HGNetV2 activations) and Depth-REC (GroupNorm activations)
    into independent normalized gated Zero-Conv residual paths so IR norm cannot drown out Depth-REC,
    and explicitly multiplies the depth residual by the downsampled valid depth mask so zero-depth
    regions (72% of tiny targets, 78% of .jpg) receive strictly zero depth bias leakage.
    """

    def __init__(self, c_rgb: int, c_ir: int, c_depth: int, gate_dim: int = 64):
        super().__init__()
        self.ir_proj = nn.Sequential(
            ConvGNAct(c_ir, c_rgb, k=1, s=1),
            ConvGNAct(c_rgb, c_rgb, k=3, s=1, g=c_rgb),
        )
        self.depth_proj = nn.Sequential(
            ConvGNAct(c_depth, c_rgb, k=1, s=1),
            ConvGNAct(c_rgb, c_rgb, k=3, s=1, g=c_rgb),
        )
        self.rgb_reduce = ConvGNAct(c_rgb, gate_dim, k=1, s=1)
        self.ir_reduce = ConvGNAct(c_rgb, gate_dim, k=1, s=1)
        self.depth_reduce = ConvGNAct(c_rgb, gate_dim, k=1, s=1)

        self.ir_spatial_gate = nn.Sequential(
            ConvGNAct(gate_dim * 2, gate_dim, k=3, s=1),
            nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.ir_channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_dim * 2, gate_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_dim, c_rgb, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.depth_spatial_gate = nn.Sequential(
            ConvGNAct(gate_dim * 2, gate_dim, k=3, s=1),
            nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.depth_channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_dim * 2, gate_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_dim, c_rgb, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.ir_zero_conv = nn.Conv2d(c_rgb, c_rgb, kernel_size=1, bias=True)
        self.depth_zero_conv = nn.Conv2d(c_rgb, c_rgb, kernel_size=1, bias=True)
        nn.init.zeros_(self.ir_zero_conv.weight)
        nn.init.zeros_(self.ir_zero_conv.bias)
        nn.init.zeros_(self.depth_zero_conv.weight)
        nn.init.zeros_(self.depth_zero_conv.bias)

        self.last_ir_energy = 0.0
        self.last_depth_energy = 0.0

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor, depth: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if ir.shape[-2:] != rgb.shape[-2:]:
            ir = nn.functional.interpolate(ir, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        if depth.shape[-2:] != rgb.shape[-2:]:
            depth = nn.functional.interpolate(depth, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        valid_s2 = nn.functional.adaptive_avg_pool2d((valid_mask > 0.5).to(rgb.dtype), rgb.shape[-2:])

        rgb_r = self.rgb_reduce(rgb)

        ir_f = self.ir_proj(ir)
        joint_ir = torch.cat([rgb_r, self.ir_reduce(ir_f)], dim=1)
        delta_ir = self.ir_zero_conv(ir_f * self.ir_spatial_gate(joint_ir) * self.ir_channel_gate(joint_ir))

        d_f = self.depth_proj(depth)
        joint_d = torch.cat([rgb_r, self.depth_reduce(d_f)], dim=1)
        delta_d = self.depth_zero_conv(d_f * self.depth_spatial_gate(joint_d) * self.depth_channel_gate(joint_d))
        delta_d = delta_d * valid_s2

        with torch.no_grad():
            denom = rgb.detach().float().norm().clamp_min(1e-6)
            self.last_ir_energy = float(delta_ir.detach().float().norm() / denom)
            self.last_depth_energy = float(delta_d.detach().float().norm() / denom)
        return rgb + delta_ir + delta_d


class MidFusion(nn.Module):
    """Gated Zero-Conv injection of IR + depth features into the RGB stage-2 (stride 8) feature map."""

    def __init__(self, c_rgb: int, c_ir: int, c_depth: int, gate_dim: int = 64):
        super().__init__()
        self.aux_proj = nn.Sequential(
            ConvGNAct(c_ir + c_depth, c_rgb, k=1, s=1),
            ConvGNAct(c_rgb, c_rgb, k=3, s=1, g=c_rgb),
        )
        self.rgb_reduce = ConvGNAct(c_rgb, gate_dim, k=1, s=1)
        self.aux_reduce = ConvGNAct(c_rgb, gate_dim, k=1, s=1)
        self.spatial_gate = nn.Sequential(
            ConvGNAct(gate_dim * 2, gate_dim, k=3, s=1),
            nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_dim * 2, gate_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_dim, c_rgb, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.zero_conv = nn.Conv2d(c_rgb, c_rgb, kernel_size=1, bias=True)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)
        self.last_rel_energy = 0.0

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor, depth: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if ir.shape[-2:] != rgb.shape[-2:]:
            ir = nn.functional.interpolate(ir, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        if depth.shape[-2:] != rgb.shape[-2:]:
            depth = nn.functional.interpolate(depth, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        aux = self.aux_proj(torch.cat([ir, depth], dim=1))
        joint = torch.cat([self.rgb_reduce(rgb), self.aux_reduce(aux)], dim=1)
        delta = self.zero_conv(aux * self.spatial_gate(joint) * self.channel_gate(joint))
        if valid_mask is not None:
            vm = nn.functional.adaptive_avg_pool2d(valid_mask.to(rgb.dtype), rgb.shape[-2:])
            delta = delta * vm
        with torch.no_grad():
            self.last_rel_energy = float(delta.detach().float().norm() / rgb.detach().float().norm().clamp_min(1e-6))
        return rgb + delta


class PretrainedIRMidFusionBackbone(nn.Module):
    """RGB HGNetV2 backbone with pretrained IR copy and zero-conv mid-level fusion.

    - multi_scale_ir=False ("midfusion"): pretrained IR stem + stages 1-2, fusion at stride 8 (s2).
    - multi_scale_ir=True  ("midfusion_ms"): adds pretrained IR stage 3 + stride-16 depth fusion at s3,
      plus explicit IR valid-border masking to suppress the ~10% pitch-black IR perspective edges.
    """

    def __init__(
        self,
        rgb_encoder: nn.Module,
        depth_channels: int = 64,
        use_depth_rec: bool = False,
        rec_version: int = 1,
        grad_ckpt: bool = False,
        multi_scale_ir: bool = False,
        mask_ir_border: bool = False,
    ):
        super().__init__()
        self.rgb_encoder = rgb_encoder
        self.use_depth_rec = use_depth_rec
        self.rec_version = rec_version if use_depth_rec else 0
        self.grad_ckpt = grad_ckpt
        self.multi_scale_ir = multi_scale_ir
        self.mask_ir_border = mask_ir_border or multi_scale_ir
        hg = rgb_encoder.model
        self.ir_embedder = copy.deepcopy(hg.embedder)
        self.ir_stage1 = copy.deepcopy(hg.encoder.stages[0])
        self.ir_stage2 = copy.deepcopy(hg.encoder.stages[1])
        with torch.no_grad():
            probe = torch.zeros(1, 3, 64, 64)
            p2 = hg.encoder.stages[1](hg.encoder.stages[0](hg.embedder(probe)))
            c_stage2 = p2.shape[1]
            c_stage3 = hg.encoder.stages[2](p2).shape[1]
        if self.rec_version == 2:
            self.depth_stem = DepthRECStemV2(depth_channels)
            self.fusion = DecoupledMidFusion(c_rgb=c_stage2, c_ir=c_stage2, c_depth=depth_channels)
        elif self.rec_version == 1:
            self.depth_stem = DepthRECStem(depth_channels)
            self.fusion = MidFusion(c_rgb=c_stage2, c_ir=c_stage2, c_depth=depth_channels)
        else:
            self.depth_stem = DepthStem(depth_channels)
            self.fusion = MidFusion(c_rgb=c_stage2, c_ir=c_stage2, c_depth=depth_channels)

        if self.multi_scale_ir:
            self.ir_stage3 = copy.deepcopy(hg.encoder.stages[2])
            self.depth_s3 = ConvGNAct(depth_channels, depth_channels, k=3, s=2)
            self.fusion_s3 = MidFusion(c_rgb=c_stage3, c_ir=c_stage3, c_depth=depth_channels, gate_dim=64)

    def _run_mod(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(mod, x, use_reentrant=False)
        return mod(x)

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        expected_c = 9 if self.use_depth_rec else 8
        if pixel_values.shape[1] != expected_c:
            raise ValueError(f"Expected {expected_c} channels for use_depth_rec={self.use_depth_rec}, got {pixel_values.shape[1]}")
        rgb, ir, depth = pixel_values[:, 0:3], pixel_values[:, 3:6], pixel_values[:, 6:expected_c]
        hg = self.rgb_encoder.model
        stages = hg.encoder.stages
        s0 = hg.embedder(rgb)
        s1 = self._run_mod(stages[0], s0)
        s2 = self._run_mod(stages[1], s1)

        ir0 = self.ir_embedder(ir)
        ir1 = self._run_mod(self.ir_stage1, ir0)
        ir2 = self._run_mod(self.ir_stage2, ir1)

        d2 = self._run_mod(self.depth_stem, depth)
        ir_valid = (ir.amax(dim=1, keepdim=True) > 0.015).to(rgb.dtype) if self.mask_ir_border else None
        if self.rec_version == 2:
            s2 = self.fusion(s2, ir2, d2, depth[:, 0:1])
        elif ir_valid is not None:
            s2 = self.fusion(s2, ir2, d2, valid_mask=ir_valid)
        else:
            s2 = self.fusion(s2, ir2, d2)

        s3 = self._run_mod(stages[2], s2)
        if self.multi_scale_ir:
            ir3 = self._run_mod(self.ir_stage3, ir2)
            d3 = self._run_mod(self.depth_s3, d2)
            s3 = self.fusion_s3(s3, ir3, d3, valid_mask=ir_valid)
        s4 = self._run_mod(stages[3], s3)
        out = []
        for feature_map in (s2, s3, s4):
            mask = nn.functional.interpolate(pixel_mask[None].float(), size=feature_map.shape[-2:]).to(torch.bool)[0]
            out.append((feature_map, mask))
        return out

    def injection_energies(self):
        if self.rec_version == 2:
            return [round(self.fusion.last_ir_energy, 4), round(self.fusion.last_depth_energy, 4), 0.0]
        if self.multi_scale_ir:
            return [round(self.fusion.last_rel_energy, 4), round(self.fusion_s3.last_rel_energy, 4), 0.0]
        return [round(self.fusion.last_rel_energy, 4), 0.0, 0.0]


class SpatialRGBIRFusion(nn.Module):
    """Non-zero spatially adaptive convex fusion between full RGB and full IR feature maps.

    Starts at softmax([init_rgb_bias, 0]) ~= [0.85, 0.15] so IR receives immediate gradient,
    and automatically falls back to 100% of the surviving modality on black IR borders or
    when RGB/IR is dropped during anti-laziness modality dropout.
    """

    def __init__(self, channels: int, gate_dim: int = 64, init_rgb_bias: float = 1.73):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Conv2d(channels * 2, gate_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, gate_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_dim, 2, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        with torch.no_grad():
            self.gate_net[-1].bias.copy_(torch.tensor([init_rgb_bias, 0.0]))
        self.last_ir_weight = 0.15

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor, rgb_valid: torch.Tensor, ir_valid: torch.Tensor) -> torch.Tensor:
        hw = f_rgb.shape[-2:]
        m_rgb = nn.functional.interpolate(rgb_valid.float(), size=hw, mode="area") > 0.05
        m_ir = nn.functional.interpolate(ir_valid.float(), size=hw, mode="area") > 0.05
        fr = f_rgb * m_rgb.to(f_rgb.dtype)
        fi = f_ir * m_ir.to(f_ir.dtype)
        logits = self.gate_net(torch.cat([fr, fi], dim=1)).float()
        l_rgb = logits[:, 0:1].masked_fill((~m_rgb) & m_ir, -1e4)
        l_ir = logits[:, 1:2].masked_fill((~m_ir) & m_rgb, -1e4)
        weights = torch.softmax(torch.cat([l_rgb, l_ir], dim=1), dim=1).to(f_rgb.dtype)
        with torch.no_grad():
            both = m_rgb & m_ir
            if both.any():
                self.last_ir_weight = float(weights[:, 1:2][both].float().mean())
        return weights[:, 0:1] * fr + weights[:, 1:2] * fi


class BiDirCrossExchangeBlock(nn.Module):
    """Lightweight bi-directional RGB<->IR cross-modal exchange inside backbone stages.

    - Local 3x3 depthwise conv provides spatial-misalignment tolerance (lens parallax).
    - Spatial-channel gated residual injects thermal hotspots into RGB and RGB edges into IR.
    - Strictly masked by (m_rgb & m_ir) so modality dropout and black IR borders stay uncorrupted.
    - LayerScale-initialized (gamma=1e-3) for non-zero Step-1 gradients with near-identity Epoch-0 start.
    """

    def __init__(self, channels: int, reduction: int = 8, min_mid: int = 64, init_scale: float = 1e-3):
        super().__init__()
        mid = max(min_mid, channels // reduction)
        gn_g = 8 if mid % 8 == 0 else 4
        self.i2r_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.r2i_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        # Spatial gate from pooled RGB+IR descriptors -> 2 spatial gates (i2r, r2i)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=3, padding=1, bias=True),
        )
        self.gamma_i2r = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))
        self.gamma_r2i = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))
        self.last_exchange_mag = 0.0

    def forward(
        self,
        f_rgb: torch.Tensor,
        f_ir: torch.Tensor,
        rgb_valid: torch.Tensor,
        ir_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hw = f_rgb.shape[-2:]
        m_rgb = nn.functional.interpolate(rgb_valid.float(), size=hw, mode="area") > 0.05
        m_ir = nn.functional.interpolate(ir_valid.float(), size=hw, mode="area") > 0.05
        both = (m_rgb & m_ir).to(f_rgb.dtype)

        desc = torch.cat(
            [
                f_rgb.mean(dim=1, keepdim=True),
                f_rgb.amax(dim=1, keepdim=True),
                f_ir.mean(dim=1, keepdim=True),
                f_ir.amax(dim=1, keepdim=True),
            ],
            dim=1,
        )
        gates = torch.sigmoid(self.spatial_gate(desc))
        g_i2r, g_r2i = gates[:, 0:1], gates[:, 1:2]

        d_i2r = self.i2r_proj(f_ir) * g_i2r
        d_r2i = self.r2i_proj(f_rgb) * g_r2i

        out_rgb = f_rgb + both * self.gamma_i2r.to(f_rgb.dtype) * d_i2r
        out_ir = f_ir + both * self.gamma_r2i.to(f_ir.dtype) * d_r2i
        with torch.no_grad():
            if both.any():
                self.last_exchange_mag = float(
                    (self.gamma_i2r.abs().mean() + self.gamma_r2i.abs().mean()).item() * 0.5
                )
        return out_rgb, out_ir


class AlignedSpatialChannelFusion(nn.Module):
    """Upgraded S2/S3/S4 fusion combining:
    1. Non-zero spatial convex base (0.85*RGB + 0.15*IR, exact 100% fallback on missing modality/borders),
    2. Locally-aligned (DWConv3x3) + channel-selective residual refinement when both modalities are valid.
    """

    def __init__(self, channels: int, gate_dim: int = 64, init_rgb_bias: float = 1.73, init_scale: float = 1e-3):
        super().__init__()
        self.base_fusion = SpatialRGBIRFusion(channels, gate_dim=gate_dim, init_rgb_bias=init_rgb_bias)
        mid = max(64, channels // 8)
        gn_g = 8 if mid % 8 == 0 else 4
        # Local parallax alignment on IR + channel-selective cross-modal difference refinement
        self.ir_align = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.SiLU(inplace=True),
        )
        self.rgb_ctx = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.SiLU(inplace=True),
        )
        self.ch_refine = nn.Sequential(
            nn.Conv2d(mid * 2, mid, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.se_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma_fuse = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))
        self.last_ir_weight = 0.15

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor, rgb_valid: torch.Tensor, ir_valid: torch.Tensor) -> torch.Tensor:
        base = self.base_fusion(f_rgb, f_ir, rgb_valid, ir_valid)
        self.last_ir_weight = self.base_fusion.last_ir_weight
        hw = f_rgb.shape[-2:]
        m_rgb = nn.functional.interpolate(rgb_valid.float(), size=hw, mode="area") > 0.05
        m_ir = nn.functional.interpolate(ir_valid.float(), size=hw, mode="area") > 0.05
        both = (m_rgb & m_ir).to(f_rgb.dtype)

        fr = f_rgb * both
        fi = f_ir * both
        delta = self.ch_refine(torch.cat([self.rgb_ctx(fr), self.ir_align(fi)], dim=1))
        ch_gate = self.se_fc(torch.cat([fr, fi], dim=1))
        return base + both * self.gamma_fuse.to(f_rgb.dtype) * (ch_gate * delta)


class DualRGBIRBackbone(nn.Module):
    """True dual-backbone RGB+IR HGNetv2-X fused at S2/S3/S4 with zero Depth dead weight.

    When cross_interact=True (arch="rgbir_cross_v3"):
    - Inserts BiDirCrossExchangeBlock after S1, S2, and S3 inside the dual HGNetv2-X backbones.
    - Uses AlignedSpatialChannelFusion at S2/S3/S4 for local parallax alignment + channel-wise fusion.
    """

    def __init__(
        self,
        rgb_encoder: nn.Module,
        grad_ckpt: bool = False,
        safe_ir_mask: bool = False,
        cross_interact: bool = False,
    ):
        super().__init__()
        self.rgb_encoder = rgb_encoder
        self.ir_encoder = copy.deepcopy(rgb_encoder)
        self.grad_ckpt = grad_ckpt
        self.safe_ir_mask = safe_ir_mask
        self.cross_interact = cross_interact
        hg = rgb_encoder.model
        with torch.no_grad():
            probe = torch.zeros(1, 3, 64, 64)
            s1 = hg.encoder.stages[0](hg.embedder(probe))
            s2 = hg.encoder.stages[1](s1)
            s3 = hg.encoder.stages[2](s2)
            s4 = hg.encoder.stages[3](s3)
            stage_chans = (s1.shape[1], s2.shape[1], s3.shape[1], s4.shape[1])
            chans = (s2.shape[1], s3.shape[1], s4.shape[1])
        if cross_interact:
            self.exchanges = nn.ModuleList([BiDirCrossExchangeBlock(c) for c in stage_chans[:3]])
            self.fusions = nn.ModuleList([AlignedSpatialChannelFusion(c, gate_dim=64, init_rgb_bias=1.73) for c in chans])
        else:
            self.exchanges = None
            self.fusions = nn.ModuleList([SpatialRGBIRFusion(c, gate_dim=64, init_rgb_bias=1.73) for c in chans])

    def _run_mod(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(mod, x, use_reentrant=False)
        return mod(x)

    def _forward_hg(self, enc: nn.Module, x: torch.Tensor):
        hg = enc.model
        s0 = hg.embedder(x)
        s1 = self._run_mod(hg.encoder.stages[0], s0)
        s2 = self._run_mod(hg.encoder.stages[1], s1)
        s3 = self._run_mod(hg.encoder.stages[2], s2)
        s4 = self._run_mod(hg.encoder.stages[3], s3)
        return (s2, s3, s4)

    def _forward_hg_cross(self, rgb: torch.Tensor, ir: torch.Tensor, rgb_valid: torch.Tensor, ir_valid: torch.Tensor):
        hg_r = self.rgb_encoder.model
        hg_i = self.ir_encoder.model
        r0 = hg_r.embedder(rgb)
        i0 = hg_i.embedder(ir)

        r1 = self._run_mod(hg_r.encoder.stages[0], r0)
        i1 = self._run_mod(hg_i.encoder.stages[0], i0)
        r1, i1 = self.exchanges[0](r1, i1, rgb_valid, ir_valid)

        r2 = self._run_mod(hg_r.encoder.stages[1], r1)
        i2 = self._run_mod(hg_i.encoder.stages[1], i1)
        r2, i2 = self.exchanges[1](r2, i2, rgb_valid, ir_valid)

        r3 = self._run_mod(hg_r.encoder.stages[2], r2)
        i3 = self._run_mod(hg_i.encoder.stages[2], i2)
        r3, i3 = self.exchanges[2](r3, i3, rgb_valid, ir_valid)

        r4 = self._run_mod(hg_r.encoder.stages[3], r3)
        i4 = self._run_mod(hg_i.encoder.stages[3], i3)
        return (r2, r3, r4), (i2, i3, i4)

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        # D-FINE/HGNetv2 preprocessor_config.json uses do_normalize=false (raw [0,1] inputs);
        # DEIMv2 and LW-DETR use do_normalize=true and normalize inside their own wrappers.
        rgb, ir = pixel_values[:, 0:3], pixel_values[:, 3:6]
        if self.safe_ir_mask:
            # Whole-image modality-drop check + geometric left/right pure-black border mask (preserves cold thermal sky)
            rgb_present = rgb.amax(dim=(1, 2, 3), keepdim=True) > 1e-6
            rgb_valid = rgb_present.expand(-1, -1, rgb.shape[-2], rgb.shape[-1]).to(rgb.dtype)
            ir_present = ir.amax(dim=(1, 2, 3), keepdim=True) > 1e-6
            col_nz = (ir.amax(dim=(1, 2), keepdim=True) > 0.015).to(torch.int32)
            has_left = col_nz.cumsum(dim=-1) > 0
            has_right = col_nz.flip(-1).cumsum(dim=-1).flip(-1) > 0
            ir_valid = (ir_present & has_left & has_right).expand(-1, -1, ir.shape[-2], -1).to(rgb.dtype)
        else:
            rgb_valid = (rgb.amax(dim=1, keepdim=True) > 0.005).to(rgb.dtype)
            ir_valid = (ir.amax(dim=1, keepdim=True) > 0.015).to(rgb.dtype)
        if self.cross_interact:
            rgb_feats, ir_feats = self._forward_hg_cross(rgb, ir, rgb_valid, ir_valid)
        else:
            rgb_feats = self._forward_hg(self.rgb_encoder, rgb)
            ir_feats = self._forward_hg(self.ir_encoder, ir)
        out = []
        for f_rgb, f_ir, fuse in zip(rgb_feats, ir_feats, self.fusions, strict=True):
            fused = fuse(f_rgb, f_ir, rgb_valid, ir_valid)
            mask = nn.functional.interpolate(pixel_mask[None].float(), size=fused.shape[-2:]).to(torch.bool)[0]
            out.append((fused, mask))
        return out

    def injection_energies(self):
        return [round(f.last_ir_weight, 4) for f in self.fusions]


def build_multimodal_dfine(
    weights_dir: Path,
    num_labels: int = 12,
    warm_map: dict | None = None,
    arch: str = "zeroconv",
    grad_ckpt: bool = False,
):
    """Load pretrained D-FINE-XLarge and wrap its backbone for multi-modal input."""
    if arch not in ("zeroconv", "midfusion", "midfusion_clean", "midfusion_ms", "midfusion_rec", "midfusion_rec_v2", "rgbir_dual", "rgbir_dual_v2", "rgbir_cross_v3"):
        raise ValueError(f"Unknown arch: {arch}")
    cfg = AutoConfig.from_pretrained(str(weights_dir), local_files_only=True)
    cfg.num_labels = num_labels
    cfg.eval_size = None
    cfg.anchor_image_size = None
    cfg.use_kernels = False
    model = DFineForObjectDetection.from_pretrained(
        str(weights_dir),
        config=cfg,
        ignore_mismatched_sizes=True,
        local_files_only=True,
        use_kernels=False,
    )

    if warm_map is not None:
        from safetensors.torch import load_file

        ckpt = load_file(str(weights_dir / "model.safetensors"))
        src_num_classes = len(getattr(model.config, "id2label", {})) or 80
        # Read original pretrained class count from checkpoint enc_score_head when available.
        for k, v in ckpt.items():
            if k.endswith("enc_score_head.bias") and v.ndim == 1:
                src_num_classes = int(v.shape[0])
                break
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        msd = model.state_dict()
        copied = 0
        for key, tensor in msd.items():
            if key not in ckpt:
                continue
            src = ckpt[key]
            if src.shape == tensor.shape:
                continue
            if src.shape[0] == src_num_classes and tensor.shape[0] == num_labels:
                with torch.no_grad():
                    if tensor.ndim == 1:
                        tensor.fill_(prior_bias)
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                copied += 1
            elif src.shape[0] == src_num_classes + 1 and tensor.shape[0] == num_labels + 1:
                with torch.no_grad():
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                    tensor[-1].copy_(src[-1])
                copied += 1
        print(
            f"Warm-started {copied} classification head tensors from {src_num_classes}-class semantic mapping "
            f"({len(warm_map)}/{num_labels} classes).",
            flush=True,
        )

    if arch in ("rgbir_dual", "rgbir_dual_v2", "rgbir_cross_v3"):
        model.model.backbone = DualRGBIRBackbone(
            model.model.backbone,
            grad_ckpt=grad_ckpt,
            safe_ir_mask=(arch in ("rgbir_dual_v2", "rgbir_cross_v3")),
            cross_interact=(arch == "rgbir_cross_v3"),
        )
    elif arch in ("midfusion", "midfusion_clean", "midfusion_ms", "midfusion_rec", "midfusion_rec_v2"):
        rec_v = 2 if arch == "midfusion_rec_v2" else (1 if arch == "midfusion_rec" else 0)
        model.model.backbone = PretrainedIRMidFusionBackbone(
            model.model.backbone,
            use_depth_rec=(rec_v > 0),
            rec_version=rec_v,
            grad_ckpt=grad_ckpt,
            multi_scale_ir=(arch == "midfusion_ms"),
            mask_ir_border=(arch == "midfusion_clean"),
        )
    else:
        rgb_channels = tuple(model.config.encoder_in_channels)
        model.model.backbone = ZeroConvThreeModalBackbone(model.model.backbone, rgb_channels=rgb_channels)
    return model

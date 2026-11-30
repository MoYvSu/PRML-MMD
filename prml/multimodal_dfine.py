"""Multimodal Zero-Conv residual injection wrapper for D-FINE-XLarge (RGB + IR + Physical Depth)."""

import copy
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from transformers import DFineForObjectDetection


MAX_DEPTH_MM = 20_000.0
LOG_MAX_DEPTH_M = math.log1p(MAX_DEPTH_MM / 1000.0)


def encode_physical_depth(raw_depth: np.ndarray) -> np.ndarray:
    """Convert raw uint16 (mm) or uint8 depth image to 2-channel float32 [valid_mask, near_log_depth].

    - Channel 0 (valid_mask): 1.0 where sensor depth > 0, else 0.0.
    - Channel 1 (near_log_depth): smooth [0, 1] representation where closer valid objects have higher
      response (~1.0), far objects (~20m) decay smoothly toward ~0.15, and invalid pixels are 0.0.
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
    else:
        # 8-bit depth (.jpg domain): keep normalized [0, 1] masked by valid readings.
        near_depth = (raw_depth.astype(np.float32) / 255.0) * valid

    return np.stack([valid, near_depth], axis=-1).astype(np.float32)


def read_three_modal_arrays(visible_path: Path):
    """Load spatially aligned RGB (H,W,3 uint8), IR (H,W,3 uint8), and physical depth (H,W,2 float32)."""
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
    depth_2ch = encode_physical_depth(raw_depth)

    h, w = rgb.shape[:2]
    if ir.shape[:2] != (h, w):
        ir = cv2.resize(ir, (w, h), interpolation=cv2.INTER_LINEAR)
    if depth_2ch.shape[:2] != (h, w):
        depth_2ch = cv2.resize(depth_2ch, (w, h), interpolation=cv2.INTER_NEAREST)
    return rgb, ir, depth_2ch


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

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        if ir.shape[-2:] != rgb.shape[-2:]:
            ir = nn.functional.interpolate(ir, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        if depth.shape[-2:] != rgb.shape[-2:]:
            depth = nn.functional.interpolate(depth, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        aux = self.aux_proj(torch.cat([ir, depth], dim=1))
        joint = torch.cat([self.rgb_reduce(rgb), self.aux_reduce(aux)], dim=1)
        delta = self.zero_conv(aux * self.spatial_gate(joint) * self.channel_gate(joint))
        with torch.no_grad():
            self.last_rel_energy = float(delta.detach().float().norm() / rgb.detach().float().norm().clamp_min(1e-6))
        return rgb + delta


class PretrainedIRMidFusionBackbone(nn.Module):
    """RGB HGNetV2 backbone with a pretrained IR copy of stem + stages 1-2 and mid-level fusion.

    The IR branch starts from a copy of the pretrained RGB weights, so it is not trained from scratch,
    and it never shares parameters with the RGB path. Fusion happens inside the backbone at stride 8,
    so the pretrained RGB stages 3-4, the hybrid encoder, and the decoder all consume fused features.
    The zero-initialized output projection makes the model identical to the RGB detector at step 0.
    """

    def __init__(self, rgb_encoder: nn.Module, depth_channels: int = 64):
        super().__init__()
        self.rgb_encoder = rgb_encoder
        hg = rgb_encoder.model
        self.ir_embedder = copy.deepcopy(hg.embedder)
        self.ir_stage1 = copy.deepcopy(hg.encoder.stages[0])
        self.ir_stage2 = copy.deepcopy(hg.encoder.stages[1])
        with torch.no_grad():
            probe = torch.zeros(1, 3, 64, 64)
            c_stage2 = hg.encoder.stages[1](hg.encoder.stages[0](hg.embedder(probe))).shape[1]
        self.depth_stem = DepthStem(depth_channels)
        self.fusion = MidFusion(c_rgb=c_stage2, c_ir=c_stage2, c_depth=depth_channels)

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        if pixel_values.shape[1] != 8:
            raise ValueError(f"Expected 8 channels [RGB(3), IR(3), Depth(2)], got {pixel_values.shape[1]}")
        rgb, ir, depth = pixel_values[:, 0:3], pixel_values[:, 3:6], pixel_values[:, 6:8]
        hg = self.rgb_encoder.model
        stages = hg.encoder.stages
        s2 = stages[1](stages[0](hg.embedder(rgb)))
        ir2 = self.ir_stage2(self.ir_stage1(self.ir_embedder(ir)))
        s2 = self.fusion(s2, ir2, self.depth_stem(depth))
        s3 = stages[2](s2)
        s4 = stages[3](s3)
        out = []
        for feature_map in (s2, s3, s4):
            mask = nn.functional.interpolate(pixel_mask[None].float(), size=feature_map.shape[-2:]).to(torch.bool)[0]
            out.append((feature_map, mask))
        return out

    def injection_energies(self):
        return [round(self.fusion.last_rel_energy, 4), 0.0, 0.0]


def build_multimodal_dfine(weights_dir: Path, num_labels: int = 12, warm_map: dict | None = None, arch: str = "zeroconv"):
    """Load pretrained D-FINE-XLarge and wrap its backbone for three-modal input.

    arch="zeroconv": randomly initialized IR+depth pyramid injected at stride 8/16/32 (previous run).
    arch="midfusion": pretrained IR copy of stem + stages 1-2, tiny depth stem, fusion inside the backbone.
    """
    if arch not in ("zeroconv", "midfusion"):
        raise ValueError(f"Unknown arch: {arch}")
    model = DFineForObjectDetection.from_pretrained(
        str(weights_dir), num_labels=num_labels, ignore_mismatched_sizes=True, local_files_only=True
    )
    model.config.eval_size = None
    model.config.anchor_image_size = None

    if warm_map is not None:
        from safetensors.torch import load_file

        ckpt = load_file(str(weights_dir / "model.safetensors"))
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        msd = model.state_dict()
        copied = 0
        for key, tensor in msd.items():
            if key not in ckpt:
                continue
            src = ckpt[key]
            if src.shape == tensor.shape:
                continue
            if src.shape[0] == 80 and tensor.shape[0] == num_labels:
                with torch.no_grad():
                    if tensor.ndim == 1:
                        tensor.fill_(prior_bias)
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                copied += 1
            elif src.shape[0] == 81 and tensor.shape[0] == num_labels + 1:
                with torch.no_grad():
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                    tensor[-1].copy_(src[-1])
                copied += 1
        print(f"Warm-started {copied} classification head tensors from COCO-80 semantic mapping.", flush=True)

    if arch == "midfusion":
        model.model.backbone = PretrainedIRMidFusionBackbone(model.model.backbone)
    else:
        rgb_channels = tuple(model.config.encoder_in_channels)
        model.model.backbone = ZeroConvThreeModalBackbone(model.model.backbone, rgb_channels=rgb_channels)
    return model

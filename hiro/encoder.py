import math
from pathlib import Path

import torch
from timm.models.vision_transformer import Block
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision import models
from torchvision.ops import roi_align


class Backbone(nn.Module):
    def __init__(self, name, weights, repo=None):
        super().__init__()
        self.name = name
        if name in ("dinov3", "dinov2"):
            if not repo or not (Path(repo) / "hubconf.py").is_file():
                raise ValueError(f"Pass a local {name} checkout with --repo")
            factory = "dinov3_vitl16" if name == "dinov3" else "dinov2_vitl14"
            self.model = torch.hub.load(str(Path(repo).resolve()), factory, source="local", pretrained=False)
            self.channels = (1024,) * 3
        elif name == "dinov1":
            from timm.models.vision_transformer import VisionTransformer

            self.model = VisionTransformer(
                img_size=224,
                patch_size=16,
                embed_dim=768,
                depth=12,
                num_heads=12,
                qkv_bias=True,
                num_classes=0,
            )
            self.channels = (768,) * 3
        elif name in ("convnext_t", "swin_t"):
            self.model = getattr(models, "convnext_tiny" if name == "convnext_t" else name)(weights=None)
            self.channels = (192, 384, 768)
        else:
            raise ValueError(name)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state.get("model", state))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x):
        m = self.model
        side = x.shape[-1] // 16
        if self.name in ("dinov3", "dinov2"):
            if self.name == "dinov2":
                x = F.interpolate(x, (700, 700), mode="bilinear", align_corners=False)
            a, b, c = m.get_intermediate_layers(x, n=[7, 15, 23], reshape=True, norm=False)
            maps = a, b, m.norm(c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        elif self.name == "dinov1":
            pos = m.pos_embed[:, 1:].transpose(1, 2).reshape(1, -1, 14, 14)
            pos = F.interpolate(pos, (side, side), mode="bicubic", align_corners=False)
            x = m.patch_embed.proj(x).flatten(2).transpose(1, 2) + pos.flatten(2).transpose(1, 2)
            cls = (m.cls_token + m.pos_embed[:, :1]).expand(len(x), -1, -1)
            x = torch.cat((cls, x), 1)
            maps = []
            for i, layer in enumerate(m.blocks, 1):
                x = layer(x)
                if i in (4, 8, 12):
                    y = m.norm(x) if i == 12 else x
                    maps.append(y[:, 1:].transpose(1, 2).reshape(len(x), -1, side, side))
        else:
            maps = []
            for i, layer in enumerate(m.features):
                x = layer(x)
                if i in (3, 5, 7):
                    y = x
                    if self.name == "swin_t":
                        y = (m.norm(x) if i == 7 else x).permute(0, 3, 1, 2)
                    maps.append(y)
        return tuple(
            F.interpolate(y, (side, side), mode="bilinear", align_corners=False)
            if y.shape[-2:] != (side, side)
            else y
            for y in maps
        )


class ObjectFusion(nn.Module):
    def __init__(self, side, count, dim=256):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, 32, 32)
        self.pos_embed = nn.Parameter(torch.empty(1, (side // 32) ** 2, dim))
        self.obj_pos_embed = nn.Parameter(torch.empty(1, 16, dim))
        self.obj_type_embed = nn.Embedding(count, dim)
        for p in (self.pos_embed, self.obj_pos_embed):
            nn.init.trunc_normal_(p, std=0.02)
        self.transformer = nn.Sequential(*[Block(dim, 8, drop_path=0.1) for _ in range(2)])
        self.reconstruct = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, 2, 2),
            nn.GELU(),
            nn.ConvTranspose2d(dim, 64, 2, 2),
            nn.GELU(),
            nn.ConvTranspose2d(64, 1, 2, 2),
        )
        self.rgb_fusion = nn.Conv2d(4, 3, 1)
        nn.init.dirac_(self.rgb_fusion.weight)
        nn.init.zeros_(self.rgb_fusion.bias)

    def forward(self, image, masks):
        rgb = self.patch_embed(image)
        b, c, h, w = rgb.shape
        tokens = rgb.flatten(2).transpose(1, 2) + self.pos_embed
        masks = F.interpolate(masks.float(), image.shape[-2:], mode="nearest")
        patches = (image[:, None] * masks[:, :, None]).flatten(0, 1)
        objects = F.adaptive_avg_pool2d(self.patch_embed(patches), 4)
        objects = objects.flatten(2).transpose(1, 2).reshape(b, -1, 16, c)
        objects = objects + self.obj_pos_embed + self.obj_type_embed.weight[None, :, None]
        objects = objects * masks.flatten(2).any(-1)[:, :, None, None]
        mixed = self.transformer(torch.cat((tokens, objects.flatten(1, 2)), 1))
        mask = self.reconstruct(mixed[:, : h * w].transpose(1, 2).reshape(b, c, h, w))
        mask = F.interpolate(mask, image.shape[-2:], mode="bilinear", align_corners=False)
        return self.rgb_fusion(torch.cat((image, mask), 1))


class ScaleFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.shallow, self.middle, self.deep = [nn.Conv2d(c, 256, 1) for c in channels]
        self.shallow_weight = nn.Parameter(torch.zeros(1))
        self.middle_weight = nn.Parameter(torch.zeros(1))

    def forward(self, shallow, middle, deep):
        return (
            self.deep(deep)
            + 0.1 * self.middle_weight.sigmoid() * self.middle(middle)
            + 0.05 * self.shallow_weight.sigmoid() * self.shallow(shallow)
        )


def position(side):
    scale = torch.exp(-math.log(10000.0) * torch.arange(64) / 64)
    x = torch.arange(side)[:, None] * scale
    emb = torch.stack((x.sin(), x.cos()), -1).flatten(1).t()
    width = emb[:, None, :].expand(-1, side, -1)
    return torch.cat((width, width.transpose(1, 2)), 0)


def observer_maps(head, eye, direction, side):
    idx = torch.arange(side, device=head.device)
    x1, y1, x2, y2 = (head * side).round().unbind(-1)
    x = (idx >= x1[:, None]) & (idx < x2[:, None])
    y = (idx >= y1[:, None]) & (idx < y2[:, None])
    yy, xx = torch.meshgrid(idx / (side - 1), idx / (side - 1), indexing="ij")
    offsets = torch.stack((xx, yy), -1) - eye[:, None, None]
    cosine = F.cosine_similarity(offsets, direction[:, None, None], dim=-1, eps=1e-6)
    return y[:, :, None] & x[:, None, :], cosine.masked_fill(cosine <= 0.5, 0)


class Encoder(nn.Module):
    def __init__(self, backbone, side, count):
        super().__init__()
        self.backbone = backbone
        self.side = side
        self.fusion = ObjectFusion(side, count)
        self.scale_fusion = ScaleFusion(backbone.channels)
        self.head_token = nn.Embedding(1, 256)
        self.fov_token = nn.Embedding(1, 256)
        self.inout_token = nn.Embedding(1, 256)
        self.register_buffer("pos_embed", position(side // 16))
        self.direction_head = nn.Sequential(
            nn.Linear(backbone.channels[-1], 128), nn.ReLU(), nn.Linear(128, 2)
        )
        self.transformer = nn.Sequential(*[Block(256, 8, drop_path=0.1) for _ in range(3)])
        self.inout_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1), nn.Sigmoid()
        )

    def encode(self, images, head, eye, masks):
        if self.training and torch.is_grad_enabled():
            x = checkpoint(self.fusion, images, masks, use_reentrant=False)
            features = checkpoint(self.backbone, x, use_reentrant=False)
        else:
            features = self.backbone(self.fusion(images, masks))
        visual = self.scale_fusion(*features)
        b, c, h, w = visual.shape
        ids = torch.arange(b, device=head.device, dtype=head.dtype)[:, None]
        boxes = torch.cat((ids, head * w), 1)
        roi = roi_align(features[-1].float(), boxes.float(), 3).mean((-2, -1))
        direction = self.direction_head(roi)
        region, fov = observer_maps(head, eye, direction.float(), w)
        x = visual + self.pos_embed + region[:, None] * self.head_token.weight[..., None, None]
        x = x + fov[:, None] * self.fov_token.weight[..., None, None]
        tokens = torch.cat((self.inout_token.weight.expand(b, 1, -1), x.flatten(2).transpose(1, 2)), 1)
        tokens = self.transformer(tokens)
        spatial = tokens[:, 1:].transpose(1, 2).reshape(b, c, h, w)
        return visual, spatial, roi, direction, self.inout_head(tokens[:, 0]).squeeze(1)

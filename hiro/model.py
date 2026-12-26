import torch
import torch.nn.functional as F
from torch import nn

from .encoder import Encoder
from .reasoning import (
    GazeObjectSelection,
    Relations,
    ReliabilityHead,
    SceneObjectArbitration,
    mask_pool,
)
from .temporal import TemporalMemory


def resize(x, side):
    return F.interpolate(x, (side, side), mode="bilinear", align_corners=False)


def normalize(x):
    total = x.sum((-2, -1), keepdim=True)
    return torch.where(total > 0, x / total.clamp_min(1e-30), 1 / (x.size(-1) * x.size(-2)))


def conditional_maps(scores, masks, scene):
    support = F.interpolate(masks.float(), scene.shape[-2:], mode="nearest").bool()
    logits = resize(scores.float(), scene.size(-1)).masked_fill(~support, -torch.inf)
    exists = support.any((-2, -1), keepdim=True)
    q = logits.masked_fill(~exists, 0).flatten(2).softmax(-1).view_as(logits)
    return torch.where(exists, q, scene[:, None])


def fuse(probs, q, scene, arbitration, strength):
    objects = (probs[:, :-1, None, None] * q).sum(1)
    sa = strength * arbitration.reshape(-1, 1, 1)
    return sa * objects + (1 - sa + sa * probs[:, -1, None, None]) * scene


class Localization(nn.Module):
    def __init__(self):
        super().__init__()

        def head(width):
            return nn.Sequential(
                nn.ConvTranspose2d(256, width, 2, 2), nn.GELU(), nn.Conv2d(width, 1, 1, bias=False)
            )

        self.global_head = head(256)
        self.obj_head = head(128)
        self.obj_gamma = nn.Linear(256, 256)
        self.obj_beta = nn.Linear(256, 256)
        self.free_cond = nn.Linear(256, 256)
        self.context_scale = nn.Linear(256, 256)
        self.context_bias = nn.Linear(256, 256)
        for layer in (self.context_scale, self.context_bias):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def scene(self, x, z, probs):
        ctx = (probs[..., None] * z).sum(1)
        x = x * (1 + self.free_cond(z[:, -1]).tanh()[..., None, None])
        x = x * (1 + self.context_scale(ctx).tanh()[..., None, None])
        return self.global_head(x + self.context_bias(ctx)[..., None, None])

    def objects(self, x, z, shared):
        n = z.shape[1] - 1
        if shared:
            return self.obj_head(x).expand(-1, n, -1, -1)
        gain = 1 + self.obj_gamma(z[:, :-1]).tanh()
        offset = self.obj_beta(z[:, :-1])
        modulated = x[:, None] * gain[..., None, None] + offset[..., None, None]
        return self.obj_head(modulated.flatten(0, 1)).unflatten(0, (len(x), n)).squeeze(2)

    def forward(self, x, z, masks, scene, shared):
        return conditional_maps(self.objects(x, z, shared), masks, scene)


class SpatialResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(256, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, x):
        return resize(self.net(resize(x, 64)), x.size(-1))


class HiRO(Encoder):
    def __init__(self, backbone, side=704, output=128, count=10, row=10, strength=0.2, tau=0.5):
        if row not in range(11) or not (0 < strength <= 1 and 0 <= tau <= 1):
            raise ValueError("Invalid Table II row, s or tau")
        if side % 32 or side < 32 or not 1 <= count <= 10:
            raise ValueError("Use a multiple of 32 and 1 to 10 candidate slots")
        super().__init__(backbone, side, count)
        self.row, self.strength, self.tau = row, strength, tau
        self.output, self.count = output, count
        self.relations = Relations(backbone_dim=backbone.channels[-1])
        self.relations.omit_relation_geometry = row == 1
        self.relations.omit_candidate_interaction = row == 2
        self.selection = GazeObjectSelection()
        self.selection.tie_real_scores = row == 3
        self.reliability = ReliabilityHead()
        self.arbitration = SceneObjectArbitration()
        self.temporal = TemporalMemory()
        self.localizer = Localization()
        self.hires = nn.Conv2d(256, 1, 1, bias=False)
        self.hires_refine = nn.Sequential(
            nn.Conv2d(256, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 3, padding=1, bias=False)
        )
        self.scene_residual = SpatialResidual()
        nn.init.zeros_(self.hires.weight)
        nn.init.zeros_(self.hires_refine[-1].weight)

    def scene_map(self, spatial, logits):
        hi = resize(spatial, self.output)
        refined = resize(logits, self.output) + self.hires(hi) + self.hires_refine(hi)
        return (refined + self.scene_residual(hi)).squeeze(1).float()

    def forward(self, images, head, eye, masks, boxes, classes, confidence, valid, state=None):
        if valid.size(1) != self.count:
            raise ValueError("Pad missing candidates with valid=False")
        masks = masks.bool() & valid[..., None, None]
        visual, spatial, roi, direction, inside = self.encode(images, head, eye, masks)
        out = dict(direction=direction.float(), inout=inside.float(), state=None)
        if self.row == 0:
            logits = self.scene_map(spatial, self.localizer.global_head(spatial))
            scene = normalize(logits.sigmoid())
            return dict(out, distribution=scene, scene=scene, scene_logits=logits)
        area = (boxes[:, :, 2:] - boxes[:, :, :2]).clamp_min(0).prod(-1)
        quality = 0.5 * (masks.float().mean((-2, -1)) / area.clamp_min(1e-8)).clamp(0, 2)
        z, cosine = self.relations(
            mask_pool(visual, masks), visual.mean((-2, -1)), roi, eye, direction, boxes, classes, valid
        )
        if self.row >= 8:
            z, memory, links, gate = self.temporal(
                z, boxes, valid, state, self.tau, align=self.row != 8, gated=self.row != 9
            )
            out.update(state=memory, links=links, gate=gate.float())
        keep = F.pad(valid, (0, 1), value=True)
        if self.row == 5:
            reliability = keep.float()
        else:
            reliability = self.reliability(z, confidence, quality, cosine, valid).float()
        scores, probs = self.selection(z, keep, reliability)
        a = (
            valid.any(1, keepdim=True).float()
            if self.row == 6
            else self.arbitration(reliability, probs, valid)
        )
        scene_logits = self.scene_map(spatial, self.localizer.scene(spatial, z, probs))
        scene = normalize(scene_logits.sigmoid())
        q = self.localizer(spatial, z, masks, scene, shared=self.row == 4)
        prediction = fuse(probs, q, scene, a.float(), self.strength)
        return dict(
            out,
            distribution=prediction,
            scene=scene,
            scene_logits=scene_logits,
            conditional=q,
            probs=probs,
            scores=scores,
            reliability=reliability,
            quality=quality,
            arbitration=a.float().squeeze(-1),
        )

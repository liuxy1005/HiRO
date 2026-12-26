import torch
from torch import nn
from torch.nn import functional as F


def mask_pool(features, masks):
    weights = F.interpolate(masks.float(), features.shape[-2:], mode="nearest").flatten(2)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
    return weights @ features.flatten(2).transpose(1, 2)


def build_observer_object_edges(eye, direction, boxes, valid):
    delta = (boxes[..., :2] + boxes[..., 2:]) / 2 - eye[:, None]
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0)
    u, d = F.normalize(delta, dim=-1), F.normalize(direction.float(), dim=-1)
    cosine = (u * d[:, None]).sum(-1).clamp(-1, 1)
    sine = u[..., 0] * d[:, 1:2] - u[..., 1] * d[:, 0:1]
    geometry = torch.stack(
        (*delta.unbind(-1), delta.norm(dim=-1), cosine, sine, *size.unbind(-1), cosine.relu()), -1
    )
    return geometry * valid[..., None], cosine


class Relations(nn.Module):
    def __init__(self, dim=256, backbone_dim=1024, num_classes=81, num_heads=8, drop=0.1):
        super().__init__()
        self.omit_relation_geometry = self.omit_candidate_interaction = False
        self.class_embed = nn.Embedding(num_classes, 64)
        self.pos_mlp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32))
        self.size_mlp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32))
        self.obj_fuse = nn.Sequential(
            nn.Linear(dim + 64 + 32 + 32, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.head_proj = nn.Sequential(nn.Linear(backbone_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.obs_pos_mlp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32))
        self.obs_dir_mlp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32))
        self.obs_fuse = nn.Sequential(
            nn.Linear(dim + 32 + 32, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.edge_mlp = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64))
        self.rel_mlp = nn.Sequential(
            nn.Linear(dim + dim + 64, dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )
        self.free_from_scene = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.free_edge = nn.Parameter(torch.zeros(64))
        nn.init.trunc_normal_(self.free_edge, std=0.02)
        self.comp_norm1 = nn.LayerNorm(dim)
        self.comp_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.comp_norm2 = nn.LayerNorm(dim)
        self.comp_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 4, dim),
        )

    def build_object_nodes(self, f_app, obj_boxes, obj_cls, obj_valid):
        centers = torch.stack(
            [
                (obj_boxes[..., 0] + obj_boxes[..., 2]) * 0.5,
                (obj_boxes[..., 1] + obj_boxes[..., 3]) * 0.5,
            ],
            dim=-1,
        )
        sizes = torch.stack(
            [
                (obj_boxes[..., 2] - obj_boxes[..., 0]).clamp(min=0),
                (obj_boxes[..., 3] - obj_boxes[..., 1]).clamp(min=0),
            ],
            dim=-1,
        )
        f_sem = self.class_embed(obj_cls.clamp(min=0, max=self.class_embed.num_embeddings - 1))
        f_pos = self.pos_mlp(centers)
        f_size = self.size_mlp(sizes)
        v_obj = self.obj_fuse(torch.cat([f_app, f_sem, f_pos, f_size], dim=-1))
        v_obj = v_obj * obj_valid.unsqueeze(-1).float()
        return v_obj

    def build_observer_node(self, head_feat, eye_pos, gaze_dir):
        f_h = self.head_proj(head_feat)
        p_h = self.obs_pos_mlp(eye_pos)
        g = self.obs_dir_mlp(gaze_dir)
        return self.obs_fuse(torch.cat([f_h, p_h, g], dim=-1))

    def forward(self, f_app, scene_global, head_feat, eye_pos, gaze_dir, obj_boxes, obj_cls, obj_valid):
        v_obj = self.build_object_nodes(f_app, obj_boxes, obj_cls, obj_valid)
        v_h = self.build_observer_node(head_feat, eye_pos, gaze_dir)
        edges, geo_score = build_observer_object_edges(eye_pos, gaze_dir, obj_boxes, obj_valid)
        e_proj = self.edge_mlp(edges)
        if self.omit_relation_geometry:
            e_proj = torch.zeros_like(e_proj)

        k, n, _ = v_obj.shape
        v_h_exp = v_h.unsqueeze(1).expand(-1, n, -1)
        z_obj = self.rel_mlp(torch.cat([v_h_exp, v_obj, e_proj], dim=-1))
        z_obj = z_obj * obj_valid.unsqueeze(-1).float()

        z_free = self.rel_mlp(
            torch.cat(
                [
                    v_h,
                    self.free_from_scene(scene_global),
                    self.free_edge.unsqueeze(0).expand(k, -1),
                ],
                dim=-1,
            )
        )
        z = torch.cat([z_obj, z_free.unsqueeze(1)], dim=1)
        if self.omit_candidate_interaction:
            return z, geo_score

        cand_valid = torch.cat([obj_valid, torch.ones(k, 1, device=z.device, dtype=torch.bool)], dim=1)
        tokens = torch.cat([v_h.unsqueeze(1), z], dim=1)
        key_pad = torch.cat(
            [
                torch.zeros(k, 1, device=z.device, dtype=torch.bool),
                ~cand_valid,
            ],
            dim=1,
        )
        h = self.comp_norm1(tokens)
        attn_out, _ = self.comp_attn(h, h, h, key_padding_mask=key_pad, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.comp_ffn(self.comp_norm2(tokens))
        z = tokens[:, 1:, :]
        z = z * cand_valid.unsqueeze(-1).float()
        return z, geo_score


class GazeObjectSelection(nn.Module):
    def __init__(self, dim=256, hidden=128):
        super().__init__()
        self.tie_real_scores = False
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z, cand_valid, reliability):
        logits = self.score(z).squeeze(-1)
        if self.tie_real_scores:
            logits = torch.cat([torch.zeros_like(logits[:, :-1]), logits[:, -1:]], dim=1)
        logits = logits.float().masked_fill(~cand_valid, -torch.inf)
        weighted = logits + reliability.float().clamp_min(1e-4).log()
        return logits, weighted.softmax(-1)


class ReliabilityHead(nn.Module):
    def __init__(self, dim=256, hidden=128):
        super().__init__()
        self.obj_head = nn.Sequential(
            nn.Linear(dim + 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.free_head = nn.Sequential(
            nn.Linear(dim + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z, obj_conf, obj_mask_q, geo_score, obj_valid):
        z_obj, z_free = z[:, :-1], z[:, -1]
        geo = geo_score
        scalars = torch.stack(
            [
                obj_conf,
                obj_mask_q,
                geo.clamp(-1, 1),
                (1.0 - geo.abs()).clamp(0, 1),
            ],
            dim=-1,
        )
        r_obj = torch.sigmoid(self.obj_head(torch.cat([z_obj, scalars], dim=-1))).squeeze(-1)
        r_obj = r_obj * obj_valid.float()

        mean_conf = (obj_conf * obj_valid.float()).sum(dim=-1) / obj_valid.float().sum(dim=-1).clamp(min=1)
        n_valid = obj_valid.float().sum(dim=-1) / obj_valid.shape[-1]
        r_free = torch.sigmoid(
            self.free_head(torch.cat([z_free, mean_conf.unsqueeze(-1), n_valid.unsqueeze(-1)], dim=-1))
        ).squeeze(-1)
        return torch.cat([r_obj, r_free.unsqueeze(-1)], dim=-1)


class SceneObjectArbitration(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, reliability, obj_probs, obj_valid):
        r_obj = reliability[:, :-1]
        valid = obj_valid.float()
        mean_r = (r_obj * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1)
        max_r = (r_obj + (valid - 1.0) * 1e4).max(dim=-1).values.clamp(0, 1)
        p_not_free = 1.0 - obj_probs[:, -1]
        u_obj = -(obj_probs * obj_probs.clamp_min(1e-12).log()).sum(-1) / (obj_probs.shape[-1] ** 0.5)
        alpha = torch.sigmoid(self.mlp(torch.stack([mean_r, max_r, p_not_free, u_obj], dim=-1)))
        return alpha * obj_valid.any(-1, keepdim=True)

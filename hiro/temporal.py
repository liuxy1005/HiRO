import torch
from torch import nn


def associate(boxes, valid, prev_boxes, prev_valid, tau=0.5, align=True):
    """Map each current candidate to one previous slot, or -1 for a new object."""
    batch, n = valid.shape
    ids = torch.arange(n, device=boxes.device)
    if not align:
        return torch.where(valid & prev_valid, ids, -1)
    a, b = boxes[:, :, None], prev_boxes[:, None, :]
    lo = torch.maximum(a[..., :2], b[..., :2])
    hi = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    iou = inter / union.clamp_min(1e-8)
    iou.masked_fill_(~(valid[:, :, None] & prev_valid[:, None, :]), -1)
    links = torch.full_like(valid, -1, dtype=torch.long)
    for _ in range(n):
        best, k = iou.flatten(1).max(-1)
        i, j = k // n, k % n
        found = (ids == i[:, None]) & (best[:, None] >= tau)
        links = torch.where(found, j[:, None], links)
        iou.masked_fill_(found[:, :, None] | (ids == j[:, None])[:, None, :], -1)
    return links


class TemporalMemory(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.transition = nn.Sequential(nn.Linear(2 * dim, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, z, boxes, valid, state, tau, align, gated):
        b, n, c = z.shape
        if state is None:
            links = torch.full((b, n), -1, dtype=torch.long, device=z.device)
            return z, (boxes, valid, z), links, z.new_ones(b, n)
        old_boxes, old_valid, memory = state
        matched = associate(boxes, valid, old_boxes, old_valid, tau, align)
        links = torch.cat((matched, matched.new_full((b, 1), n - 1)), -1)
        prev = memory.gather(1, links.clamp_min(0)[..., None].expand_as(z))
        seq = torch.stack((prev, z), 2).reshape(-1, 2, c)
        _, hidden = self.gru(seq)
        keep = links >= 0
        new = torch.where(keep[..., None], hidden.reshape_as(z), z)
        gate = self.transition(torch.cat((prev, z), -1)).squeeze(-1) if gated else z.new_zeros(b, n)
        gate = torch.where(keep, gate, torch.ones_like(gate))
        return (1 - gate[..., None]) * new + gate[..., None] * z, (boxes, valid, new), links, gate

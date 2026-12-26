import torch
import torch.nn.functional as F


def object_target(masks, valid, gaze):
    b, n, h, w = masks.shape
    xy = (gaze.clamp(0, 1) * gaze.new_tensor([w, h])).long()
    idx = xy[:, 1].clamp_max(h - 1) * w + xy[:, 0].clamp_max(w - 1)
    covers = masks.flatten(2).gather(2, idx[:, None, None].expand(-1, n, 1)).squeeze(-1).bool()
    area = masks.sum((-2, -1)).masked_fill(~(covers & valid), h * w + 1)
    return torch.where((covers & valid).any(1), area.argmin(1), n)


def transition(previous, current, links):
    old_inside, old_gaze, old_id = previous
    inside, gaze, target = current
    aligned = links.gather(1, target[:, None]).squeeze(1)
    moved = (gaze - old_gaze).norm(dim=-1) > 0.12
    return (inside != old_inside) | (inside & old_inside & ((aligned != old_id) | moved))


def heat_target(gaze, side, sigma=3.0):
    axis = torch.arange(side, device=gaze.device)
    delta = axis - (gaze * side).floor().clamp(0, side - 1)[..., None]
    kernel = torch.exp(-delta.square() / (2 * sigma**2)).masked_fill(delta.abs() > 3 * sigma, 0)
    return kernel[:, 1, :, None] * kernel[:, 0, None, :]


def objective(pred, x, target, previous, row, video, alpha=0.5, beta=0.5, lambda_o=0.2):
    gaze, inside = target["gaze"], target["inside"]
    valid = x["valid"]
    label = object_target(x["masks"], valid, gaze)
    current = (inside, gaze, label)
    p = pred["distribution"]
    loss = p.sum() * 0
    if inside.any():
        g = gaze[inside]
        heat = heat_target(g, p.shape[-1])
        y = heat / heat.sum((-2, -1), keepdim=True)
        logits = pred["scene_logits"][inside]
        loss = F.binary_cross_entropy_with_logits(logits, heat)
        loss -= (y.flatten(1) * logits.flatten(1).log_softmax(1)).sum(1).mean()
        loss += 0.5 * F.l1_loss(pred["direction"][inside], g - x["eye"][inside])
        if row:
            obj = F.cross_entropy(pred["scores"][inside], label[inside])
            if row != 5:
                mu = (x["confidence"] * pred["quality"]).clamp(0, 1)
                r = pred["reliability"][:, :-1].clamp(1e-6, 1 - 1e-6)
                bce = F.binary_cross_entropy(r, mu, reduction="none")
                rel = (bce * valid).sum(1) / valid.sum(1).clamp_min(1)
                obj += alpha * rel[inside].mean()
            loss += lambda_o * obj - beta * (y * p[inside].clamp_min(1e-12).log()).sum((-2, -1)).mean()
    if video:
        loss += F.binary_cross_entropy(pred["inout"], inside.float())
        if previous is not None and row in (8, 10):
            gate, links = pred["gate"], pred["links"]
            changes = transition(previous, current, links).float()[:, None].expand_as(gate)
            keep = links >= 0
            loss += 0.2 * F.binary_cross_entropy(gate[keep], changes[keep])
    return loss, current

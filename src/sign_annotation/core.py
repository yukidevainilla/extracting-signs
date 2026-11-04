"""Historical linear projection and MIL objective; see docs/PROVENANCE.json."""
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F

DIM = 768


class MILAlign(nn.Module):
    """Project text and clip embeddings into the same normalized 768-D space."""
    def __init__(self, dim=DIM):
        super().__init__()
        self.text_proj = nn.Linear(dim, dim)
        self.vid_proj = nn.Linear(dim, dim)

    def forward_text(self, x):
        return F.normalize(self.text_proj(x.float()), dim=-1)

    def forward_video(self, x):
        return F.normalize(self.vid_proj(x.float()), dim=-1)


def mil_infonce(text, video, mask, temperature=0.07, tau=0.1):
    """Compare each text [B,D] with every padded clip bag [B,K,D].

    Log-sum-exp pools over valid clips. The diagonal text/bag pairs are
    positives; other bags in this microbatch are the contrastive negatives.
    """
    if not math.isfinite(temperature) or not math.isfinite(tau) or temperature <= 0 or tau <= 0:
        raise ValueError("temperature and tau must be finite and positive")
    if text.shape[0] < 2 or not mask.any(dim=1).all():
        raise ValueError("MIL-NCE needs at least two bags, with at least one valid clip per bag")
    similarities = torch.einsum("id,jkd->ijk", text.float(), video.float())
    similarities = similarities.masked_fill(~mask.unsqueeze(0), -1e4)
    pooled = tau * torch.logsumexp(similarities / tau, dim=2)
    target = torch.arange(text.shape[0], device=text.device)
    return F.cross_entropy(pooled / temperature, target), pooled.detach()


def collate(items):
    """Pad variable-length candidate lists and mark the real clips with a mask."""
    count = max(x["video"].shape[0] for x in items)
    video = torch.zeros(len(items), count, DIM)
    mask = torch.zeros(len(items), count, dtype=torch.bool)
    for i, item in enumerate(items):
        k = item["video"].shape[0]
        video[i, :k] = item["video"].float()
        mask[i, :k] = True
    return torch.stack([x["text"].float() for x in items]), video, mask


def validate_item(item):
    if not isinstance(item, dict):
        raise ValueError("Each bag must be a dictionary")
    t, v = item.get("text"), item.get("video")
    if not isinstance(t, torch.Tensor) or t.shape != (DIM,):
        raise ValueError("Text embedding must have shape [768]")
    if not isinstance(v, torch.Tensor) or v.ndim != 2 or v.shape[1] != DIM or v.shape[0] < 1:
        raise ValueError("Visual embeddings must have shape [K,768], K >= 1")
    if any(x.layout != torch.strided or x.is_complex() for x in (t, v)):
        raise ValueError("Embeddings must be dense real-valued tensors")
    if not torch.isfinite(t).all() or not torch.isfinite(v).all():
        raise ValueError("Embeddings contain NaN or infinity")
    meta = item.get("meta", {})
    if not isinstance(meta, dict) or not str(meta.get("token", "")).strip():
        raise ValueError("Each bag needs meta.token")
    return item


def iter_items(directory):
    if (Path(directory) / ".incomplete").exists():
        raise ValueError("Bag preparation is incomplete; correct the input and use a fresh output directory")
    paths = sorted(Path(directory).glob("train_shard_*.pt"))
    if not paths:
        raise ValueError(f"No train_shard_*.pt in {directory}")
    for path in paths:
        # mmap avoids allocating an entire historical gigabyte shard at once.
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as exc:
            if "mmap" not in str(exc):
                raise
            payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict):
            payload = payload.get("items", [payload])
        if not isinstance(payload, list):
            raise ValueError(f"Unsupported shard structure: {path.name}")
        for index, item in enumerate(payload):
            try:
                yield validate_item(item)
            except ValueError as exc:
                raise ValueError(f"{path.name}, item {index}: {exc}") from exc


def load_model(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    model = MILAlign()
    # Reject incompatible architectures rather than exporting random projections.
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Checkpoint contains NaN or infinite weights")
    return model.to(device).eval()

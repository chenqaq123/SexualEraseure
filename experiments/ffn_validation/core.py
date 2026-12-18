"""Generation-token-only observations, coordinate-safe bases, and edit controls."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class TokenLayout:
    generated: int
    reference: int
    text: int

    def generated_slice(self, stream):
        if self.generated <= 0 or min(self.reference, self.text) < 0:
            raise ValueError("Invalid token counts")
        if stream not in ("image", "single"):
            raise ValueError("Text FFNs are outside generated-token observation scope")
        start = self.text if stream == "single" else 0
        return slice(start, start + self.generated)

    def select(self, x, stream):
        s = self.generated_slice(stream)
        expected = self.generated + self.reference + (self.text if stream == "single" else 0)
        if x.ndim != 3 or x.shape[1] != expected:
            raise ValueError(f"Expected [batch,{expected},channels], got {tuple(x.shape)}")
        return x[:, s, :]

def native_ffn_input(x, layout, stream, attention_width=0):
    """Input to output projection: after GELU, never pre-GELU proj_mlp output."""
    x = layout.select(x, stream)
    if stream == "single":
        if not 0 < attention_width < x.shape[-1]:
            raise ValueError("Single-stream projection requires actual attention prefix width")
        return x[..., attention_width:]
    if attention_width:
        raise ValueError("Dual-stream FFN has no attention prefix")
    return x

def orth(matrix, rank=None):
    x = matrix.float()
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError("Expected a finite matrix")
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    if not s.numel() or s[0] == 0:
        return x.new_empty((x.shape[0], 0))
    tol = torch.finfo(x.dtype).eps * max(x.shape) * s[0]
    actual = int((s > tol).sum())
    if rank is not None:
        if rank < 1:
            raise ValueError("Rank must be positive")
        actual = min(rank, actual)
    return u[:, :actual]

def concept_basis(differences, rank, centered=False):
    x = differences.float()
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("Need at least two sample summaries")
    if centered:
        x = x - x.mean(0, keepdim=True)
    return orth(x.T, rank)

def compare_subspaces(a, b):
    """Caller must ensure same checkpoint, module, stream and coordinates."""
    if a.shape[0] != b.shape[0]:
        raise ValueError("Ambient dimensions differ")
    a, b = orth(a), orth(b)
    ra, rb = a.shape[1], b.shape[1]
    if not ra or not rb:
        return dict(rank_a=ra, rank_b=rb, mean_cosine_squared=None,
                    symmetric_overlap=None, angles_degrees=[])
    cos = torch.linalg.svdvals(a.T @ b).clamp(0, 1)
    energy = cos.square().sum()
    return dict(rank_a=ra, rank_b=rb, mean_cosine_squared=float(energy / min(ra, rb)),
                symmetric_overlap=float(2 * energy / (ra + rb)),
                angles_degrees=torch.rad2deg(torch.acos(cos)).tolist())

def weight_delta(weight_columns, basis, strength):
    if not 0 <= strength <= 1 or weight_columns.shape[1] != basis.shape[0]:
        raise ValueError("Invalid strength or channel coordinates")
    q = orth(basis)
    return -strength * (weight_columns.float() @ q) @ q.T

def generation_only_projection(x, layout, stream, channels, basis, strength, attention_width=0):
    """Diagnostic activation edit; a permanent weight edit has broader token scope."""
    native_ffn_input(x, layout, stream, attention_width)
    if not 0 <= strength <= 1:
        raise ValueError("Invalid strength")
    offset = attention_width if stream == "single" else 0
    idx = channels.to(x.device, torch.long) + offset
    if idx.numel() != basis.shape[0] or idx.numel() != torch.unique(idx).numel():
        raise ValueError("Channels must be unique and match basis")
    if not idx.numel() or int(idx.min()) < offset or int(idx.max()) >= x.shape[-1]:
        raise ValueError("Channels out of bounds")
    out = x.clone()
    sl = layout.generated_slice(stream)
    h = out[:, sl, :].index_select(-1, idx).float()
    q = orth(basis.to(x.device))
    out[:, sl, idx] = (h - strength * (h @ q) @ q.T).to(out.dtype)
    return out

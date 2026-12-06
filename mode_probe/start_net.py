"""Per-task trained start: a small residual U-Net that maps the image after the FIRST data step to an estimate of the clean image (trained on model samples only)."""
import torch, torch.nn as nn, torch.nn.functional as F
class RB(nn.Module):
    def __init__(s, ci, co):
        super().__init__(); s.a = nn.Conv2d(ci, co, 3, padding=1); s.b = nn.Conv2d(co, co, 3, padding=1); s.n1 = nn.GroupNorm(min(8, co), co); s.n2 = nn.GroupNorm(min(8, co), co); s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(s, x): h = F.silu(s.n1(s.a(x))); h = s.n2(s.b(h)); return F.silu(h + s.sk(x))
class UNet(nn.Module):
    def __init__(s, ch=(48, 96, 192, 384)):
        super().__init__(); s.inp = nn.Conv2d(3, ch[0], 3, padding=1); s.enc = nn.ModuleList(); s.dn = nn.ModuleList(); c = ch[0]
        for k in ch: s.enc.append(nn.Sequential(RB(c, k), RB(k, k))); s.dn.append(nn.Conv2d(k, k, 3, stride=2, padding=1)); c = k
        s.mid = nn.Sequential(RB(c, c), RB(c, c)); s.dec = nn.ModuleList()
        for k in reversed(ch): s.dec.append(nn.Sequential(RB(c + k, k), RB(k, k))); c = k
        s.out = nn.Conv2d(c, 3, 3, padding=1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x):
        h = s.inp(x); sk = []
        for e, d in zip(s.enc, s.dn): h = e(h); sk.append(h); h = d(h)
        h = s.mid(h)
        for dc in s.dec: h = dc(torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), sk.pop()], 1))
        return x + s.out(h)
_C = {}
def apply(z, path):
    if path not in _C: n = UNet().to(z.device); n.load_state_dict(torch.load(path, map_location=z.device)); n.eval(); _C[path] = n
    with torch.no_grad(): return _C[path](z.float().clamp(-1.5, 1.5)).clamp(-1, 1).to(z.dtype)

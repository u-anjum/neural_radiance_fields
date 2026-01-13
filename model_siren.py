import torch
import torch.nn as nn
import numpy as np

class SineLayer(nn.Module):
    def __init__(self, in_dim, out_dim, w0=30.0, is_first=False):
        super().__init__()
        self.w0 = w0
        self.in_dim = in_dim
        self.linear = nn.Linear(in_dim, out_dim)
        self.init_weights(is_first)

    def init_weights(self, is_first: bool):
        with torch.no_grad():
            if is_first:
                # SIREN first-layer init
                self.linear.weight.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
            else:
                # SIREN hidden-layer init
                bound = np.sqrt(6.0 / self.in_dim) / self.w0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


class NerfSiren(nn.Module):
    """
    Drop-in replacement for your Nerf class:
    - forward(xyz, d) -> (rgb, sigma) with sigma shape [B]
    - intersect(x, d) calls forward(x, d)
    """
    def __init__(self, hidden_dim=256, w0=30.0):
        super().__init__()

        # "Geometry" trunk: xyz -> hidden
        self.l1 = SineLayer(3, hidden_dim, w0=w0, is_first=True)
        self.l2 = SineLayer(hidden_dim, hidden_dim, w0=w0)
        self.l3 = SineLayer(hidden_dim, hidden_dim, w0=w0)
        self.l4 = SineLayer(hidden_dim, hidden_dim, w0=w0)

        # Heads
        self.sigma_head = nn.Linear(hidden_dim, 1)          # density (view-independent)
        self.feature_head = nn.Linear(hidden_dim, hidden_dim)

        # Color branch: (features + dir) -> rgb
        self.c1 = SineLayer(hidden_dim + 3, hidden_dim // 2, w0=w0)
        self.rgb_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )

    def forward(self, xyz, d):
        """
        xyz: [B, 3]
        d:   [B, 3]
        returns:
            rgb:  [B, 3] in [0,1]
            sigma:[B] (ReLU applied like your original)
        """
        h = self.l1(xyz)
        h = self.l2(h)
        h = self.l3(h)
        h = self.l4(h)

        sigma = torch.relu(self.sigma_head(h)).squeeze(-1)   # [B]
        feat = self.feature_head(h)                          # [B, hidden_dim]

        h_c = self.c1(torch.cat([feat, d], dim=1))
        rgb = self.rgb_head(h_c)                             # [B, 3]

        return rgb, sigma

    def intersect(self, x, d):
        # Keep old API
        return self.forward(x, d)

import torch
import math

def make_rays(cam_pos, look_at, up, H=400, W=400, fov=60, device='cpu'):
    cam_pos = cam_pos.to(device)
    look_at = look_at.to(device)
    up = up.to(device)

    # Build camera basis
    forward = (look_at - cam_pos)
    forward = forward / forward.norm()
    right = torch.cross(forward, up)
    right = right / right.norm()
    new_up = torch.cross(right, forward)

    # Image plane
    fov_rad = math.radians(fov)
    aspect = W / H
    img_h = 2 * math.tan(fov_rad / 2)
    img_w = img_h * aspect

    # Pixel grid
    i, j = torch.meshgrid(
        torch.linspace(0, H - 1, H, device=device),
        torch.linspace(0, W - 1, W, device=device),
        indexing='ij'
    )

    x = (j + 0.5) / W - 0.5
    y = (i + 0.5) / H - 0.5

    x *= img_w
    y *= -img_h  # flip y

    dirs = (
        forward[None,None,:] 
        + x[...,None] * right[None,None,:]
        + y[...,None] * new_up[None,None,:]
    )
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)

    origins = cam_pos[None,None,:].expand(H, W, 3)
    return origins, dirs
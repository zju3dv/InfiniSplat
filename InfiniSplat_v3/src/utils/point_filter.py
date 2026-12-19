# Modified for SplatAnything: inference-only release.
"""Filter pixels near relative depth discontinuities before Gaussian merging."""
import torch
import torch.nn.functional as F


def flying_point_mask(depth, valid_mask=None, rtol=0.03, kernel_size=3):
    """Return a [B, S*H*W] keep mask, matching the source WorldGS depth-edge filter."""
    batch, views, height, width = depth.shape
    image = depth.reshape(-1, 1, height, width).float()
    padding = kernel_size // 2
    if valid_mask is None:
        upper = image
        lower = -image
    else:
        valid = valid_mask.reshape(-1, 1, height, width).bool()
        negative_inf = torch.full_like(image, float('-inf'))
        upper = torch.where(valid, image, negative_inf)
        lower = torch.where(valid, -image, negative_inf)
    spread = (F.max_pool2d(upper, kernel_size, stride=1, padding=padding)
              + F.max_pool2d(lower, kernel_size, stride=1, padding=padding))
    keep = ~((spread / image.clamp_min(1e-8)) > rtol)
    keep = keep.reshape(batch, views, height, width)
    if valid_mask is not None:
        keep &= valid_mask.bool()
    return keep.reshape(batch, -1)


def free_space_mask(points, depth, poses, intrinsics, min_views, rtol=0.05, kernel_size=3):
    """Return a [B, N] keep mask that drops points other views see through.

    A point contradicts view j when it projects inside view j more than rtol (relative) in
    front of view j's depth there; points behind that surface are occluded, not contradicted.
    The surface depth is min-pooled over kernel_size pixels, so a point landing just beside a
    thin foreground object is not penalized. Points contradicting min_views or more views are
    dropped. points [B, N, 3] share the frame and scale of depth [B, S, H, W], OpenCV c2w
    poses [B, S, 4, 4], and pixel intrinsics [B, S, 3, 3].
    """
    batch, views, height, width = depth.shape
    image = depth.reshape(-1, 1, height, width).float()
    near = -F.max_pool2d(-image, kernel_size, stride=1, padding=kernel_size // 2)
    near = near.reshape(batch, views, height * width)
    world_to_camera = torch.linalg.inv(poses.float())
    votes = torch.zeros(points.shape[:2], dtype=torch.int32, device=points.device)
    for view in range(views):
        camera = (points.float() @ world_to_camera[:, view, :3, :3].transpose(-1, -2)
                  + world_to_camera[:, view, None, :3, 3])
        z = camera[..., 2]
        pixel = camera @ intrinsics[:, view].float().transpose(-1, -2)
        u, v = (pixel[..., :2] / z[..., None]).nan_to_num().round().unbind(-1)
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        index = (v.clamp(0, height - 1) * width + u.clamp(0, width - 1)).long()
        votes += (inside & (z < near[:, view].gather(1, index) * (1 - rtol))).int()
    return votes < min_views

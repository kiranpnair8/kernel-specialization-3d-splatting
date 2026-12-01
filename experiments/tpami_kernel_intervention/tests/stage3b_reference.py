"""Independent float64 formulas for Stage 3B fixed-support gradient probes."""

import torch


def symmetric3(packed):
    xx, xy, xz, yy, yz, zz = packed.unbind(-1)
    return torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), dim=-1).reshape(-1, 3, 3)


def covariance_from_scale(scales, rotation, modifier):
    r, x, y, z = rotation.unbind(-1)
    matrix = torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - r*z), 2 * (x*z + r*y),
        2 * (x*y + r*z), 1 - 2 * (x*x + z*z), 2 * (y*z - r*x),
        2 * (x*z - r*y), 2 * (y*z + r*x), 1 - 2 * (x*x + y*y),
    ), dim=-1).reshape(-1, 3, 3)
    return matrix @ torch.diag_embed((modifier * scales).square()) @ matrix.transpose(-1, -2)


def effective_opacity(cov2d, opacity, antialiasing):
    filtered = cov2d + torch.eye(2, dtype=cov2d.dtype, device=cov2d.device) * 0.3
    if not antialiasing:
        return filtered, opacity
    ratio = torch.linalg.det(cov2d) / torch.linalg.det(filtered)
    # Explicitly choose zero covariance derivative at the clipping boundary.
    scale = torch.where(ratio > 2.5e-5, ratio, 2.5e-5).sqrt()
    return filtered, opacity * scale


def project_covariance(cov3d, view, world, width, height, tanx, tany):
    view_position = world @ view[:3, :3] + view[3, :3]
    x, y, z = view_position.unbind(-1)
    fx, fy = width / (2 * tanx), height / (2 * tany)
    zero = torch.zeros_like(z)
    jacobian = torch.stack((
        fx / z, zero, -fx * (x/z).clamp(-1.3*tanx, 1.3*tanx) / z,
        zero, fy / z, -fy * (y/z).clamp(-1.3*tany, 1.3*tany) / z,
    ), dim=-1).reshape(-1, 2, 3)
    transform = jacobian @ view[:3, :3].T
    return transform @ cov3d @ transform.transpose(-1, -2), z


def projected_terms(settings, inputs):
    world = inputs["means3D"]
    height, width = settings["image_height"], settings["image_width"]
    dtype, device = world.dtype, world.device
    cov3d = (symmetric3(inputs["cov3D_precomp"]) if "cov3D_precomp" in inputs else
             covariance_from_scale(inputs["scales"], inputs["rotations"], settings["scale_modifier"]))
    cov2d, depths = project_covariance(cov3d, settings["viewmatrix"], world, width, height,
                                       settings["tanfovx"], settings["tanfovy"])
    filtered, opacity = effective_opacity(cov2d, inputs["opacities"][:, 0], settings["antialiasing"])
    homogeneous = torch.cat((world, torch.ones_like(world[:, :1])), dim=1) @ settings["projmatrix"]
    ndc = homogeneous[:, :2] / (homogeneous[:, 3:] + 1e-7) + inputs["means2D"][:, :2]
    center = ((ndc + 1) * world.new_tensor([width, height]) - 1) * 0.5
    y, x = torch.meshgrid(torch.arange(height, dtype=dtype, device=device),
                          torch.arange(width, dtype=dtype, device=device), indexing="ij")
    pixels = torch.stack((x, y), dim=-1)
    delta = center[:, None, None, :] - pixels
    solved = torch.linalg.solve(filtered, delta.reshape(len(world), -1, 2).transpose(1, 2))
    q = (delta * solved.transpose(1, 2).reshape_as(delta)).sum(dim=-1)
    return q, opacity, depths, filtered


def radial_alpha(q, opacity, beta):
    if beta == 1:
        positive = q > 0
        radial = torch.where(positive, torch.where(positive, q, 1.).sqrt(), 0.)
    else:
        radial = q if beta == 2 else q.square()
    return opacity[:, None, None] * torch.exp(-0.5 * radial)


def fixed_support_render(settings, inputs, active, order, sh_colors=None):
    """Freeze center masks and order. Use the exact kernel away from the cusp."""
    world = inputs["means3D"]
    height, width = settings["image_height"], settings["image_width"]
    q, opacity, depths, _ = projected_terms(settings, inputs)
    alphas = radial_alpha(q, opacity, settings["kernel_beta"])
    colors = inputs["colors_precomp"] if "colors_precomp" in inputs else sh_colors(inputs, settings).clamp_min(0)
    rgb = world.new_zeros((3, height, width))
    depth = world.new_zeros((1, height, width))
    transmittance = world.new_ones((height, width))
    for i in order:
        alpha = torch.where(active[i], alphas[i].clamp_max(0.99), 0.)
        weight = alpha * transmittance
        rgb = rgb + colors[i, :, None, None] * weight
        depth = depth + weight / depths[i]
        transmittance = transmittance * (1 - alpha)
    return rgb + settings["bg"][:, None, None] * transmittance, depth

"""Numeric opacity checks for the real-scene pilot, separate from Gate B."""

import json
import os

import torch


def numeric_summary(tensor):
    values = tensor.detach().flatten()
    usable = values[torch.isfinite(values)].float()
    return dict(
        min=usable.min().item() if usable.numel() else None,
        max=usable.max().item() if usable.numel() else None,
        quantiles=dict(zip(("p01", "p10", "p50", "p90", "p99"),
                           usable.quantile(usable.new_tensor([.01, .10, .50, .90, .99])).tolist()))
        if usable.numel() else {},
        nan=int(values.isnan().sum()), inf=int(values.isinf().sum()),
    )


def opacity_report(model, beta, iteration, phase, reason):
    with torch.no_grad():
        raw = model._opacity.detach()
        opacity = model.get_opacity.detach()
        grad = model._opacity.grad
        count = opacity.numel()
        zero = int((opacity == 0).sum())
        one = int((opacity == 1).sum())
        state = model.optimizer.state.get(model._opacity, {}) if model.optimizer is not None else {}
        return dict(beta=beta, iteration=iteration, phase=phase, reason=reason,
                    primitives=len(raw), raw_dtype=str(raw.dtype), raw_logits=numeric_summary(raw),
                    activated=numeric_summary(opacity), exact_zero=zero, exact_one=one,
                    zero_fraction=zero/count if count else None, one_fraction=one/count if count else None,
                    out_of_range=int(((opacity < 0) | (opacity > 1)).sum()),
                    gradient_finite=bool(torch.isfinite(grad).all()) if grad is not None else None,
                    opacity_gradient=numeric_summary(grad) if grad is not None else None,
                    opacity_adam_finite={name: bool(torch.isfinite(value).all())
                                         for name, value in state.items() if torch.is_tensor(value)})


def persist(path, report):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(report, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@torch.no_grad()
def saturation_count(model, *, boundary_probe_passed):
    """Accept upper rounding only after checking the actual float32 path."""
    raw = model._opacity
    opacity = model.get_opacity
    if not bool(torch.isfinite(raw).all() & torch.isfinite(opacity).all()):
        raise RuntimeError("Nonfinite opacity logits or activation")
    if bool(((opacity < 0) | (opacity > 1)).any()):
        raise RuntimeError("Opacity activation outside [0, 1]")
    if bool((opacity == 0).any()):
        raise RuntimeError("Zero opacity is unsafe for the unguarded inverse-sigmoid reset")
    upper = opacity == 1
    count = int(upper.sum())
    if count:
        if not (boundary_probe_passed and raw.dtype == torch.float32 and opacity.dtype == torch.float32
                and bool((raw[upper].sigmoid() == 1).all())):
            raise RuntimeError("Upper opacity endpoint lacks verified float32 sigmoid evidence")
        grad = raw.grad
        if grad is not None and not bool((grad[upper] == 0).all()):
            raise RuntimeError("Saturated raw opacity has a nonzero or nonfinite gradient")
    return count


def gpu_boundary_probe(rasterize, model, beta):
    """Exercise actual CUDA at both sigmoid endpoints before real training."""
    from gpu_smoke_test import inputs, settings

    evidence = {}
    for expected, logit in ((0, -1000.), (1, 20.)):
        raw = torch.tensor([[logit]], dtype=torch.float32, device="cuda", requires_grad=True)
        opacity = model.opacity_activation(raw)
        opacity.retain_grad()
        tensors = {name: value[:1].detach().requires_grad_() for name, value in inputs().items()}
        tensors["opacities"] = opacity
        rgb, radii, depth = rasterize(settings(beta)._asdict(), tensors)
        (rgb.sum() + depth.sum()).backward()
        reset_logits = model.inverse_opacity_activation(opacity.detach().clamp_max(.01))
        evidence[str(expected)] = dict(
            logit=logit, opacity=opacity.item(), radius=int(radii.item()), rgb_max=rgb.max().item(),
            depth_max=depth.max().item(), raw_gradient=raw.grad.item(), activated_gradient=opacity.grad.item(),
            finite_outputs=bool(torch.isfinite(rgb).all() & torch.isfinite(depth).all()),
            finite_gradients=all(value.grad is not None and bool(torch.isfinite(value.grad).all())
                                 for value in tensors.values()) and bool(torch.isfinite(raw.grad).all()),
            reset_finite=bool(torch.isfinite(reset_logits).all()),
        )
        for key in ("rgb_max", "depth_max", "raw_gradient", "activated_gradient"):
            if not torch.isfinite(torch.tensor(evidence[str(expected)][key])):
                evidence[str(expected)][key] = None
    zero, one = evidence["0"], evidence["1"]
    passed = (
        all(row["finite_outputs"] and row["finite_gradients"] and row["opacity"] == int(endpoint)
            and row["raw_gradient"] == 0 for endpoint, row in evidence.items())
        and zero["rgb_max"] == zero["depth_max"] == 0 and (zero["radius"] > 0) == (beta == 2)
        and not zero["reset_finite"] and one["reset_finite"] and one["radius"] > 0
        and one["rgb_max"] > 0 and one["depth_max"] > 0
    )
    return dict(beta=beta, passed=passed, endpoints=evidence)

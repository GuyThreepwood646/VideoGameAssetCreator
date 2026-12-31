import math

import torch
from tqdm import tqdm

from ..multiview import ViewFrame


def _flow_timesteps(steps, time_shift, device):
    if not math.isfinite(time_shift) or time_shift <= 0:
        raise ValueError("time_shift must be finite and positive.")
    times = torch.linspace(0.0, 1.0, steps + 1, device=device)
    if time_shift == 1.0:
        return times
    factor = 1.0 / time_shift
    times = factor * times / (1 + (factor - 1) * times)
    times[-1] = 1.0
    if not (times[1:] > times[:-1]).all():
        raise ValueError("time_shift must produce strictly increasing timesteps.")
    return times


@torch.inference_mode()
def sample_x0(
    model,
    latents_index,
    cond,
    generator,
    *,
    patch_size,
    steps,
    guidance_scale,
    cfg_interval,
    resolution: int | None = None,
    clamp_range: tuple[float, float] = (-1.0, 1.0),
    time_shift: float = 1.0,
    occupied: torch.Tensor | None = None,
    on_sampling_step=None,
):
    """Sample clean predictions for dense SDF patches, or for the occupied albedo voxels when occupied is given.

    cond is one image context, or a list of (ViewFrame, context, weight) for multiview sampling, front first:
    every step blends the views' predictions, turned back to the mesh frame, with weights [N, 1, 1] (per
    patch) or [N, p³, 1] (per voxel) that sum to 1. Each view costs one more pass per step.
    """
    clamp_min, clamp_max = clamp_range
    if not clamp_min <= clamp_max:
        raise ValueError("clamp_range requires a lower bound less than or equal to its upper bound.")
    device = latents_index.device
    num_patches = len(latents_index)
    # The entry script passes a float32 image into sample() inside CUDA autocast.
    latents = torch.randn(
        (num_patches, patch_size**3 * model.out_channels),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    # Albedo is sampled only at voxels on the surface; the other slots of each patch stay zero.
    missing = None if occupied is None else ~occupied.unsqueeze(-1)
    if missing is not None:
        latents.view(num_patches, patch_size**3, -1).masked_fill_(missing, 0)
    layout = [slice(0, num_patches)]
    timesteps = _flow_timesteps(steps, time_shift, device)
    low, high = cfg_interval
    # CFG applies only inside cfg_interval; elsewhere its scale is 1 and the result is x_cond, so the
    # unconditional pass is skipped there. Decided on the same float32 timesteps as the reference.
    guided = ((timesteps[:-1] < high) & ((low == 0) | (timesteps[:-1] > low))).tolist()

    def predict(state, index, context, timestep, i):
        def clean(**options):
            x = model(state, index, layout, timestep, context, **options).reshape_as(state)
            # The reference combines albedo predictions in float32.
            return x if missing is None else x.float()

        x_cond = clean()
        if guidance_scale > 1 and guided[i]:
            # The unconditional context is all zeros; null_context computes that without attending over it.
            x_uncond = clean(null_context=True)
            return x_uncond + guidance_scale * (x_cond - x_uncond)
        return x_cond

    views = None if isinstance(cond, torch.Tensor) else cond
    desc = "Sampling" if missing is None else "Albedo"
    if resolution is not None:
        desc += f" {resolution}³"
    if views is not None:
        # Views no patch uses would only cost time.
        views = [view for v, view in enumerate(views) if v == 0 or view[2].max() > 0]
        desc += f" ({len(views)} views)"
    for i in tqdm(range(steps), desc=f"{desc} shape={tuple(latents.shape)}"):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        timestep = t.reshape(1).to(latents.dtype)
        if views is None:
            output = predict(latents, latents_index, cond, timestep, i)
        else:
            output = torch.zeros(latents.shape, dtype=torch.float32, device=device)
            for frame, context, weight in views:
                frame.add_from_view(
                    output, predict(frame.to_view(latents, context.dtype), frame.coords, context, timestep, i), weight
                )
        output = output.clamp(clamp_min, clamp_max)
        # SDF sampling also draws the final noise (weighted 0), which keeps the next stage's RNG sequence.
        if missing is None or i + 1 < steps:
            noise = torch.randn(output.shape, device=device, dtype=output.dtype, generator=generator)
            latents = output * t_next + (1 - t_next) * noise
        else:
            latents = output
        if missing is not None:
            latents.view(num_patches, patch_size**3, -1).masked_fill_(missing, 0)
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents


@torch.inference_mode()
def sample_albedo(model, coords, context, generator, *, resolution, patch_size, time_shift=2.0, **sampling):
    """Pack surface voxels for diffusion and return RGB colors in input XYZ order.

    context is one image context, or a list of (view name, context, weight per voxel of coords), front first.
    """
    p = patch_size
    if type(p) is not int or p <= 0 or resolution % p:
        raise ValueError("Texture patch_size must be a positive integer that divides the voxel resolution.")
    width = resolution // p
    x, y, z = (coords.long() // p).unbind(1)
    keys, block = torch.unique((x * width + y) * width + z, sorted=True, return_inverse=True)
    index = torch.stack((torch.zeros_like(keys), keys // width**2, keys // width % width, keys % width), 1).int()
    x, y, z = (coords.long() % p).unbind(1)
    slots = (x * p + y) * p + z
    occupied = torch.zeros((len(keys), p**3), dtype=torch.bool, device=coords.device)
    occupied[block, slots] = True
    if not isinstance(context, torch.Tensor):
        views = []
        for name, view_context, weight in context:
            dense = torch.zeros((len(keys), p**3, 1), device=coords.device)
            dense[block, slots, 0] = weight
            views.append((ViewFrame(name, index, p, width), view_context, dense))
        context = views
    latents = sample_x0(
        model, index, context, generator, patch_size=p, resolution=resolution,
        time_shift=time_shift, occupied=occupied, **sampling,
    )
    colors = latents.view(len(keys), p**3, 3)[block, slots]
    if not torch.isfinite(colors).all():
        raise FloatingPointError("Non-finite albedo prediction.")
    return ((colors + 1) * 0.5).clamp_(0, 1)

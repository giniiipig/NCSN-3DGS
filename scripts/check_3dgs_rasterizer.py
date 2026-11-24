"""Render and differentiate a single Gaussian using the project-local CUDA build."""

from pathlib import Path
import sys

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    build = root / "build/3dgs/rasterizer"
    libraries = list(build.glob("lib.*/diff_gaussian_rasterization/_C*.so"))
    if len(libraries) != 1:
        raise SystemExit(f"Expected one compiled rasterizer in {build}; found {len(libraries)}")
    sys.path.insert(0, str(libraries[0].parents[1]))
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    device = torch.device("cuda:0")
    near, far = 0.01, 100.0
    view = torch.eye(4, device=device)
    projection = view.clone()
    projection[2, 2] = far / (far - near)
    projection[2, 3] = 1.0
    projection[3, 2] = -(far * near) / (far - near)
    projection[3, 3] = 0.0
    rasterizer = GaussianRasterizer(GaussianRasterizationSettings(
        image_height=32, image_width=32, tanfovx=1.0, tanfovy=1.0,
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=view, projmatrix=projection, sh_degree=0,
        campos=torch.zeros(3, device=device), prefiltered=False, debug=False,
        antialiasing=False,
    ))
    center = torch.tensor([[0.0, 0.0, 2.0]], device=device, requires_grad=True)
    screen = torch.zeros_like(center, requires_grad=True)
    opacity = torch.tensor([[0.8]], device=device, requires_grad=True)
    image, radii, depth = rasterizer(
        means3D=center, means2D=screen, opacities=opacity,
        colors_precomp=torch.tensor([[1.0, 0.2, 0.1]], device=device),
        scales=torch.full_like(center, 0.2),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device),
    )

    if image.shape != (3, 32, 32) or radii.item() <= 0:
        raise RuntimeError("Expected a visible Gaussian in a 32 x 32 image")
    if not all(torch.isfinite(output).all().item() for output in (image, depth)):
        raise RuntimeError("Nonfinite rasterizer output")
    loss = image.sum()
    if loss.item() <= 0:
        raise RuntimeError("Rendered image has zero signal")
    loss.backward()
    for name, value in (("center", center), ("screen", screen), ("opacity", opacity)):
        if value.grad is None or not torch.isfinite(value.grad).all().item():
            raise RuntimeError(f"Missing or nonfinite gradient for {name}")
    if opacity.grad.item() <= 0:
        raise RuntimeError("Expected a positive opacity gradient")
    print(f"Rasterizer passed on {torch.cuda.get_device_name(device)}")
    print(f"Radius: {radii.item()}, image sum: {loss.item()}, opacity gradient: {opacity.grad.item()}")


if __name__ == "__main__":
    main()

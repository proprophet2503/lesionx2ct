"""Forward projection (digitally reconstructed radiograph, DRR) and back-projection of CT volumes.

Two backends:
  'dvg'   the CUDA cone-beam projector of DVG-Diffusion (from XraySyn): source-to-detector distance 1200, pixel
          size 1.0, trilinear sampling, the geometry the pretrained models were trained with. Used for all real
          training, DRR export and inference.
  'torch' a pure-PyTorch parallel-beam stand-in (rotate the volume about its first axis, sum along the last axis;
          back-projection is its exact adjoint by autograd). It runs on the CPU and exists for the smoke test and
          unit tests only: its images are not the ones the pretrained models expect.

A view is given by its pose in units of pi about the first volume axis, as in DVG-Diffusion:
  frontal -0.5, lateral 0.0, and -0.25 for the synthesized 45-degree view.
"""
import numpy as np
import torch
import torch.nn.functional as F

POSES = {"frontal": -0.5, "lateral": 0.0, "oblique45": -0.25}


def _six_dof(translation, rotation):
    """4x4 rigid transform: rotate z, then y, then x, then translate (same convention as DVG-Diffusion)."""
    x, y, z = translation
    tx, ty, tz = rotation
    rz = np.array([[np.cos(tz), -np.sin(tz), 0, 0], [np.sin(tz), np.cos(tz), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    ry = np.array([[np.cos(ty), 0, np.sin(ty), 0], [0, 1, 0, 0], [-np.sin(ty), 0, np.cos(ty), 0], [0, 0, 0, 1]])
    rx = np.array([[1, 0, 0, x], [0, np.cos(tx), -np.sin(tx), y], [0, np.sin(tx), np.cos(tx), z], [0, 0, 0, 1]])
    return rx.dot(ry).dot(rz)


def pose_matrix(pose, batch, device):
    """(max(batch, 4), 4, 4) transform of one view. The CUDA kernel reads the first `batch` rows; DVG-Diffusion
    always passes 4 identical rows, which is kept here so the numerics match."""
    p = np.asarray([pose, 0, 0, 0, 0, 0], dtype=np.float64) * np.pi
    t = torch.tensor(_six_dof(p[3:], p[:3]), dtype=torch.float32, device=device)
    return t[None].repeat(max(batch, 4), 1, 1)


class Projector:
    def __init__(self, size, backend="dvg", device="cuda"):
        self.size, self.backend, self.device = int(size), backend, torch.device(device)
        if backend == "dvg":
            from lesionx2ct.third_party import drr_projector_class
            if self.device.type != "cuda":
                raise ValueError("the 'dvg' projector needs a CUDA device")
            cls = drr_projector_class()
            kw = dict(volume_shape=(self.size,) * 3, detector_shape=(self.size,) * 2, pixel_size=(1.0, 1.0),
                      interp="trilinear", source_to_detector_distance=1200)
            self._fp = cls(mode="forward", **kw).to(self.device)
            self._bp = cls(mode="backward", **kw).to(self.device)
        elif backend != "torch":
            raise ValueError(f"unknown projector backend '{backend}' (dvg | torch)")

    # ------------------------------------------------------------------ public API
    def forward(self, volume, pose):
        """volume (B, 1, S, S, S) -> image (B, 1, S, S). Differentiable (adjoint backward)."""
        if self.backend == "dvg":
            return self._fp(volume.contiguous(), pose_matrix(pose, volume.shape[0], volume.device))
        return self._torch_forward(volume, pose)

    def backward(self, image, pose):
        """image (B, 1, S, S) -> back-projected volume (B, 1, S, S, S)."""
        if self.backend == "dvg":
            return self._bp(image.contiguous(), pose_matrix(pose, image.shape[0], image.device))
        return self._torch_backward(image, pose)

    # ------------------------------------------------------------------ torch stand-in (tests only)
    def _grid(self, volume, pose):
        a = float(pose) * np.pi
        c, s = np.cos(a), np.sin(a)
        theta = torch.tensor([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0]], dtype=volume.dtype, device=volume.device)
        return F.affine_grid(theta[None].expand(volume.shape[0], 3, 4), list(volume.shape), align_corners=False)

    def _torch_forward(self, volume, pose):
        rotated = F.grid_sample(volume, self._grid(volume, pose), mode="bilinear", padding_mode="zeros",
                                align_corners=False)
        return rotated.sum(dim=-1) / 10.0

    def _torch_backward(self, image, pose):
        b, c, h, w = image.shape
        with torch.enable_grad():
            zero = torch.zeros(b, c, h, w, w, dtype=image.dtype, device=image.device, requires_grad=True)
            out = self._torch_forward(zero, pose)
            (vol,) = torch.autograd.grad(out, zero, grad_outputs=image, create_graph=image.requires_grad)
        return vol * 100.0  # same scale as the CUDA projector (forward / 10, backward of 10 x input)


def make_projector(size, backend, device):
    """backend 'auto': the CUDA projector when available on a CUDA device, otherwise the torch stand-in (warns)."""
    device = torch.device(device)
    if backend == "auto":
        try:
            from lesionx2ct.third_party import drr_projector_class
            if device.type == "cuda":
                drr_projector_class()
                return Projector(size, "dvg", device)
        except ImportError:
            pass
        print("warning: using the PyTorch stand-in projector (tests only, not the geometry of the paper)", flush=True)
        return Projector(size, "torch", device)
    return Projector(size, backend, device)

"""The DPRC holography workload: server-side encode and edge-side reconstruction.

torch, numpy, PIL and the DPRC modules are imported inside the functions so the
rest of the package (schedulers, metrics) can be imported and tested without them.
"""

import contextlib
import io
from typing import TYPE_CHECKING, Any, Callable, Tuple

from .paths import add_dprc_to_path

if TYPE_CHECKING:
    import torch

    # DPRC is untyped: the network and its bitstreams are ``Any``.
    Propagator = Callable[[torch.Tensor], torch.Tensor]

add_dprc_to_path()

# Image height and width must be multiples of this, or DPRC's network fails with a
# tensor size mismatch (checked: 144 and 160 work, 136 and 540 do not).
SIZE_MULTIPLE = 16

# (weights_path, channel, prop_dist_cm, pixel_pitch_um): the arguments of load_dprc.
ModelArgs = Tuple[str, str, float, float]

WAVELENGTH_M = {"r": 638e-9, "g": 520e-9, "b": 450e-9}  # same as DPRC


def load_dprc(
    weights_path: str, channel: str, prop_dist_cm: float, pixel_pitch_um: float
) -> Tuple[Any, "Propagator", Any]:
    """Build the DPRC network and load trained weights for one colour channel.

    Also builds the entropy decoder's lookup tables and the light-propagation
    step that turns a phase map into an image.
    Returns ``(net, propagator, load_state_dict_report)``.
    """
    import types

    import torch
    from networks import get_network
    from reconstruction import holo_propagator

    cfg = types.SimpleNamespace(
        compress=True,
        is_train=False,
        prop_dist=prop_dist_cm * 1e-2,
        wavelength=WAVELENGTH_M[channel],
        feature_size=(pixel_pitch_um * 1e-6, pixel_pitch_um * 1e-6),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        net = get_network(cfg)
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    report = net.load_state_dict(state, strict=False)
    with contextlib.redirect_stdout(io.StringIO()):
        net.hyper_prior.hyperprior_entropy_model.build_tables()
    net.eval()
    propagator = holo_propagator(cfg.wavelength, cfg.prop_dist, cfg.feature_size)
    return net, propagator, report


def load_target_amplitude(path: str, channel: str, height: int, width: int) -> "torch.Tensor":
    """Load one colour channel of an image as a target amplitude tensor.

    The image is centre-cropped to ``width:height`` and resized (default
    256x144; full size is too heavy for the Jetson), then converted from sRGB
    to linear intensity and square-rooted to amplitude.
    """
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(path).convert("RGB")
    band = img.split()["rgb".index(channel)]
    w, h = band.size
    target_aspect = float(width) / height
    if float(w) / h > target_aspect:
        new_w = round(h * target_aspect)
        left = (w - new_w) // 2
        band = band.crop((left, 0, left + new_w, h))
    else:
        new_h = round(w / target_aspect)
        top = (h - new_h) // 2
        band = band.crop((0, top, w, top + new_h))
    # Image.BICUBIC on old Pillow (the Jetson's); Image.Resampling.BICUBIC from Pillow 9.1.
    resampling: Any = getattr(Image, "Resampling", Image)
    band = band.resize((width, height), resampling.BICUBIC)
    im = np.asarray(band, dtype=np.float64) / 255.0
    low = im <= 0.04045
    im = np.where(low, 25.0 / 323.0 * im, ((200.0 * im + 11.0) / 211.0) ** (12.0 / 5.0))
    im = np.sqrt(im)
    return torch.from_numpy(im).float().view(1, 1, height, width)


def server_encode(net: Any, target_amp: "torch.Tensor") -> Any:
    """Server side: compute the hologram and compress it to a small bitstream for the glasses."""
    import torch
    import utils.utils as dutils

    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        init_phase = net.initial_phase(target_amp)
        real, imag = dutils.polar_to_rect(target_amp, init_phase)
        target_complex = torch.stack((real, imag), -1)
        H = net.prop(
            target_complex,
            net.feature_size,
            net.wavelength,
            net.distance,
            return_H=True,
            linear_conv=net.linear_conv,
        )
        slm_field = net.prop(
            target_complex,
            net.feature_size,
            net.wavelength,
            net.distance,
            precomped_H=H,
            linear_conv=net.linear_conv,
        )
        amp, ang = dutils.rect_to_polar(slm_field[..., 0], slm_field[..., 1])
        latent_map = net.final_phase_only.encode(torch.cat((amp, ang), -3))
        return net.hyper_prior.compress_forward(latent_map, spatial_shape=target_amp.size()[2:])


def edge_reconstruct(
    net: Any, propagator: "Propagator", bitstream: Any
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Edge side (the measured job): decode the bitstream to a phase map, then simulate the light.

    Returns ``(phase, reconstruction)``.
    """
    import torch

    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        latents = net.hyper_prior.decompress_forward(bitstream, device=torch.device("cpu"))
        phase = net.final_phase_only.decode(latents)
        recon = propagator(phase)
        recon = torch.sqrt(torch.pow(recon, 2) * 0.95)
    return phase, recon


def save_png(tensor: "torch.Tensor", path: str) -> None:
    """Save a tensor as an 8-bit greyscale PNG, min-max normalised."""
    import numpy as np
    from PIL import Image

    arr = tensor.detach().cpu().squeeze().numpy().astype(np.float64)
    arr = arr - arr.min()
    if arr.max() > 0:
        arr = arr / arr.max()
    Image.fromarray((arr * 255.0).round().astype(np.uint8)).save(path)

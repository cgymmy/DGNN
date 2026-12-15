"""One-dimensional ideal-MHD state conversions and numerical fluxes.

The longitudinal magnetic field ``Bx`` is constant in 1D.  The evolved state is
``[rho, rho*u, rho*v, rho*w, energy, By, Bz]``.
"""

from __future__ import annotations

import torch


NVAR = 7


def primitive_to_conserved(primitive, bx: float, gamma: float):
    rho, u, v, w, pressure, by, bz = primitive.unbind(dim=-1)
    kinetic = 0.5 * rho * (u.square() + v.square() + w.square())
    magnetic = 0.5 * (bx * bx + by.square() + bz.square())
    energy = pressure / (gamma - 1.0) + kinetic + magnetic
    return torch.stack((rho, rho * u, rho * v, rho * w, energy, by, bz), dim=-1)


def conserved_to_primitive(conserved, bx: float, gamma: float, floor: float = 1.0e-10):
    rho = torch.clamp(conserved[..., 0], min=floor)
    u = conserved[..., 1] / rho
    v = conserved[..., 2] / rho
    w = conserved[..., 3] / rho
    by, bz = conserved[..., 5], conserved[..., 6]
    kinetic = 0.5 * rho * (u.square() + v.square() + w.square())
    magnetic = 0.5 * (bx * bx + by.square() + bz.square())
    pressure = torch.clamp((gamma - 1.0) * (conserved[..., 4] - kinetic - magnetic), min=floor)
    return torch.stack((rho, u, v, w, pressure, by, bz), dim=-1)


def physical_flux_from_primitive(primitive, bx: float, gamma: float):
    rho, u, v, w, pressure, by, bz = primitive.unbind(dim=-1)
    conserved = primitive_to_conserved(primitive, bx, gamma)
    energy = conserved[..., 4]
    magnetic_sq = bx * bx + by.square() + bz.square()
    total_pressure = pressure + 0.5 * magnetic_sq
    velocity_dot_b = u * bx + v * by + w * bz
    return torch.stack(
        (
            rho * u,
            rho * u.square() + total_pressure - bx * bx,
            rho * u * v - bx * by,
            rho * u * w - bx * bz,
            (energy + total_pressure) * u - bx * velocity_dot_b,
            u * by - v * bx,
            u * bz - w * bx,
        ),
        dim=-1,
    )


def fast_magnetosonic_speed(primitive, bx: float, gamma: float):
    rho, _, _, _, pressure, by, bz = primitive.unbind(dim=-1)
    sound_sq = gamma * pressure / rho
    alfven_sq = (bx * bx + by.square() + bz.square()) / rho
    bx_alfven_sq = bx * bx / rho
    discriminant = torch.clamp(
        (sound_sq + alfven_sq).square() - 4.0 * sound_sq * bx_alfven_sq,
        min=0.0,
    )
    return torch.sqrt(
        torch.clamp(0.5 * (sound_sq + alfven_sq + torch.sqrt(discriminant)), min=0.0)
    )


def rusanov_flux(left_primitive, right_primitive, bx: float, gamma: float):
    left_u = primitive_to_conserved(left_primitive, bx, gamma)
    right_u = primitive_to_conserved(right_primitive, bx, gamma)
    left_flux = physical_flux_from_primitive(left_primitive, bx, gamma)
    right_flux = physical_flux_from_primitive(right_primitive, bx, gamma)
    left_speed = torch.abs(left_primitive[..., 1]) + fast_magnetosonic_speed(
        left_primitive, bx, gamma
    )
    right_speed = torch.abs(right_primitive[..., 1]) + fast_magnetosonic_speed(
        right_primitive, bx, gamma
    )
    speed = torch.maximum(left_speed, right_speed)[..., None]
    return 0.5 * (left_flux + right_flux) - 0.5 * speed * (right_u - left_u)


def hll_flux(left_primitive, right_primitive, bx: float, gamma: float):
    """HLL flux used by the independent finite-volume reference solver."""
    left_u = primitive_to_conserved(left_primitive, bx, gamma)
    right_u = primitive_to_conserved(right_primitive, bx, gamma)
    left_flux = physical_flux_from_primitive(left_primitive, bx, gamma)
    right_flux = physical_flux_from_primitive(right_primitive, bx, gamma)
    left_cf = fast_magnetosonic_speed(left_primitive, bx, gamma)
    right_cf = fast_magnetosonic_speed(right_primitive, bx, gamma)
    sl = torch.minimum(left_primitive[..., 1] - left_cf, right_primitive[..., 1] - right_cf)
    sr = torch.maximum(left_primitive[..., 1] + left_cf, right_primitive[..., 1] + right_cf)
    denominator = torch.where(torch.abs(sr - sl) > 1.0e-12, sr - sl, torch.ones_like(sr))
    middle = (
        sr[..., None] * left_flux
        - sl[..., None] * right_flux
        + (sl * sr)[..., None] * (right_u - left_u)
    ) / denominator[..., None]
    return torch.where(
        (sl >= 0.0)[..., None],
        left_flux,
        torch.where((sr <= 0.0)[..., None], right_flux, middle),
    )


def brio_wu_primitive(x):
    """Canonical Brio--Wu left/right states with gamma=2 and Bx=0.75."""
    left = torch.tensor(
        [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=x.dtype, device=x.device
    )
    right = torch.tensor(
        [0.125, 0.0, 0.0, 0.0, 0.1, -1.0, 0.0], dtype=x.dtype, device=x.device
    )
    return torch.where((x < 0.5)[..., None], left, right)

"""Differentiable 1D Branched Acoustic Transmission-Line Model (TLM) & Inverse Solver.

Mirrors the Phase 1 Max-Physics CHIMERA FDTD airway and LF glottal source in PyTorch:
- Exact 3-pole Foster sqrt(omega) viscous + thermal boundary-layer losses
- Yielding soft-tissue vocal-tract walls (WALL_SOFT)
- Bilateral asymmetric piriform fossae + epiglottic vallecula side-branches
- Multi-sinus nasal tract shunt + lip/nostril radiation loads
- Subglottal trachea + asymmetric bronchial bifurcation with open-glottis coupling
- Exact CHIMERA LF glottal area pulse spectrum (1-pole return-phase corner Fa)

Usage:
  python -m pmvc.tlm --calibrate [dir]         # Verify TLM vs actual Max-Physics Rust FDTD
  python -m pmvc.tlm --fit-speaker <spk> ...   # Fit speaker static anatomy + dynamic trajectories
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pmvc_engine
import torch
from scipy.signal import resample_poly

from . import gap
from .bench import STEP, TOP
from .calibrate import make_voice
from .encoder import LEAD, ids_in
from .form import BANDS, FAINT, LOUD, SR, Clip
from .paths import ROOT, engine_is_fresh

engine_is_fresh(pmvc_engine.__file__)

# CGS physical constants matching chimera::physics
RHO: float = 1.14e-3
C_SOUND: float = 35000.0
MU: float = 1.86e-4
NU: float = MU / RHO
RHO_C2: float = RHO * C_SOUND * C_SOUND
GAMMA: float = 1.4
PRANDTL: float = 0.71
OMEGA_REF: float = 2.0 * math.pi * 700.0

# Exact Foster 3-pole sqrt(2*j*omega / omega_700) coefficients from chimera::airway::network
FOSTER_3_R0: float = 0.265659
FOSTER_3_RM: tuple[float, float, float] = (0.551227, 1.481397, 9.871933)
FOSTER_3_FM: tuple[float, float, float] = (216.03, 1749.10, 21858.99)

# Default Max-Physics FDTD header settings
MAX_PHYSICS_TOPOLOGY: dict[str, Any] = {
    "bilateralFossae": True,
    "vallecula": True,
    "nSinuses": 1,
    "subglottalBronchi": True,
}

MAX_PHYSICS_AIRWAY: dict[str, Any] = {
    "boundaryPoles": 3,
    "thermalScale": 1.0,
    "noiseDraws": 3,
    "constrictionLp": 5500.0,
    "teethLp": 9500.0,
}

MAX_PHYSICS_NOSE: dict[str, Any] = {
    "viscous": 0.80,
    "perimeter": 1.6,
    "wallRadiation": 0.20,
}

# Multiplier on base track's noise gains (with network.rs sample-rate-invariant sqrt(fs/96k) PSD)
MAX_PHYSICS_NOISE_MULT: tuple[float, float, float] = (0.55, 0.78, 0.84)

EXTRA_KEYS_BASE: tuple[str, ...] = ("openQuotient", "skew", "returnFa", "tractLen")

# 50 Hz -> 8000 Hz evaluation grid (160 points, 5 points per 250 Hz band)
FREQS_NP: np.ndarray = np.arange(50.0, 8000.1, 50.0, dtype=np.float64)
BAND_MAT_NP: np.ndarray = np.stack(
    [((FREQS_NP >= lo) & (FREQS_NP < lo + STEP)).astype(np.float64) for lo in np.arange(0.0, TOP, STEP)]
)
BAND_MAT_NP /= BAND_MAT_NP.sum(axis=1, keepdims=True)


def extra_keys(n_modes: int = 8) -> list[str]:
    """Column names for the V2 dynamic extra controls."""
    return [*EXTRA_KEYS_BASE, *(f"tractMode{k}" for k in range(n_modes))]


def _cmat_mul(
    a: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a11, a12, a21, a22 = a
    b11, b12, b21, b22 = b
    return (
        a11 * b11 + a12 * b21,
        a11 * b12 + a12 * b22,
        a21 * b11 + a22 * b21,
        a21 * b12 + a22 * b22,
    )


def foster_multiplier(omega: torch.Tensor, poles: int = 3) -> torch.Tensor:
    """Complex Foster rational approximation to sqrt(2*j*omega / omega_700), shape (1, F)."""
    if poles <= 0:
        return torch.ones_like(omega, dtype=torch.complex64)
    jw = torch.complex(torch.zeros_like(omega), omega)
    out = torch.complex(torch.full_like(omega, FOSTER_3_R0), torch.zeros_like(omega))
    for rm, fm in zip(FOSTER_3_RM, FOSTER_3_FM):
        out = out + rm * jw / (jw + 2.0 * math.pi * fm)
    return out


def body_scale(body_obj: str | dict[str, Any]) -> float:
    """Exact CHIMERA `BodyMix::body().scale` calculation."""
    if isinstance(body_obj, str):
        return 0.90 if body_obj == "female" else (0.74 if body_obj == "child" else 1.0)
    if "scale" in body_obj:
        return float(body_obj["scale"])
    f = float(body_obj.get("female", 0.0))
    c = float(body_obj.get("child", 0.0))
    return (1.0 - c) * (1.0 - 0.10 * f) + c * 0.74


def chimera_lf_spectrum(
    f0: torch.Tensor,
    oq: torch.Tensor,
    skew: torch.Tensor,
    fa: torch.Tensor,
    freqs: torch.Tensor,
    *,
    skew_boost: float = 0.06,
    effort: float = 0.5,
) -> torch.Tensor:
    """Exact analytical continuous-time Fourier magnitude |U_g(f)| of CHIMERA's LF glottal pulse, shape (T, F).

    Matches `ParametricGlottis::next` in `GlottisPulseMode::Lf`:
      - rise [0, tau1]: 0.5 * (1 - cos(pi * phi / tau1))
      - fall [tau1, tau1+tau2]: cos(0.5 * pi * (phi - tau1) / tau2)
      - passed through exact 1-pole return-phase filter 1 / (1 + j * f / Fa)
      - plus Hann-windowed sub-fundamental skirt below f0 (periodic signal has no harmonics < f0)
    Closed-form via `torch.sinc`: zero singularities, zero aliasing at any f0, O(T*F) memory.
    """
    oq_eff = (oq - 0.18 * (effort - 0.5)).clamp(0.25, 0.98)[:, None]  # (T, 1)
    sk_eff = (skew + skew_boost).clamp(0.30, 0.93)[:, None]  # (T, 1)
    tau1 = oq_eff * sk_eff  # (T, 1)
    tau2 = oq_eff * (1.0 - sk_eff)  # (T, 1)

    nu = freqs[None, :] / f0[:, None].clamp(min=40.0)  # (T, F)
    x1 = nu * tau1
    x2 = nu * tau2

    # Rise integral: 0.5 * tau1 * exp(-j*pi*x1) * [sinc(x1) - 0.5j*sinc(x1-0.5) + 0.5j*sinc(x1+0.5)]
    r_re = torch.sinc(x1)
    r_im = 0.5 * (torch.sinc(x1 + 0.5) - torch.sinc(x1 - 0.5))
    ph1 = -math.pi * x1
    e1 = torch.complex(torch.cos(ph1), torch.sin(ph1))
    i_rise = (0.5 * tau1) * e1 * torch.complex(r_re, r_im)

    # Fall integral: 0.5 * tau2 * exp(-j*pi*(2*x1 + x2)) * [exp(+j*pi/4)*sinc(x2-0.25) + exp(-j*pi/4)*sinc(x2+0.25)]
    s_m = torch.sinc(x2 - 0.25)
    s_p = torch.sinc(x2 + 0.25)
    c4 = math.sqrt(0.5)
    f_re = c4 * (s_m + s_p)
    f_im = c4 * (s_m - s_p)
    ph2 = -math.pi * (2.0 * x1 + x2)
    e2 = torch.complex(torch.cos(ph2), torch.sin(ph2))
    i_fall = (0.5 * tau2) * e2 * torch.complex(f_re, f_im)

    mag_pulse = (i_rise + i_fall).abs().clamp(min=1e-12)

    # Exact 2-pole critically-damped return-phase filter |(1 / (1 + j*f/(1.55377*fa)))^2| (-3 dB at fa, -12 dB/oct above)
    ra = 1.0 / (1.0 + (freqs[None, :] / (1.553773974 * fa[:, None].clamp(min=150.0))) ** 2)

    # Sub-fundamental attenuation below f0 (25 ms Hann window skirt + DC blocker: no harmonics < f0)
    sub_u = (freqs[None, :] / (0.95 * f0[:, None].clamp(min=40.0))).clamp(max=1.0)
    sub_hp = 0.025 + 0.975 * (sub_u ** 6)
    return mag_pulse * ra * sub_hp


def _pool_areas(x: torch.Tensor, n_out: int) -> torch.Tensor:
    """Average-pool section areas along the last dimension to `n_out` sections."""
    if x.shape[-1] == n_out:
        return x
    return torch.nn.functional.adaptive_avg_pool1d(x[:, None, :], n_out)[:, 0, :]


def smoothstep(lo: float, hi: float, x: torch.Tensor) -> torch.Tensor:
    u = ((x - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def apply_tract_modifiers(
    ph_areas: torch.Tensor,
    or_areas: torch.Tensor,
    *,
    scale: float,
    area_profile: torch.Tensor | None = None,
    tract_modes: torch.Tensor | None = None,
    mode_gate_lo: float = 0.15,
    mode_gate_hi: float = 0.50,
    mode_clamp: float = 1.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply speaker `area_profile` and closure-gated `tract_modes` matching `HumanAirway::commit`."""
    n_ph = ph_areas.shape[1]
    n_or = or_areas.shape[1]
    n_tot = n_ph + n_or
    areas = torch.cat([ph_areas, or_areas], dim=1)  # (T, n_tot)
    device, dtype = areas.device, areas.dtype

    if area_profile is not None and area_profile.numel() > 0:
        m = area_profile.numel()
        if m == 1:
            gain = torch.exp(area_profile[0]).expand(n_tot)
        else:
            u = (torch.arange(n_tot, device=device, dtype=dtype) + 0.5) / float(n_tot) * float(m - 1)
            j = u.long().clamp(max=m - 2)
            frac = u - j.to(dtype)
            logs = area_profile[j] + (area_profile[j + 1] - area_profile[j]) * frac
            gain = torch.exp(logs.clamp(-3.0, 3.0))
        areas = areas * gain[None, :]

    if tract_modes is not None and tract_modes.shape[-1] > 0:
        k_modes = tract_modes.shape[-1]
        u = (torch.arange(n_tot, device=device, dtype=dtype) + 0.5) / float(n_tot)
        ks = torch.arange(k_modes, device=device, dtype=dtype)
        basis = torch.cos(math.pi * ks[:, None] * u[None, :])  # (K, n_tot)
        delta = (tract_modes @ basis).clamp(-mode_clamp, mode_clamp)  # (T, n_tot)
        k2 = scale * scale
        lo = mode_gate_lo * k2
        hi = mode_gate_hi * k2
        gate = smoothstep(lo, hi, areas)
        gain = torch.exp(gate * delta)
        # Mirror HumanAirway::commit floor: tract_modes never narrows an open section into the teeth-hiss zone (< hi)
        scaled = areas * gain
        floored = torch.maximum(scaled, torch.minimum(areas, torch.full_like(areas, hi)))
        areas = torch.where(gain < 1.0, floored, scaled)

    return areas[:, :n_ph], areas[:, n_ph:]


def tlm_transfer_mag(
    ph_areas: torch.Tensor,
    or_areas: torch.Tensor,
    ph_len: torch.Tensor,
    or_len: torch.Tensor,
    *,
    scale: float,
    freqs: torch.Tensor,
    boundary_poles: int = 3,
    thermal_scale: float = 1.0,
    visc_scale: float = 1.0,
    fossa_l: tuple[torch.Tensor, torch.Tensor] | None = None,  # (len_cm_adult, area_cm2_adult)
    fossa_r: tuple[torch.Tensor, torch.Tensor] | None = None,
    vallecula: tuple[torch.Tensor, torch.Tensor] | None = None,
    velum_port: torch.Tensor | None = None,  # (T,) cm^2 (actual body-scaled area)
    nasal_visc: float = 0.85,
    nasal_perim: float = 1.6,
    nasal_wall_r: float = 1800.0,
    glottis_y: torch.Tensor | None = None,  # (T, 1) effective open-glottis conductance
    subglottal_bronchi: bool = True,
    n_ph_tlm: int = 18,
    n_or_tlm: int = 18,
) -> torch.Tensor:
    """Compute radiated pressure transfer magnitude |j*omega * U_rad / U_glot|, shape (T, F).

    All tube/wall/branch equations mirror Phase 1 Max-Physics CHIMERA `AirwayNetwork`.
    """
    device = ph_areas.device
    dtype = ph_areas.dtype
    ph = _pool_areas(ph_areas, n_ph_tlm)
    oral = _pool_areas(or_areas, n_or_tlm)
    areas = torch.cat([ph, oral], dim=1)  # (T, N)
    T, N = areas.shape
    F = freqs.shape[0]
    w = (2.0 * math.pi) * freqs[None, :]  # (1, F)

    dx_ph = ph_len[:, None] / float(n_ph_tlm)
    dx_or = or_len[:, None] / float(n_or_tlm)
    dx_vec = torch.cat([dx_ph.expand(T, n_ph_tlm), dx_or.expand(T, n_or_tlm)], dim=1)  # (T, N)

    perim_f = torch.cat(
        [
            torch.full((n_ph_tlm,), 1.25, device=device, dtype=dtype),
            torch.full((n_or_tlm,), 1.50, device=device, dtype=dtype),
        ]
    )[None, :]
    S = perim_f * (2.0 * math.sqrt(math.pi)) * torch.sqrt(areas.clamp(min=0.02))  # (T, N)

    # Viscous & thermal boundary layer factors (exact Foster matching network.rs)
    visc_ref = math.sqrt(RHO * MU * OMEGA_REF / 2.0) * visc_scale
    foster = foster_multiplier(w, boundary_poles)  # (1, F) complex
    # Z_visc_unit(w) = visc_ref * foster(w) (per unit perimeter / A^2)
    z_visc_unit = visc_ref * foster  # (1, F) complex
    if boundary_poles > 0 and thermal_scale > 0.0:
        therm_ref = thermal_scale * (GAMMA - 1.0) / RHO_C2 * math.sqrt(NU * OMEGA_REF / (2.0 * PRANDTL))
        y_therm_unit = therm_ref * foster  # (1, F) complex
    else:
        y_therm_unit = torch.zeros_like(foster)

    # Yielding WALL_SOFT: mass=1.5, resistance=1600, stiffness=3e5
    z_wall = torch.complex(torch.full_like(w, 1600.0), w * 1.5 - 3.0e5 / w)
    y_wall_unit = 1.0 / z_wall

    # Side-branch shunt admittances
    shunts: dict[int, torch.Tensor] = {}

    def _closed_branch(length_adult: torch.Tensor, area_adult: torch.Tensor, perim: float) -> torch.Tensor:
        len_cm = length_adult * scale
        a_b = (area_adult * scale * scale).clamp(min=0.04)
        s_b = perim * (2.0 * math.sqrt(math.pi)) * torch.sqrt(a_b)
        z_s = z_visc_unit * (s_b / (a_b * a_b)) + torch.complex(torch.zeros_like(w), w * RHO / a_b)
        y_p = y_therm_unit * s_b + torch.complex(torch.zeros_like(w), w * a_b / RHO_C2) + s_b * y_wall_unit
        gam = torch.sqrt(z_s * y_p)
        zc = torch.sqrt(z_s / y_p)
        return torch.tanh(gam * len_cm) / zc

    fossa_idx = min(n_ph_tlm - 1, round((2.6 / 8.8) * n_ph_tlm))
    val_idx = min(n_ph_tlm - 1, round((3.3 / 8.8) * n_ph_tlm))
    velum_idx = n_ph_tlm - 1

    if fossa_l is not None:
        yb = _closed_branch(fossa_l[0], fossa_l[1], 1.3)
        shunts[fossa_idx] = shunts[fossa_idx] + yb if fossa_idx in shunts else yb
    if fossa_r is not None:
        yb = _closed_branch(fossa_r[0], fossa_r[1], 1.3)
        shunts[fossa_idx] = shunts[fossa_idx] + yb if fossa_idx in shunts else yb
    if vallecula is not None:
        yb = _closed_branch(vallecula[0], vallecula[1], 1.5)
        shunts[val_idx] = shunts[val_idx] + yb if val_idx in shunts else yb

    # Nasal branch shunt (velum -> lossy nasal tube with sinus cavities -> nostril radiation)
    if velum_port is not None and float(velum_port.max().item()) > 1e-4:
        k2 = scale * scale
        a_n = 2.0 * k2
        s_n = nasal_perim * 2.0 * math.sqrt(math.pi * a_n)
        z_wall_n = torch.complex(torch.full_like(w, nasal_wall_r), w * 1.0 - 1.0e6 / w)
        z_s_n = z_visc_unit * (nasal_visc * s_n / (a_n * a_n)) + torch.complex(torch.zeros_like(w), w * RHO / a_n)
        y_p_n = y_therm_unit * s_n + torch.complex(torch.zeros_like(w), w * a_n / RHO_C2) + s_n / z_wall_n
        gam_n = torch.sqrt(z_s_n * y_p_n)
        zc_n = torch.sqrt(z_s_n / y_p_n)
        a_nos = 1.0 * k2
        lr_n = (8.0 * RHO) / (3.0 * math.pi * math.sqrt(math.pi * a_nos))
        rr_n = (128.0 * RHO * C_SOUND) / (9.0 * math.pi * math.pi * a_nos)
        z_rad_n = 1.0 / torch.complex(torch.full_like(w, 1.0 / rr_n), -1.0 / (w * lr_n))
        na_len = 11.4 * scale
        ch, sh = torch.cosh(gam_n * na_len), torch.sinh(gam_n * na_len)
        z_nasal = zc_n * (z_rad_n * ch + zc_n * sh) / (zc_n * ch + z_rad_n * sh)
        av = velum_port[:, None].clamp(min=1e-4)
        z_vel = z_visc_unit * (2.0 * math.sqrt(math.pi) * scale / (av * torch.sqrt(av))) + torch.complex(
            torch.zeros_like(w), w * RHO * scale / av
        )
        gate = (velum_port[:, None] / (velum_port[:, None] + 0.02 * k2)).clamp(0.0, 1.0)
        y_nasal = gate / (z_vel + z_nasal)
        shunts[velum_idx] = shunts[velum_idx] + y_nasal if velum_idx in shunts else y_nasal

    # Vectorized ABCD cascade over all N sections + parallel binary-tree reduction (6 steps vs N=36!)
    a_all = areas.clamp(min=0.03)[:, :, None]  # (T, N, 1)
    s_all = S[:, :, None]  # (T, N, 1)
    dx_all = dx_vec[:, :, None]  # (T, N, 1)
    w3 = w[:, None, :]  # (1, 1, F)
    zv3 = z_visc_unit[:, None, :]  # (1, 1, F)
    yt3 = y_therm_unit[:, None, :]  # (1, 1, F)
    yw3 = y_wall_unit[:, None, :]  # (1, 1, F)

    zs = zv3 * (s_all / (a_all * a_all)) + torch.complex(torch.zeros_like(a_all * w3), w3 * RHO / a_all)
    yp = yt3 * s_all + torch.complex(torch.zeros_like(a_all * w3), w3 * a_all / RHO_C2) + s_all * yw3
    gam = torch.sqrt(zs * yp)
    zc = torch.sqrt(zs / yp)
    gd = gam * dx_all
    ch = torch.cosh(gd)
    sh = torch.sinh(gd)
    m11, m12, m21, m22 = ch, zc * sh, sh / zc, ch  # each (T, N, F)

    # Right-multiply shunt admittance matrices [[1, 0], [yb, 1]] at branch nodes:
    # [[a, b], [c, d]] @ [[1, 0], [y, 1]] = [[a + b*y, b], [c + d*y, d]]
    if shunts:
        m11 = m11.clone()
        m21 = m21.clone()
        for idx_s, yb in shunts.items():
            yb_e = yb.expand(T, F)
            m11[:, idx_s, :] = m11[:, idx_s, :] + m12[:, idx_s, :] * yb_e
            m21[:, idx_s, :] = m21[:, idx_s, :] + m22[:, idx_s, :] * yb_e

    # Parallel associative reduction across N (exact same product M_0 @ M_1 @ ... @ M_{N-1})
    while m11.shape[1] > 1:
        n_cur = m11.shape[1]
        even = n_cur - (n_cur % 2)
        a11, a12, a21, a22 = m11[:, 0:even:2], m12[:, 0:even:2], m21[:, 0:even:2], m22[:, 0:even:2]
        b11, b12, b21, b22 = m11[:, 1:even:2], m12[:, 1:even:2], m21[:, 1:even:2], m22[:, 1:even:2]
        p11 = a11 * b11 + a12 * b21
        p12 = a11 * b12 + a12 * b22
        p21 = a21 * b11 + a22 * b21
        p22 = a21 * b12 + a22 * b22
        if n_cur % 2 == 1:
            m11 = torch.cat([p11, m11[:, -1:]], dim=1)
            m12 = torch.cat([p12, m12[:, -1:]], dim=1)
            m21 = torch.cat([p21, m21[:, -1:]], dim=1)
            m22 = torch.cat([p22, m22[:, -1:]], dim=1)
        else:
            m11, m12, m21, m22 = p11, p12, p21, p22

    A, B, C, D = m11[:, 0], m12[:, 0], m21[:, 0], m22[:, 0]

    # Lip radiation load
    a_lip = areas[:, -1:].clamp(min=0.05)
    lr = (8.0 * RHO) / (3.0 * math.pi * torch.sqrt(math.pi * a_lip))
    rr = (128.0 * RHO * C_SOUND) / (9.0 * math.pi * math.pi * a_lip)
    z_rad = 1.0 / torch.complex((1.0 / rr).expand(T, F), -1.0 / (w * lr))

    denom = C * z_rad + D

    # Finite open-glottis + subglottal admittance
    if glottis_y is not None:
        k2 = scale * scale
        a_tr = 2.5 * k2
        s_tr = 2.0 * math.sqrt(math.pi * a_tr)
        z_wall_tr = torch.complex(torch.full_like(w, 1000.0), w * 0.6 - 1.0e6 / w)
        z_s_tr = z_visc_unit * (s_tr / (a_tr * a_tr)) + torch.complex(torch.zeros_like(w), w * RHO / a_tr)
        y_p_tr = y_therm_unit * s_tr + torch.complex(torch.zeros_like(w), w * a_tr / RHO_C2) + s_tr / z_wall_tr
        gam_tr = torch.sqrt(z_s_tr * y_p_tr)
        zc_tr = torch.sqrt(z_s_tr / y_p_tr)
        if subglottal_bronchi:
            # Parallel asymmetric bronchi (5.5 cm × 1.2 cm², 6.5 cm × 1.4 cm²) terminated in 0.7*rho*c/A
            y_br_tot = torch.zeros_like(w, dtype=torch.complex64)
            for blen, barea in ((5.5 * scale, 1.2 * k2), (6.5 * scale, 1.4 * k2)):
                sb = 2.0 * math.sqrt(math.pi * barea)
                zsb = z_visc_unit * (1.8 * sb / (barea * barea)) + torch.complex(torch.zeros_like(w), w * RHO / barea)
                ypb = y_therm_unit * sb + torch.complex(torch.zeros_like(w), w * barea / RHO_C2) + sb / z_wall_tr
                gamb = torch.sqrt(zsb * ypb)
                zcb = torch.sqrt(zsb / ypb)
                zterm = torch.complex(torch.full_like(w, 0.7 * RHO * C_SOUND / barea), torch.zeros_like(w))
                cb, shb = torch.cosh(gamb * blen), torch.sinh(gamb * blen)
                zb = zcb * (zterm * cb + zcb * shb) / (zcb * cb + zterm * shb)
                y_br_tot = y_br_tot + 1.0 / zb
            z_lung = 1.0 / y_br_tot
        else:
            z_lung = torch.complex(torch.full_like(w, 0.5 * RHO * C_SOUND / a_tr), torch.zeros_like(w))
        ch_t, sh_t = torch.cosh(gam_tr * (12.0 * scale)), torch.sinh(gam_tr * (12.0 * scale))
        z_sub = zc_tr * (z_lung * ch_t + zc_tr * sh_t) / (zc_tr * ch_t + z_lung * sh_t)
        # Glottis series resistance + inertance (0.3*k cm)
        z_g = 1.0 / glottis_y.clamp(min=1e-6)
        y_back = 1.0 / (z_g + z_sub)
        denom = denom + y_back * (A * z_rad + B)

    return w / denom.abs().clamp(min=1e-12)


def forward_bands_db(
    ph_areas: torch.Tensor,
    or_areas: torch.Tensor,
    ph_len: torch.Tensor,
    or_len: torch.Tensor,
    f0: torch.Tensor,
    oq: torch.Tensor,
    skew: torch.Tensor,
    fa: torch.Tensor,
    *,
    scale: float,
    freqs: torch.Tensor,
    band_mat: torch.Tensor,
    pool_mode: str = "power",
    glottis_g: torch.Tensor | None = None,
    skew_boost: float = 0.06,
    effort: float = 0.5,
    **tlm_kwargs: Any,
) -> torch.Tensor:
    """Predict 32-band true envelope in dB, shape (T, 32)."""
    h_mag = tlm_transfer_mag(
        ph_areas,
        or_areas,
        ph_len,
        or_len,
        scale=scale,
        freqs=freqs,
        glottis_y=glottis_g,
        **tlm_kwargs,
    )
    s_mag = chimera_lf_spectrum(f0, oq, skew, fa, freqs, skew_boost=skew_boost, effort=effort)
    tot_mag = h_mag * s_mag  # (T, F)
    if pool_mode == "power":
        band_pow = (tot_mag * tot_mag) @ band_mat.T
        return 10.0 * torch.log10(band_pow.clamp(min=1e-24))
    tot_db = 20.0 * torch.log10(tot_mag.clamp(min=1e-12))
    return tot_db @ band_mat.T


def envelope_losses(pred_b: torch.Tensor, target_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(heard_rms, plain_rms)` matching `pmvc.form.heard_error` and `pmvc.bench`."""
    lack = target_b - pred_b
    w = 10.0 ** (LOUD * (target_b - target_b.max(dim=1, keepdim=True).values) / 20.0) + FAINT
    w = w / w.sum(dim=1, keepdim=True)
    d_h = lack - (w * lack).sum(dim=1, keepdim=True)
    heard = torch.sqrt((w * d_h * d_h).sum(dim=1).mean() + 1e-8)

    d_p = lack - lack.mean(dim=1, keepdim=True)
    plain = torch.sqrt((d_p * d_p).mean() + 1e-8)
    return heard, plain


@dataclass
class TraceClip:
    """Base track + real vowel envelope + post-dynamics FDTD area trace at vowel frames."""

    uid: str
    meta: dict[str, Any]
    track: dict[str, Any]
    pitch: float
    real_env: np.ndarray  # (Tv, 32)
    vowel_frames_100hz: np.ndarray  # (Tv,) indices into 100 Hz track
    n_frames_100hz: int
    ph_areas: np.ndarray  # (Tv, n_ph)
    or_areas: np.ndarray  # (Tv, n_or)
    ph_len: np.ndarray  # (Tv,)
    or_len: np.ndarray  # (Tv,)
    velum: np.ndarray  # (Tv,)
    f0: np.ndarray  # (Tv,)
    scale: float
    fdtd_env: np.ndarray  # (Tv, 32) baseline Max-Physics FDTD envelope


@dataclass
class SpeakerAnatomy:
    """Purely physical speaker static anatomy vector (zero room/mic parameters)."""

    area_profile: list[float]  # 10 knots along glottis->lips, log-area ratio
    fossa_l: tuple[float, float]  # (length_cm_adult, area_cm2_adult)
    fossa_r: tuple[float, float]
    vallecula: tuple[float, float]
    tract_len_base: float
    oq_base: float
    skew_base: float
    fa_base: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "areaProfile": [round(float(x), 4) for x in self.area_profile],
            "fossaL": [round(float(self.fossa_l[0]), 4), round(float(self.fossa_l[1]), 4)],
            "fossaR": [round(float(self.fossa_r[0]), 4), round(float(self.fossa_r[1]), 4)],
            "vallecula": [round(float(self.vallecula[0]), 4), round(float(self.vallecula[1]), 4)],
            "tractLenBase": round(float(self.tract_len_base), 4),
            "oqBase": round(float(self.oq_base), 4),
            "skewBase": round(float(self.skew_base), 4),
            "faBase": round(float(self.fa_base), 1),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SpeakerAnatomy:
        return cls(
            area_profile=[float(x) for x in d["areaProfile"]],
            fossa_l=(float(d["fossaL"][0]), float(d["fossaL"][1])),
            fossa_r=(float(d["fossaR"][0]), float(d["fossaR"][1])),
            vallecula=(float(d["vallecula"][0]), float(d["vallecula"][1])),
            tract_len_base=float(d["tractLenBase"]),
            oq_base=float(d["oqBase"]),
            skew_base=float(d["skewBase"]),
            fa_base=float(d["faBase"]),
        )

    @classmethod
    def default_for_sex(cls, sex: str) -> SpeakerAnatomy:
        if sex == "F":
            return cls(
                area_profile=[0.0] * 10,
                fossa_l=(1.50, 0.14),
                fossa_r=(1.40, 0.20),
                vallecula=(0.75, 0.25),
                tract_len_base=1.0,
                oq_base=0.85,
                skew_base=0.56,
                fa_base=1450.0,
            )
        return cls(
            area_profile=[0.0] * 10,
            fossa_l=(1.65, 0.22),
            fossa_r=(1.55, 0.28),
            vallecula=(0.80, 0.30),
            tract_len_base=1.0,
            oq_base=0.62,
            skew_base=0.65,
            fa_base=2200.0,
        )


def prepare_max_physics_track(
    base_track: dict[str, Any],
    *,
    oversample: int = 4,
    oq: float | None = None,
    skew: float | None = None,
    return_fa: float = 2200.0,
    fossa_l: tuple[float, float] = (1.65, 0.22),
    fossa_r: tuple[float, float] = (1.55, 0.28),
    vallecula: tuple[float, float] = (0.80, 0.50),
    area_profile: list[float] | None = None,
    tract_len_scale: float | None = None,
    nose_patch: dict[str, Any] | None = None,
    airway_patch: dict[str, Any] | None = None,
    noise_mult: tuple[float, float, float] | None = None,
    anatomy: SpeakerAnatomy | None = None,
) -> dict[str, Any]:
    """Create a Max-Physics track dict from a V1 base track dict (deep copy of headers)."""
    if noise_mult is None:
        noise_mult = MAX_PHYSICS_NOISE_MULT
    if anatomy is not None:
        fossa_l = anatomy.fossa_l
        fossa_r = anatomy.fossa_r
        vallecula = anatomy.vallecula
        area_profile = anatomy.area_profile
        tract_len_scale = anatomy.tract_len_base
        if oq is None:
            oq = anatomy.oq_base
        if skew is None:
            skew = anatomy.skew_base
        return_fa = anatomy.fa_base

    t = {k: v for k, v in base_track.items() if k != "frames"}
    t["oversample"] = oversample
    t["topology"] = dict(MAX_PHYSICS_TOPOLOGY)
    gl = dict(base_track.get("glottis", {}))
    gl["pulseMode"] = "lf"
    gl["returnFa"] = float(return_fa)
    gl["drift"] = 0.0
    if oq is not None:
        gl["openQuotient"] = float(oq)
    if skew is not None:
        gl["skew"] = float(skew)
    t["glottis"] = gl
    aw = dict(base_track.get("airway", {}))
    aw.update(MAX_PHYSICS_AIRWAY)
    if airway_patch:
        aw.update(airway_patch)
    t["airway"] = aw
    ns = dict(base_track.get("nose", {}))
    ns.update(MAX_PHYSICS_NOSE)
    if nose_patch:
        ns.update(nose_patch)
    t["nose"] = ns
    fm = dict(base_track.get("form", {}))
    fm.update(
        {
            "fossaLength": float(fossa_l[0]),
            "fossaArea": float(fossa_l[1]),
            "fossaRightLength": float(fossa_r[0]),
            "fossaRightArea": float(fossa_r[1]),
            "valleculaLength": float(vallecula[0]),
            "valleculaArea": float(vallecula[1]),
        }
    )
    if area_profile is not None:
        fm["profile"] = [float(x) for x in area_profile]
    if tract_len_scale is not None:
        fm["tractLenScale"] = float(tract_len_scale)
    t["form"] = fm
    if noise_mult is not None:
        bn = list(base_track.get("noise", [1.0, 1.0, 1.0]))
        t["noise"] = [float(bn[i] * noise_mult[i]) for i in range(3)]
    t["frames"] = base_track["frames"]
    return t


def trace_clip(
    d: Path,
    uid: str,
    meta: dict[str, Any],
    pitch: float,
    aligned: dict[str, Any],
    *,
    variant: str = "encv2",
    oversample: int = 4,
    oq: float = 0.65,
    skew: float = 0.65,
    return_fa: float = 2200.0,
) -> TraceClip:
    """Render a clip with Max-Physics baseline (no tract_modes) and capture exact vowel-frame areas."""
    clip = Clip(d, variant, meta, pitch, aligned)
    base_track = json.loads((d / variant / f"{uid}.tracks.json").read_text())
    mp_track = prepare_max_physics_track(base_track, oversample=oversample, oq=oq, skew=skew, return_fa=return_fa)
    frames = np.asarray(mp_track["frames"], dtype=np.float64)
    rate = int(mp_track["rate"])
    hop = pmvc_engine.SAMPLE_RATE // rate
    v = make_voice(mp_track, None)
    v.set_track(frames, 0)
    n_f = len(frames)
    wav, ph_all, or_all, pl_all, ol_all, vel_all, f0_all, _ = v.render_trace(n_f, hop)

    # Extract true envelope of the actual FDTD render on the exact same vowel frames as `clip.real`
    y = resample_poly(np.asarray(wav, dtype=np.float64), 1, pmvc_engine.SAMPLE_RATE // SR)[round(LEAD * SR) :]
    y = np.pad(y, (0, max(0, len(clip.x) - len(y))))[: len(clip.x)]
    lag = gap.lag(clip.x, y)
    y = np.roll(y, -lag)
    fdtd_env = clip.envelope(y)

    # Map STFT frame indices (on clip.x's clock) to 100 Hz trace indices (accounting for LEAD and lag)
    t_sec = clip.frames * (gap.HOP / SR) + LEAD + lag / SR
    idx = np.clip(np.round(t_sec * rate).astype(int), 0, n_f - 1)

    scale = body_scale(mp_track["body"])

    return TraceClip(
        uid=uid,
        meta=meta,
        track=mp_track,
        pitch=pitch,
        real_env=clip.real,
        vowel_frames_100hz=idx,
        n_frames_100hz=n_f,
        ph_areas=ph_all[idx],
        or_areas=or_all[idx],
        ph_len=pl_all[idx],
        or_len=ol_all[idx],
        velum=vel_all[idx],
        f0=np.where(f0_all[idx] > 50.0, f0_all[idx], pitch),
        scale=scale,
        fdtd_env=fdtd_env,
    )


def calibrate(d: Path, speakers: tuple[str, ...] = ("jvs093", "jvs100")) -> None:
    """Measure exact dB agreement between `pmvc.tlm` and real Max-Physics Rust FDTD audio."""
    aligned = json.loads((d / "aligned.json").read_text())
    every = [json.loads((d / "meta" / f"{i}.json").read_text()) for i in ids_in(d, "test")]
    freqs = torch.tensor(FREQS_NP, dtype=torch.float32)
    band_mat = torch.tensor(BAND_MAT_NP, dtype=torch.float32)

    print("=== TLM vs Max-Physics Rust FDTD Calibration ===")
    for spk in speakers:
        mine = [m for m in every if m["speaker"] == spk and m["id"] in aligned][:2]
        pitch = float(np.median([m["f0Median"] for m in mine]))
        for fa_test in (1200.0, 2200.0, 4000.0):
            traces = [trace_clip(d, m["id"], m, pitch, aligned, oq=0.65, skew=0.65, return_fa=fa_test) for m in mine]
            ph = torch.tensor(np.concatenate([t.ph_areas for t in traces]), dtype=torch.float32)
            oral = torch.tensor(np.concatenate([t.or_areas for t in traces]), dtype=torch.float32)
            pl = torch.tensor(np.concatenate([t.ph_len for t in traces]), dtype=torch.float32)
            ol = torch.tensor(np.concatenate([t.or_len for t in traces]), dtype=torch.float32)
            vel = torch.tensor(np.concatenate([t.velum for t in traces]), dtype=torch.float32)
            f0 = torch.tensor(np.concatenate([t.f0 for t in traces]), dtype=torch.float32)
            fdtd = torch.tensor(np.concatenate([t.fdtd_env for t in traces]), dtype=torch.float32)
            scale = traces[0].scale
            T = ph.shape[0]
            oq = torch.full((T,), 0.65)
            sk = torch.full((T,), 0.65)
            fa = torch.full((T,), fa_test)

            for pool_mode in ("power", "db"):
                for g_cond in (0.0, 0.015, 0.03):
                    g_t = torch.full((T, 1), g_cond) if g_cond > 0.0 else None
                    pred = forward_bands_db(
                        ph,
                        oral,
                        pl,
                        ol,
                        f0,
                        oq,
                        sk,
                        fa,
                        scale=scale,
                        freqs=freqs,
                        band_mat=band_mat,
                        pool_mode=pool_mode,
                        glottis_g=g_t,
                        fossa_l=(torch.tensor(1.65), torch.tensor(0.22)),
                        fossa_r=(torch.tensor(1.55), torch.tensor(0.28)),
                        vallecula=(torch.tensor(0.80), torch.tensor(0.50)),
                        velum_port=vel,
                        subglottal_bronchi=True,
                    )
                    h_err, p_err = envelope_losses(pred, fdtd)
                    diff = (fdtd - pred) - (fdtd - pred).mean(dim=1, keepdim=True)
                    bands = diff.mean(dim=0).numpy()
                    b_lo = float(bands[:4].mean())
                    b_mid = float(bands[4:16].mean())
                    b_hi = float(bands[16:].mean())
                    if pool_mode == "power" or g_cond == 0.015:
                        print(
                            f"  {spk} ({mine[0]['sex']}) Fa={fa_test:4.0f} pool={pool_mode:5s} Yg={g_cond:.3f} | "
                            f"TLM-vs-FDTD heard={h_err.item():.2f} dB  plain={p_err.item():.2f} dB | "
                            f"bias <1k:{b_lo:+.1f} 1-4k:{b_mid:+.1f} 4-8k:{b_hi:+.1f}"
                        )


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _atanh(x: float) -> float:
    x = min(max(x, -0.999), 0.999)
    return 0.5 * math.log((1.0 + x) / (1.0 - x))


def _upsample_knots(knots: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Linearly interpolate `(K, D)` knot table to `(n_frames, D)`."""
    x = knots.T.unsqueeze(0)  # (1, D, K)
    y = torch.nn.functional.interpolate(x, size=n_frames, mode="linear", align_corners=True)
    return y[0].T  # (n_frames, D)


def build_dynamic_track(
    base_track: dict[str, Any],
    anatomy: SpeakerAnatomy,
    *,
    oq_100: np.ndarray | None = None,
    skew_100: np.ndarray | None = None,
    fa_100: np.ndarray | None = None,
    len_100: np.ndarray | None = None,
    modes_100: np.ndarray | None = None,  # (N, K)
    oversample: int = 4,
) -> dict[str, Any]:
    """Assemble a complete Max-Physics track dict (with optional dynamic extra columns)."""
    tr = prepare_max_physics_track(base_track, oversample=oversample, anatomy=anatomy)
    if oq_100 is None:
        return tr
    assert skew_100 is not None and fa_100 is not None and len_100 is not None and modes_100 is not None
    n_modes = modes_100.shape[1]
    base_frames = np.asarray(base_track["frames"], dtype=np.float64)
    extra = np.column_stack([oq_100, skew_100, fa_100, len_100, modes_100])
    tr["keys"] = [*base_track["keys"], *extra_keys(n_modes)]
    tr["frames"] = np.round(np.hstack([base_frames, extra]), 5).tolist()
    return tr


def eval_fdtd_track(
    clip: Clip,
    track: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Render `track` through actual Rust FDTD and return `(wav48, fdtd_env, heard_db, plain_db)`."""
    frames = np.asarray(track["frames"], dtype=np.float64)
    rate = int(track["rate"])
    hop = pmvc_engine.SAMPLE_RATE // rate
    v = make_voice(track, None)
    v.set_track(frames, 0)
    wav = np.asarray(v.render((len(frames) - 1) * hop), dtype=np.float32)

    y = resample_poly(wav.astype(np.float64), 1, pmvc_engine.SAMPLE_RATE // SR)[round(LEAD * SR) :]
    y = np.pad(y, (0, max(0, len(clip.x) - len(y))))[: len(clip.x)]
    lag = gap.lag(clip.x, y)
    y = np.roll(y, -lag)
    env = clip.envelope(y)

    real_t = torch.tensor(clip.real, dtype=torch.float32)
    env_t = torch.tensor(env, dtype=torch.float32)
    h, p = envelope_losses(env_t, real_t)
    return wav, env, float(h.item()), float(p.item())


def _smooth_delta(delta: torch.Tensor, n_dct: int = 8) -> torch.Tensor:
    """Smooth FDTD-TLM residual across both time (3-frame) and frequency (first `n_dct` cosines).

    Low-order spectral projection prevents 1-band formant-shift dipoles from oscillating in Space Mapping.
    """
    x = delta
    if x.shape[0] >= 3:
        k = torch.tensor([0.25, 0.50, 0.25], device=x.device, dtype=x.dtype).view(1, 1, 3)
        xp = torch.nn.functional.pad(x.T.unsqueeze(1), (1, 1), mode="replicate")
        x = torch.nn.functional.conv1d(xp, k)[:, 0, :].T
    # Project onto orthonormal low-frequency cosine basis across the 32 bands
    nb = x.shape[1]
    u = (torch.arange(nb, device=x.device, dtype=x.dtype) + 0.5) / float(nb)
    ks = torch.arange(n_dct, device=x.device, dtype=x.dtype)
    basis = torch.cos(math.pi * ks[:, None] * u[None, :])  # (n_dct, nb)
    basis = basis / torch.linalg.norm(basis, dim=1, keepdim=True)
    return (x @ basis.T) @ basis


def _decode_anatomy(raw: dict[str, torch.Tensor]) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    ap = 0.55 * torch.tanh(raw["ap"])
    fl = (1.15 + 1.15 * torch.sigmoid(raw["fl_l"]), 0.06 + 0.84 * torch.sigmoid(raw["fl_a"]))
    fr = (1.15 + 1.15 * torch.sigmoid(raw["fr_l"]), 0.06 + 0.84 * torch.sigmoid(raw["fr_a"]))
    vl = (0.55 + 0.75 * torch.sigmoid(raw["vl_l"]), 0.08 + 0.82 * torch.sigmoid(raw["vl_a"]))
    tlen = 0.88 + 0.24 * torch.sigmoid(raw["tlen"])
    oq_b = 0.40 + 0.50 * torch.sigmoid(raw["oq"])
    sk_b = 0.44 + 0.36 * torch.sigmoid(raw["sk"])
    fa_b = torch.exp(math.log(500.0) + (math.log(4500.0) - math.log(500.0)) * torch.sigmoid(raw["fa"]))
    return ap, fl, fr, vl, tlen, oq_b, sk_b, fa_b


def _anatomy_to_raw(a: SpeakerAnatomy, device: torch.device) -> dict[str, torch.Tensor]:
    def p(val: float) -> torch.Tensor:
        return torch.tensor(val, device=device, dtype=torch.float32, requires_grad=True)

    ap_t = torch.tensor([_atanh(x / 0.55) for x in a.area_profile], device=device, dtype=torch.float32, requires_grad=True)
    return {
        "ap": ap_t,
        "fl_l": p(_logit((a.fossa_l[0] - 1.15) / 1.15)),
        "fl_a": p(_logit((a.fossa_l[1] - 0.06) / 0.84)),
        "fr_l": p(_logit((a.fossa_r[0] - 1.15) / 1.15)),
        "fr_a": p(_logit((a.fossa_r[1] - 0.06) / 0.84)),
        "vl_l": p(_logit((a.vallecula[0] - 0.55) / 0.75)),
        "vl_a": p(_logit((a.vallecula[1] - 0.08) / 0.82)),
        "tlen": p(_logit((a.tract_len_base - 0.88) / 0.24)),
        "oq": p(_logit((a.oq_base - 0.40) / 0.50)),
        "sk": p(_logit((a.skew_base - 0.44) / 0.36)),
        "fa": p(_logit((math.log(max(a.fa_base, 510.0)) - math.log(500.0)) / (math.log(4500.0) - math.log(500.0)))),
    }


def _extract_anatomy(raw: dict[str, torch.Tensor]) -> SpeakerAnatomy:
    with torch.no_grad():
        ap, fl, fr, vl, tlen, oq_b, sk_b, fa_b = _decode_anatomy(raw)
        return SpeakerAnatomy(
            area_profile=ap.detach().cpu().tolist(),
            fossa_l=(float(fl[0].item()), float(fl[1].item())),
            fossa_r=(float(fr[0].item()), float(fr[1].item())),
            vallecula=(float(vl[0].item()), float(vl[1].item())),
            tract_len_base=float(tlen.item()),
            oq_base=float(oq_b.item()),
            skew_base=float(sk_b.item()),
            fa_base=float(fa_b.item()),
        )


def _track_effort(track: dict[str, Any]) -> float:
    p = float(track.get("source", {}).get("pressure", 8.0))
    return min(max((abs(p) - 3.0) / 10.0, 0.0), 1.0)


def make_vowel_mask(aligned_entry: dict[str, Any], n100: int) -> np.ndarray:
    """Smooth [0, 1] vowel-interior mask on the 100 Hz track clock (0 on consonants & transitions)."""
    vowels = set("aiueo")
    raw: list[float] = []
    for ph, nf in zip(aligned_entry["p"], aligned_entry["frames"]):
        if ph in vowels and nf >= 5:
            raw.extend([0.0, 0.0] + [1.0] * (nf - 4) + [0.0, 0.0])
        else:
            raw.extend([0.0] * nf)
    mask = np.zeros(n100, dtype=np.float32)
    length = min(n100, len(raw))
    mask[:length] = raw[:length]
    k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    return np.convolve(mask, k, mode="same")


def _decode_dyn_split(
    knots_glott: torch.Tensor,  # (Kg, 4): slow syllable-rate knots for oq, skew, fa, tractLen
    knots_modes: torch.Tensor,  # (Km, n_modes): smooth 60 ms knots for tractMode0..M-1
    n_frames: int,
    tlen_base: torch.Tensor,
    oq_base: torch.Tensor,
    sk_base: torch.Tensor,
    fa_base: torch.Tensor,
    *,
    vowel_mask: torch.Tensor | None = None,
    mode_scale: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map slow glottal/length knots + vowel-masked smooth tract-mode knots to 100 Hz trajectories."""
    ug = _upsample_knots(knots_glott, n_frames)
    um = _upsample_knots(knots_modes, n_frames)
    oq = (oq_base + 0.16 * torch.tanh(ug[:, 0])).clamp(0.35, 0.94)
    sk = (sk_base + 0.14 * torch.tanh(ug[:, 1])).clamp(0.40, 0.85)
    fa = (fa_base * torch.exp(0.90 * torch.tanh(ug[:, 2]))).clamp(450.0, 5500.0)
    tlen = (tlen_base * (1.0 + 0.04 * torch.tanh(ug[:, 3]))).clamp(0.88, 1.14)
    modes = mode_scale * torch.tanh(um)
    if vowel_mask is not None:
        modes = modes * vowel_mask[:, None]
    return oq, sk, fa, tlen, modes


def fit_speaker_anatomy(
    d: Path,
    metas: list[dict[str, Any]],
    pitch: float,
    aligned: dict[str, Any],
    *,
    variant: str = "encv2",
    n_modes: int = 12,
    knot_step_glott: int = 12,
    knot_step_modes: int = 6,
    mode_clamp: float = 1.35,
    sm_rounds: int = 2,
    steps_per_round: int = 160,
    oversample: int = 4,
    yg_val: float = 0.008,
    device_str: str = "cpu",
) -> SpeakerAnatomy:
    """Jointly fit speaker-static physical anatomy across `metas` via Space-Mapping TLM→FDTD."""
    device = torch.device(device_str)
    sex = metas[0]["sex"]
    init = SpeakerAnatomy.default_for_sex(sex)

    traces = [
        trace_clip(d, m["id"], m, pitch, aligned, variant=variant, oversample=oversample, oq=init.oq_base, skew=init.skew_base, return_fa=init.fa_base)
        for m in metas
    ]
    clips = [Clip(d, variant, m, pitch, aligned) for m in metas]
    base_tracks = [json.loads((d / variant / f"{m['id']}.tracks.json").read_text()) for m in metas]

    freqs = torch.tensor(FREQS_NP, device=device, dtype=torch.float32)
    bmat = torch.tensor(BAND_MAT_NP, device=device, dtype=torch.float32)
    scale = traces[0].scale

    t_data = [
        {
            "ph": torch.tensor(tr.ph_areas, device=device, dtype=torch.float32),
            "or": torch.tensor(tr.or_areas, device=device, dtype=torch.float32),
            "pl": torch.tensor(tr.ph_len, device=device, dtype=torch.float32),
            "ol": torch.tensor(tr.or_len, device=device, dtype=torch.float32),
            "vel": torch.tensor(tr.velum, device=device, dtype=torch.float32),
            "f0": torch.tensor(tr.f0, device=device, dtype=torch.float32),
            "real": torch.tensor(tr.real_env, device=device, dtype=torch.float32),
            "vidx": torch.tensor(tr.vowel_frames_100hz, device=device, dtype=torch.long),
            "n100": tr.n_frames_100hz,
            "effort": _track_effort(btr),
        }
        for tr, btr in zip(traces, base_tracks)
    ]

    raw_anat = _anatomy_to_raw(init, device)
    kg_list = [
        torch.zeros((max(2, math.ceil(td["n100"] / knot_step_glott) + 1), 4), device=device, dtype=torch.float32, requires_grad=True)
        for td in t_data
    ]
    km_list = [
        torch.zeros((max(2, math.ceil(td["n100"] / knot_step_modes) + 1), n_modes), device=device, dtype=torch.float32, requires_grad=True)
        for td in t_data
    ]
    deltas = [torch.zeros_like(td["real"]) for td in t_data]

    best_anat = init
    best_score = 1e9

    for r in range(sm_rounds):
        lr = 0.045 if r == 0 else 0.025
        opt = torch.optim.Adam([*raw_anat.values(), *kg_list, *km_list], lr=lr)
        anat_anchor = {k: v.detach().clone() for k, v in raw_anat.items()}
        kg_anchor = [k.detach().clone() for k in kg_list]
        km_anchor = [k.detach().clone() for k in km_list]
        n_steps = steps_per_round if r == 0 else max(90, steps_per_round // 2)

        for _ in range(n_steps):
            opt.zero_grad()
            ap, fl, fr, vl, tlen_b, oq_b, sk_b, fa_b = _decode_anatomy(raw_anat)
            loss_tot = torch.tensor(0.0, device=device)
            for td, kg, km, delta in zip(t_data, kg_list, km_list, deltas):
                oq, sk, fa, tlen, modes = _decode_dyn_split(kg, km, td["n100"], tlen_b, oq_b, sk_b, fa_b)
                vi = td["vidx"]
                ph_m, or_m = apply_tract_modifiers(
                    td["ph"], td["or"], scale=scale, area_profile=ap, tract_modes=modes[vi], mode_clamp=mode_clamp
                )
                g_t = torch.full((vi.shape[0], 1), yg_val, device=device) if yg_val > 0 else None
                pred = forward_bands_db(
                    ph_m, or_m, td["pl"] * tlen[vi], td["ol"] * tlen[vi], td["f0"], oq[vi], sk[vi], fa[vi],
                    scale=scale, freqs=freqs, band_mat=bmat, glottis_g=g_t, effort=td["effort"],
                    fossa_l=fl, fossa_r=fr, vallecula=vl, velum_port=td["vel"], subglottal_bronchi=True,
                )
                h_l, p_l = envelope_losses(pred + delta, td["real"])
                reg_dyn = 0.08 * (km ** 2).mean() + 0.08 * (kg ** 2).mean()
                reg_sm = 0.22 * ((km[1:] - km[:-1]) ** 2).mean() + 0.40 * ((kg[1:] - kg[:-1]) ** 2).mean()
                loss_tot = loss_tot + (0.70 * h_l + 0.30 * p_l + reg_dyn + reg_sm) / len(t_data)

            reg_ap = 0.18 * ((ap[1:] - ap[:-1]) ** 2).mean() + 0.05 * (ap ** 2).mean()
            reg_gl = 0.6 * (oq_b - init.oq_base) ** 2 + 0.08 * (torch.log(fa_b / init.fa_base)) ** 2
            loss_tot = loss_tot + reg_ap + reg_gl
            if r > 0:
                tr_pen = sum(((raw_anat[k] - anat_anchor[k]) ** 2).mean() for k in raw_anat) * 0.10
                tr_pen = tr_pen + (sum(((k - ka) ** 2).mean() for k, ka in zip(kg_list, kg_anchor)) + sum(((k - ka) ** 2).mean() for k, ka in zip(km_list, km_anchor))) * 0.12 / len(kg_list)
                loss_tot = loss_tot + tr_pen
            loss_tot.backward()
            opt.step()

        cand_anat = _extract_anatomy(raw_anat)
        fdtd_scores: list[float] = []
        with torch.no_grad():
            ap, fl, fr, vl, tlen_b, oq_b, sk_b, fa_b = _decode_anatomy(raw_anat)
            for idx_c, (td, kg, km, clip, btr) in enumerate(zip(t_data, kg_list, km_list, clips, base_tracks)):
                oq, sk, fa, tlen, modes = _decode_dyn_split(kg, km, td["n100"], tlen_b, oq_b, sk_b, fa_b)
                vi = td["vidx"]
                ph_m, or_m = apply_tract_modifiers(td["ph"], td["or"], scale=scale, area_profile=ap, tract_modes=modes[vi], mode_clamp=mode_clamp)
                g_t = torch.full((vi.shape[0], 1), yg_val, device=device) if yg_val > 0 else None
                pred_tlm = forward_bands_db(
                    ph_m, or_m, td["pl"] * tlen[vi], td["ol"] * tlen[vi], td["f0"], oq[vi], sk[vi], fa[vi],
                    scale=scale, freqs=freqs, band_mat=bmat, glottis_g=g_t, effort=td["effort"],
                    fossa_l=fl, fossa_r=fr, vallecula=vl, velum_port=td["vel"], subglottal_bronchi=True,
                )
                tr_dyn = build_dynamic_track(
                    btr, cand_anat,
                    oq_100=oq.cpu().numpy(), skew_100=sk.cpu().numpy(), fa_100=fa.cpu().numpy(),
                    len_100=tlen.cpu().numpy(), modes_100=modes.cpu().numpy(), oversample=oversample,
                )
                tr_dyn["airway"]["modeClamp"] = mode_clamp
                _, env_fdtd, h_f, p_f = eval_fdtd_track(clip, tr_dyn)
                fdtd_scores.append(0.70 * h_f + 0.30 * p_f)
                env_t = torch.tensor(env_fdtd, device=device, dtype=torch.float32)
                raw_d = _smooth_delta(env_t - pred_tlm, n_dct=10)
                raw_d = raw_d - raw_d.mean(dim=1, keepdim=True)
                deltas[idx_c] = (0.70 * raw_d) if r == 0 else (0.50 * raw_d + 0.50 * deltas[idx_c])

        mean_s = float(np.mean(fdtd_scores))
        if mean_s < best_score:
            best_score = mean_s
            best_anat = cand_anat
    return best_anat


def fit_clip_dynamic(
    d: Path,
    meta: dict[str, Any],
    pitch: float,
    aligned: dict[str, Any],
    anatomy: SpeakerAnatomy,
    *,
    variant: str = "encv2",
    n_modes: int = 12,
    knot_step_glott: int = 12,
    knot_step_modes: int = 6,
    mode_clamp: float = 0.70,
    low_mode_reg: float = 4.0,
    sm_rounds: int = 3,
    steps_per_round: int = 170,
    oversample: int = 4,
    yg_val: float = 0.008,
    device_str: str = "cpu",
) -> tuple[dict[str, Any], np.ndarray, dict[str, float]]:
    """Optimize slow glottis (120 ms) + vowel-masked F1/F2-protected tract modes (60 ms) with FROZEN `anatomy`.

    Returns `(best_track, best_wav48, metrics)` verified through actual 192 kHz Rust FDTD!
    """
    device = torch.device(device_str)
    uid = meta["id"]
    clip = Clip(d, variant, meta, pitch, aligned)
    base_track = json.loads((d / variant / f"{uid}.tracks.json").read_text())
    effort = _track_effort(base_track)
    tr = trace_clip(
        d, uid, meta, pitch, aligned, variant=variant, oversample=oversample,
        oq=anatomy.oq_base, skew=anatomy.skew_base, return_fa=anatomy.fa_base,
    )
    vmask = torch.tensor(make_vowel_mask(aligned[uid], tr.n_frames_100hz), device=device, dtype=torch.float32)

    freqs = torch.tensor(FREQS_NP, device=device, dtype=torch.float32)
    bmat = torch.tensor(BAND_MAT_NP, device=device, dtype=torch.float32)
    ph = torch.tensor(tr.ph_areas, device=device, dtype=torch.float32)
    oral = torch.tensor(tr.or_areas, device=device, dtype=torch.float32)
    pl = torch.tensor(tr.ph_len, device=device, dtype=torch.float32)
    ol = torch.tensor(tr.or_len, device=device, dtype=torch.float32)
    vel = torch.tensor(tr.velum, device=device, dtype=torch.float32)
    f0 = torch.tensor(tr.f0, device=device, dtype=torch.float32)
    real = torch.tensor(tr.real_env, device=device, dtype=torch.float32)
    vi = torch.tensor(tr.vowel_frames_100hz, device=device, dtype=torch.long)
    n100 = tr.n_frames_100hz
    scale = tr.scale

    ap = torch.tensor(anatomy.area_profile, device=device, dtype=torch.float32)
    fl = (torch.tensor(anatomy.fossa_l[0], device=device), torch.tensor(anatomy.fossa_l[1], device=device))
    fr = (torch.tensor(anatomy.fossa_r[0], device=device), torch.tensor(anatomy.fossa_r[1], device=device))
    vl = (torch.tensor(anatomy.vallecula[0], device=device), torch.tensor(anatomy.vallecula[1], device=device))
    tlen_b = torch.tensor(anatomy.tract_len_base, device=device, dtype=torch.float32)
    oq_b = torch.tensor(anatomy.oq_base, device=device, dtype=torch.float32)
    sk_b = torch.tensor(anatomy.skew_base, device=device, dtype=torch.float32)
    fa_b = torch.tensor(anatomy.fa_base, device=device, dtype=torch.float32)
    g_t = torch.full((vi.shape[0], 1), yg_val, device=device) if yg_val > 0 else None
    # Protect low spatial modes (m=0..2 -> F1/F2 vowel identity) while allowing m=3..11 (F3-F5 timbre)
    mw_list = [low_mode_reg if m < 3 else (1.5 if m == 3 else 1.0) for m in range(n_modes)]
    mode_w = torch.tensor(mw_list, device=device, dtype=torch.float32)

    static_track = build_dynamic_track(base_track, anatomy, oversample=oversample)
    best_wav, _, h_st, p_st = eval_fdtd_track(clip, static_track)
    best_track = static_track
    best_h, best_p = h_st, p_st
    best_obj = 0.70 * h_st + 0.30 * p_st

    kg = torch.zeros((max(2, math.ceil(n100 / knot_step_glott) + 1), 4), device=device, dtype=torch.float32, requires_grad=True)
    km = torch.zeros((max(2, math.ceil(n100 / knot_step_modes) + 1), n_modes), device=device, dtype=torch.float32, requires_grad=True)
    delta = torch.zeros_like(real)

    for r in range(sm_rounds):
        lr = 0.05 if r == 0 else (0.025 if r == 1 else 0.020)
        opt = torch.optim.Adam([kg, km], lr=lr)
        kg_anc, km_anc = kg.detach().clone(), km.detach().clone()
        n_steps = steps_per_round if r == 0 else max(90, steps_per_round // 2)

        for _ in range(n_steps):
            opt.zero_grad()
            oq, sk, fa, tlen, modes = _decode_dyn_split(kg, km, n100, tlen_b, oq_b, sk_b, fa_b, vowel_mask=vmask)
            ph_m, or_m = apply_tract_modifiers(ph, oral, scale=scale, area_profile=ap, tract_modes=modes[vi], mode_clamp=mode_clamp)
            pred = forward_bands_db(
                ph_m, or_m, pl * tlen[vi], ol * tlen[vi], f0, oq[vi], sk[vi], fa[vi],
                scale=scale, freqs=freqs, band_mat=bmat, glottis_g=g_t, effort=effort,
                fossa_l=fl, fossa_r=fr, vallecula=vl, velum_port=vel, subglottal_bronchi=True,
            )
            h_l, p_l = envelope_losses(pred + delta, real)
            reg_mag = 0.04 * ((km ** 2) * mode_w[None, :]).mean() + 0.04 * (kg ** 2).mean()
            reg_sm = 0.18 * ((km[1:] - km[:-1]) ** 2).mean() + 0.35 * ((kg[1:] - kg[:-1]) ** 2).mean()
            loss = 0.70 * h_l + 0.30 * p_l + reg_mag + reg_sm
            if r > 0:
                loss = loss + 0.10 * (((kg - kg_anc) ** 2).mean() + ((km - km_anc) ** 2).mean())
            loss.backward()
            opt.step()

        with torch.no_grad():
            oq, sk, fa, tlen, modes = _decode_dyn_split(kg, km, n100, tlen_b, oq_b, sk_b, fa_b, vowel_mask=vmask)
            ph_m, or_m = apply_tract_modifiers(ph, oral, scale=scale, area_profile=ap, tract_modes=modes[vi], mode_clamp=mode_clamp)
            pred_tlm = forward_bands_db(
                ph_m, or_m, pl * tlen[vi], ol * tlen[vi], f0, oq[vi], sk[vi], fa[vi],
                scale=scale, freqs=freqs, band_mat=bmat, glottis_g=g_t, effort=effort,
                fossa_l=fl, fossa_r=fr, vallecula=vl, velum_port=vel, subglottal_bronchi=True,
            )
            cand_track = build_dynamic_track(
                base_track, anatomy,
                oq_100=oq.cpu().numpy(), skew_100=sk.cpu().numpy(), fa_100=fa.cpu().numpy(),
                len_100=tlen.cpu().numpy(), modes_100=modes.cpu().numpy(), oversample=oversample,
            )
            cand_track["airway"]["modeClamp"] = mode_clamp
            wav_c, env_c, h_c, p_c = eval_fdtd_track(clip, cand_track)
            obj_c = 0.70 * h_c + 0.30 * p_c
            if obj_c < best_obj:
                best_obj, best_h, best_p = obj_c, h_c, p_c
                best_track, best_wav = cand_track, wav_c

            env_t = torch.tensor(env_c, device=device, dtype=torch.float32)
            raw_d = _smooth_delta(env_t - pred_tlm, n_dct=10)
            raw_d = raw_d - raw_d.mean(dim=1, keepdim=True)
            delta = (0.70 * raw_d) if r == 0 else (0.50 * raw_d + 0.50 * delta)

    return best_track, best_wav, {"static_heard": h_st, "static_plain": p_st, "heard": best_h, "plain": best_p}


def run_phase2_gate(
    d: Path,
    *,
    speakers: list[str] | None = None,
    n_fit: int = 4,
    n_eval: int = 3,
    static_variant: str = "mp_stat",
    full_variant: str = "mp_full",
    sm_rounds_fit: int = 2,
    sm_rounds_eval: int = 3,
    steps: int = 170,
    device_str: str = "cpu",
    from_anatomy: Path | None = None,
    out_meta: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 2 Time-Domain FDTD Verification Gate across test speakers (strict unseen eval split)."""
    import soundfile as sf

    aligned = json.loads((d / "aligned.json").read_text())
    every = [json.loads((d / "meta" / f"{i}.json").read_text()) for i in ids_in(d, "test")]
    all_spks = sorted({m["speaker"] for m in every if m["id"] in aligned})
    target_spks = speakers or all_spks
    priority_cards = {"jvs093_099", "jvs095_098", "jvs097_080", "jvs100_090"}
    loaded_anats = json.loads(from_anatomy.read_text())["speakers"] if from_anatomy and from_anatomy.exists() else {}

    stat_dir = d / static_variant
    full_dir = d / full_variant
    stat_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"speakers": {}, "clips": []}
    for spk in target_spks:
        mine = [m for m in every if m["speaker"] == spk and m["id"] in aligned]
        pitch = float(np.median([m["f0Median"] for m in mine]))
        sex = mine[0]["sex"]
        cards_here = [m for m in mine if m["id"] in priority_cards]
        others = [m for m in mine if m["id"] not in priority_cards]
        eval_ms = (cards_here + others[-n_eval:])[:n_eval]
        eval_ids = {m["id"] for m in eval_ms}
        fit_ms = [m for m in mine if m["id"] not in eval_ids][:n_fit]

        if spk in loaded_anats:
            anat = SpeakerAnatomy.from_dict(loaded_anats[spk]["anatomy"])
            print(f"\n[{spk} ({sex})] loaded frozen anatomy from {from_anatomy}", flush=True)
        else:
            print(f"\n[{spk} ({sex})] fitting anatomy on {len(fit_ms)} clips {[m['id'] for m in fit_ms]} ...", flush=True)
            anat = fit_speaker_anatomy(
                d, fit_ms, pitch, aligned,
                sm_rounds=sm_rounds_fit, steps_per_round=steps, device_str=device_str,
            )
            print(f"  anatomy: {anat.to_dict()}", flush=True)
        summary["speakers"][spk] = {"sex": sex, "fitIds": [m["id"] for m in fit_ms], "evalIds": [m["id"] for m in eval_ms], "anatomy": anat.to_dict()}

        for m in eval_ms:
            uid = m["id"]
            clip = Clip(d, "encv2", m, pitch, aligned)
            base_tr = json.loads((d / "encv2" / f"{uid}.tracks.json").read_text())
            _, _, h_v1, p_v1 = eval_fdtd_track(clip, base_tr)

            # 1) Static anatomy Max-Physics variant
            tr_st = build_dynamic_track(base_tr, anat, oversample=4)
            wav_st, _, h_st, p_st = eval_fdtd_track(clip, tr_st)
            sf.write(str(stat_dir / f"{uid}.wav"), wav_st, pmvc_engine.SAMPLE_RATE, subtype="PCM_16")
            (stat_dir / f"{uid}.tracks.json").write_text(json.dumps(tr_st))

            # 2) Full dynamic Max-Physics variant (frozen speaker anatomy)
            tr_fl, wav_fl, res = fit_clip_dynamic(
                d, m, pitch, aligned, anat,
                sm_rounds=sm_rounds_eval, steps_per_round=steps, device_str=device_str,
            )
            sf.write(str(full_dir / f"{uid}.wav"), wav_fl, pmvc_engine.SAMPLE_RATE, subtype="PCM_16")
            (full_dir / f"{uid}.tracks.json").write_text(json.dumps(tr_fl))
            row = {
                "id": uid,
                "speaker": spk,
                "sex": sex,
                "v1_heard": round(h_v1, 2),
                "v1_plain": round(p_v1, 2),
                "stat_heard": round(h_st, 2),
                "stat_plain": round(p_st, 2),
                "full_heard": round(res["heard"], 2),
                "full_plain": round(res["plain"], 2),
            }
            summary["clips"].append(row)
            print(
                f"  UNSEEN {uid}: V1({h_v1:.2f}/{p_v1:.2f}) -> {static_variant}({h_st:.2f}/{p_st:.2f}) -> {full_variant}({res['heard']:.2f}/{res['plain']:.2f})",
                flush=True,
            )

    for sex in ("F", "M"):
        rs = [r for r in summary["clips"] if r["sex"] == sex]
        if rs:
            print(
                f"\nMEAN {sex} ({len(rs)} unseen clips): "
                f"V1({np.mean([r['v1_heard'] for r in rs]):.2f}/{np.mean([r['v1_plain'] for r in rs]):.2f}) -> "
                f"{static_variant}({np.mean([r['stat_heard'] for r in rs]):.2f}/{np.mean([r['stat_plain'] for r in rs]):.2f}) -> "
                f"{full_variant}({np.mean([r['full_heard'] for r in rs]):.2f}/{np.mean([r['full_plain'] for r in rs]):.2f})",
                flush=True,
            )
    if out_meta is not None:
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        out_meta.write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path, nargs="?", default=ROOT / "out" / "jvs")
    ap.add_argument("--calibrate", action="store_true", help="verify TLM vs actual Max-Physics FDTD audio")
    ap.add_argument("--phase2", action="store_true", help="run Phase 2 Time-Domain FDTD Verification Gate")
    ap.add_argument("--speakers", type=str, default="", help="comma-separated speaker IDs (default: all test speakers)")
    ap.add_argument("--fit", type=int, default=4, help="fit clips per speaker")
    ap.add_argument("--eval", type=int, default=3, help="unseen eval clips per speaker")
    ap.add_argument("--steps", type=int, default=170, help="Adam steps in round 0")
    ap.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0 = default)")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--from-anatomy", type=Path, default=None, help="reuse frozen speaker anatomies from a previous phase2 JSON")
    ap.add_argument("--out", type=Path, default=None, help="JSON summary output path")
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    if a.calibrate:
        calibrate(a.dir)
    elif a.phase2:
        spks = [s for s in a.speakers.split(",") if s] or None
        out_p = a.out or (a.dir / "v2_probe" / "phase2_gate.json")
        run_phase2_gate(a.dir, speakers=spks, n_fit=a.fit, n_eval=a.eval, steps=a.steps, device_str=a.device, from_anatomy=a.from_anatomy, out_meta=out_p)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

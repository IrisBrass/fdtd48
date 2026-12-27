#!/usr/bin/env python3
"""
build_scenes.py — Scene generator & ORTF / AmbiX B-Format decoder for fdtd48.cu.

Builds binary .fdtd48 voxel + frequency-dependent material scenes and decodes
the 12-channel raw32 output of fdtd48.cu into studio-grade 24-bit 48 kHz WAVs:
  - <slug>-48k-ortf.wav   (2-ch Stereo ORTF cardioid pair, 17 cm / 110 deg)
  - <slug>-48k-ambix.wav  (4-ch First-Order Ambisonics AmbiX ACN/SN3D: W, Y, Z, X)
  - <slug>-48k-metrics.json (Octave-band RT60, EDT, C50/C80, direct arrival check)

Iris — Dec 2026 (MIT License)
"""

import argparse
import json
import math
import pathlib
import struct
import numpy as np
import soundfile as sf
from scipy import signal

C_SOUND = 343.0  # m/s at 20 C


def alpha_to_beta(alpha: float) -> float:
    a = max(1e-5, min(0.9999, float(alpha)))
    R = math.sqrt(1.0 - a)
    return (1.0 - R) / (1.0 + R)


# Physically grounded frequency-dependent boundary materials:
# (name, alpha_lo_125Hz, alpha_hi_8kHz, crossover_fc_hz)
MATERIALS = [
    ("water",     0.004, 0.014, 4200.0),  # 1: still glassy water surface
    ("concrete",  0.015, 0.075, 2200.0),  # 2: raw poured concrete
    ("limestone", 0.012, 0.065, 2400.0),  # 3: carved dense limestone
    ("brick",     0.040, 0.190, 1400.0),  # 4: unglazed porous masonry brick
    ("brass",     0.008, 0.032, 3600.0),  # 5: hammered heavy sheet brass / bronze
    ("steel",     0.010, 0.040, 3200.0),  # 6: thick riveted ship-hull steel
    ("oak",       0.080, 0.160, 1800.0),  # 7: heavy dark oak planks / door
    ("iron",      0.020, 0.090, 2000.0),  # 8: textured wrought iron grates/ledges
    ("open_exit",   0.650, 0.900, 1200.0),  # 9: damp open stairwell / escape hatch / open sky
    ("absorber",    0.350, 0.850, 900.0),   # 10: heavy felt / acoustic trap
    ("ice",         0.005, 0.024, 4500.0),  # 11: dense blue glacial ice
    ("packed_snow", 0.180, 0.720, 950.0),   # 12: deep wind-packed snow floor
]

MAT_ID = {name: i + 1 for i, (name, *_) in enumerate(MATERIALS)}


def make_excitation(n_steps: int, fc_ratio: float = 0.27) -> np.ndarray:
    """Zero-DC causal Kaiser-windowed sinc excitation cleanly below IWB dispersion limit."""
    M = 48  # 97-tap clean lowpass pulse
    n = np.arange(-M, M + 1, dtype=np.float64)
    h = 2.0 * fc_ratio * np.sinc(2.0 * fc_ratio * n) * np.kaiser(2 * M + 1, 9.0)
    h -= h.mean()
    h /= np.max(np.abs(h))
    src = np.zeros(n_steps, dtype=np.float32)
    src[: len(h)] = h.astype(np.float32)
    return src


def to_idx(pt_m, dx):
    xm, ym, zm = pt_m
    return (int(round(zm / dx + 0.5)), int(round(ym / dx + 0.5)), int(round(xm / dx + 0.5)))


def assert_clear_air(vox: np.ndarray, idx, label: str):
    z, y, x = idx
    for dz, dy, dx_ in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        if vox[z + dz, y + dy, x + dx_] != 0:
            raise ValueError(f"{label} at {idx} touches solid voxel at offset {(dz, dy, dx_)}!")


def make_ortf_mics(src_m, mic_center_m):
    half_sep = 0.085  # 17 cm ORTF capsule spacing
    dx_v = src_m[0] - mic_center_m[0]
    dy_v = src_m[1] - mic_center_m[1]
    base_ang = math.atan2(dy_v, dx_v)
    perp_x, perp_y = -math.sin(base_ang), math.cos(base_ang)
    mic_L = (mic_center_m[0] + half_sep * perp_x, mic_center_m[1] + half_sep * perp_y, mic_center_m[2])
    mic_R = (mic_center_m[0] - half_sep * perp_x, mic_center_m[1] - half_sep * perp_y, mic_center_m[2])
    splay = math.radians(55.0)
    aim_L = (0.0, math.sin(base_ang + splay), math.cos(base_ang + splay))
    aim_R = (0.0, math.sin(base_ang - splay), math.cos(base_ang - splay))
    return mic_L, mic_R, aim_L, aim_R


def build_shoebox_verify(dx: float):
    """Small 3.2m x 2.6m x 2.2m limestone/brick calibration box for fast unit-test & RT60 check."""
    Lx, Ly, Lz = 3.2, 2.6, 2.2
    nx, ny, nz = int(round(Lx / dx)) + 2, int(round(Ly / dx)) + 2, int(round(Lz / dx)) + 2
    vox = np.full((nz, ny, nx), MAT_ID["limestone"], dtype=np.uint8)
    vox[1:-1, 1:-1, 1:-1] = 0
    vox[0, :, :] = MAT_ID["concrete"]
    vox[:, 0, :] = MAT_ID["brick"]
    src_m = (0.85, 0.95, 1.05)
    mic_c = (2.35, 1.65, 1.20)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "Calibration Shoebox", "dims_m": [Lx, Ly, Lz]}


def build_flooded_cistern(dx: float):
    """Chamber 1: The Flooded Cistern (7.4m x 4.6m x 3.9m barrel vault over still water)."""
    Lx, Ly, Lz = 7.4, 4.6, 3.9
    nx, ny, nz = int(round(Lx / dx)) + 2, int(round(Ly / dx)) + 2, int(round(Lz / dx)) + 2
    z = (np.arange(nz) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    x = (np.arange(nx) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    vox = np.full((nz, ny, nx), MAT_ID["concrete"], dtype=np.uint8)
    y_norm = (Y - Ly / 2.0) / (Ly / 2.0 - 0.05)
    vault_h = 2.0 + 1.8 * np.sqrt(np.clip(1.0 - y_norm ** 2, 0.0, 1.0))
    air = (X > 0.05) & (X < Lx - 0.05) & (Y > 0.05) & (Y < Ly - 0.05) & (Z > 0.05) & (Z < vault_h)
    vox[air] = 0

    # Brick side buttresses & alcove lining
    b1 = (X > 2.4) & (X < 2.85) & (Y < 0.85) & (Z < 2.4)
    b2 = (X > 4.6) & (X < 5.05) & (Y < 0.85) & (Z < 2.4)
    vox[b1 | b2] = MAT_ID["brick"]
    vox[(X >= 2.6) & (X <= 4.9) & (Y <= 0.12) & (Z <= 2.4) & (vox != 0)] = MAT_ID["brick"]

    # Four asymmetric concrete piers standing in the water
    for px, py, pr in ((2.15, 1.45, 0.30), (3.55, 3.25, 0.32), (4.85, 1.65, 0.28), (5.75, 3.15, 0.30)):
        vox[((X - px) ** 2 + (Y - py) ** 2) <= pr ** 2] = MAT_ID["concrete"]

    # Glassy water floor + damp stairwell exit
    vox[Z <= 0.06] = MAT_ID["water"]
    stair = (X >= Lx - 0.08) & (Y >= 1.2) & (Y <= 2.7) & (Z >= 0.08) & (Z <= 2.2)
    vox[stair & (vox != 0)] = MAT_ID["open_exit"]

    # Enforce solid outer 1-voxel shell
    vox[0, :, :] = np.where(vox[0, :, :] == 0, MAT_ID["water"], vox[0, :, :])
    vox[-1, :, :] = MAT_ID["concrete"]
    vox[:, 0, :] = np.where(vox[:, 0, :] == 0, MAT_ID["concrete"], vox[:, 0, :])
    vox[:, -1, :] = MAT_ID["concrete"]
    vox[:, :, 0] = MAT_ID["concrete"]
    vox[:, :, -1] = np.where(vox[:, :, -1] == 0, MAT_ID["concrete"], vox[:, :, -1])

    src_m = (1.35, 2.05, 1.55)
    mic_c = (5.35, 2.35, 1.65)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "The Flooded Cistern", "dims_m": [Lx, Ly, Lz]}


def build_spiral_stairwell(dx: float):
    """Chamber 2: Stone Spiral Stairwell (3.8m diameter x 7.2m tall limestone helix around a central newel)."""
    Lx, Ly, Lz = 4.0, 4.0, 7.2
    nx, ny, nz = int(round(Lx / dx)) + 2, int(round(Ly / dx)) + 2, int(round(Lz / dx)) + 2
    z = (np.arange(nz) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    x = (np.arange(nx) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    cx, cy = Lx / 2.0, Ly / 2.0
    R_out, R_in = 1.85, 0.38
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    vox = np.full((nz, ny, nx), MAT_ID["limestone"], dtype=np.uint8)
    shaft = (r2 < R_out ** 2) & (r2 > R_in ** 2) & (Z > 0.08) & (Z < Lz - 0.08)
    vox[shaft] = 0

    # Solid helical stone stair treads (1.8 full turns over 7.0 m height -> pitch = 3.88 m/turn)
    theta = np.arctan2(Y - cy, X - cx)  # [-pi, pi]
    pitch = 3.80
    # Distance to helical surface z = (theta / 2pi + k) * pitch
    phase = (Z / pitch - (theta + math.pi) / (2.0 * math.pi)) % 1.0
    tread = (phase < 0.075) & (r2 <= (R_out - 0.02) ** 2) & (r2 >= R_in ** 2) & (Z > 0.35) & (Z < Lz - 0.45)
    vox[tread] = MAT_ID["limestone"]

    # Recessed wooden landing door near top
    door = (X >= cx + R_out - 0.12) & (np.abs(Y - cy) <= 0.45) & (Z >= 5.0) & (Z <= 6.8)
    vox[door & (vox != 0)] = MAT_ID["oak"]

    vox[0, :, :] = MAT_ID["limestone"]
    vox[-1, :, :] = MAT_ID["limestone"]
    vox[:, 0, :] = MAT_ID["limestone"]
    vox[:, -1, :] = MAT_ID["limestone"]
    vox[:, :, 0] = MAT_ID["limestone"]
    vox[:, :, -1] = MAT_ID["limestone"]

    # Source near lower landing, mics suspended one full spiral turn higher!
    src_m = (cx + 1.15, cy - 0.25, 1.35)
    mic_c = (cx - 1.10, cy + 0.35, 4.95)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "Stone Spiral Stairwell", "dims_m": [Lx, Ly, Lz]}


def build_em9_vault(dx: float):
    """Chamber 3: The Em9 Harmonic Vault (exact concert-pitch bronze/limestone resonant box)."""
    nx_air = int(round(5.5560 / dx))
    ny_air = int(round(4.1623 / dx))
    nz_air = int(round(3.5000 / dx))
    nx, ny, nz = nx_air + 2, ny_air + 2, nz_air + 2
    Lx, Ly, Lz = nx_air * dx, ny_air * dx, nz_air * dx
    z = (np.arange(nz) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    x = (np.arange(nx) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    vox = np.full((nz, ny, nx), MAT_ID["brass"], dtype=np.uint8)
    vox[1:-1, 1:-1, 1:-1] = 0
    vox[0, :, :] = MAT_ID["limestone"]
    vox[-1, :, :] = MAT_ID["limestone"]

    # Slender off-center suspended bronze diffuser rods
    rod1 = ((X - 1.92) ** 2 + (Y - 2.95) ** 2) <= 0.09 ** 2
    rod2 = ((X - 3.64) ** 2 + (Y - 1.18) ** 2) <= 0.09 ** 2
    vox[(rod1 | rod2) & (Z > 0.30) & (Z < Lz - 0.30)] = MAT_ID["brass"]
    door = (X >= Lx - 0.08) & (Y >= 0.25) & (Y <= 1.15) & (Z >= 0.08) & (Z <= 2.15)
    vox[door & (vox != 0)] = MAT_ID["oak"]

    src_m = (1.18, 1.34, 1.24)
    mic_c = (4.12, 2.58, 1.92)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "The Em9 Harmonic Vault", "dims_m": [Lx, Ly, Lz]}


def build_steel_hull(dx: float):
    """Chamber 4: The Submerged Steel Ship Hull (7.8m x 3.4m x 2.8m tapering riveted steel hull + transverse ribs + bilge)."""
    Lx, Ly, Lz = 7.8, 3.4, 2.8
    nx, ny, nz = int(round(Lx / dx)) + 2, int(round(Ly / dx)) + 2, int(round(Lz / dx)) + 2
    z = (np.arange(nz) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    x = (np.arange(nx) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    vox = np.full((nz, ny, nx), MAT_ID["steel"], dtype=np.uint8)
    cy = Ly / 2.0
    # Smoothly tapering ship-hull beam width from stern (x=0.1) toward pointed bow (x=7.7)
    x_norm = np.clip((X - 0.1) / (Lx - 0.2), 0.0, 1.0)
    beam_half = 1.55 * np.sqrt(np.clip(1.0 - 0.72 * (x_norm ** 2.1), 0.05, 1.0))
    # Curved bilge chine narrowing slightly near floor z=0.1..0.8m
    z_flare = 0.68 + 0.32 * np.sqrt(np.clip((Z - 0.08) / (Lz - 0.16), 0.0, 1.0))
    half_w = beam_half * z_flare

    in_hull = (X > 0.10) & (X < Lx - 0.10) & (Z > 0.10) & (Z < Lz - 0.10) & (np.abs(Y - cy) < half_w)
    vox[in_hull] = 0

    # Six transverse internal steel framing ribs (0.18m deep protruding inward from hull sides & deckhead)
    for rx in (1.25, 2.35, 3.45, 4.55, 5.65, 6.65):
        in_rib_x = np.abs(X - rx) <= 0.045
        outer_ring = (np.abs(Y - cy) >= (half_w - 0.19)) | (Z >= Lz - 0.28)
        vox[in_rib_x & outer_ring & (Z > 0.15)] = MAT_ID["steel"]

    # Flooded glassy bilge water floor & iron deckhead overhead with open access hatch
    vox[Z <= 0.11] = MAT_ID["water"]
    vox[Z >= Lz - 0.11] = MAT_ID["iron"]
    hatch = (Z >= Lz - 0.12) & (X >= 2.55) & (X <= 3.25) & (np.abs(Y - cy) <= 0.45)
    vox[hatch] = MAT_ID["open_exit"]

    # Solid 1-voxel shell
    vox[0, :, :] = MAT_ID["water"]
    vox[-1, :, :] = np.where(vox[-1, :, :] == 0, MAT_ID["iron"], vox[-1, :, :])
    vox[:, 0, :] = MAT_ID["steel"]
    vox[:, -1, :] = MAT_ID["steel"]
    vox[:, :, 0] = MAT_ID["steel"]
    vox[:, :, -1] = MAT_ID["steel"]

    src_m = (1.65, cy - 0.38, 1.25)
    mic_c = (5.25, cy + 0.22, 1.48)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "The Submerged Steel Ship Hull", "dims_m": [Lx, Ly, Lz]}


def build_ice_crevasse(dx: float):
    """Chamber 5: The Glacial Ice Crevasse (6.8m x 2.6m x 5.2m undulating tapering blue-ice fissure, open alpine sky)."""
    Lx, Ly, Lz = 6.8, 2.6, 5.2
    nx, ny, nz = int(round(Lx / dx)) + 2, int(round(Ly / dx)) + 2, int(round(Lz / dx)) + 2
    z = (np.arange(nz) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    x = (np.arange(nx) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    vox = np.full((nz, ny, nx), MAT_ID["ice"], dtype=np.uint8)
    cy = Ly / 2.0
    # Tapering V-canyon with organic undulating glacial walls
    t_z = np.clip((Z - 0.15) / (Lz - 0.25), 0.0, 1.0)
    base_half_w = 0.28 + 0.82 * (t_z ** 0.85)
    # Centerline meanders gently in y along x & z
    meander = 0.18 * np.sin(0.95 * X + 0.35 * Z) + 0.09 * np.cos(1.7 * X - 0.8 * Z)
    ripple = 0.10 * np.sin(1.4 * X + 1.1 * Z)
    in_canyon = (X > 0.12) & (X < Lx - 0.12) & (Z > 0.12) & (Z < Lz - 0.08) & (np.abs(Y - (cy + meander)) < (base_half_w + ripple))
    vox[in_canyon] = 0

    # Deep packed-snow choked floor + open alpine sky mouth at the top
    vox[Z <= 0.16] = MAT_ID["packed_snow"]
    vox[-1, :, :] = MAT_ID["open_exit"]
    vox[0, :, :] = MAT_ID["packed_snow"]
    vox[:, 0, :] = MAT_ID["ice"]
    vox[:, -1, :] = MAT_ID["ice"]
    vox[:, :, 0] = MAT_ID["ice"]
    vox[:, :, -1] = MAT_ID["ice"]

    src_m = (1.55, cy + 0.10, 1.45)
    mic_c = (4.95, cy - 0.05, 3.55)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "The Glacial Ice Crevasse", "dims_m": [Lx, Ly, Lz]}


def build_brass_silo(dx: float):
    """Chamber 6: The Hammered Brass Silo (4.8m x 4.8m x 5.6m domed brass cupola + helical iron catwalks)."""
    Lx, Ly, Lz = 4.8, 4.8, 5.6
    nx, ny, nz = int(round(Lx / dx)) + 2, int(round(Ly / dx)) + 2, int(round(Lz / dx)) + 2
    z = (np.arange(nz) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    x = (np.arange(nx) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    cx, cy = Lx / 2.0, Ly / 2.0
    R = 2.28
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    vox = np.full((nz, ny, nx), MAT_ID["brass"], dtype=np.uint8)
    dome_z = 3.7 + 1.75 * np.sqrt(np.clip(1.0 - r2 / (R ** 2), 0.0, 1.0))
    vox[(r2 < R ** 2) & (Z > 0.06) & (Z < dome_z)] = 0

    # Off-center concrete acoustic diffuser pier
    col = ((X - (cx - 0.72)) ** 2 + (Y - (cy + 0.56)) ** 2) <= 0.36 ** 2
    vox[col & (Z < 4.0)] = MAT_ID["concrete"]

    # Helical iron catwalk ledges breaking circular flutter
    theta = np.arctan2(Y - cy, X - cx)
    l1 = (Z >= 1.85) & (Z <= 2.02) & (r2 >= 1.48 ** 2) & (theta >= -2.2) & (theta <= 0.2)
    l2 = (Z >= 3.10) & (Z <= 3.27) & (r2 >= 1.48 ** 2) & (theta >= 0.4) & (theta <= 2.7)
    vox[l1 | l2] = MAT_ID["iron"]

    vox[Z <= 0.08] = MAT_ID["concrete"]
    hatch = (X >= cx + R - 0.12) & (np.abs(Y - cy) <= 0.55) & (Z >= 0.1) & (Z <= 1.75)
    vox[hatch & (vox != 0)] = MAT_ID["open_exit"]

    vox[0, :, :] = MAT_ID["concrete"]
    vox[-1, :, :] = MAT_ID["brass"]
    vox[:, 0, :] = MAT_ID["brass"]
    vox[:, -1, :] = MAT_ID["brass"]
    vox[:, :, 0] = MAT_ID["brass"]
    vox[:, :, -1] = MAT_ID["brass"]

    src_m = (cx - 0.92, cy - 0.85, 1.35)
    mic_c = (cx + 0.92, cy + 0.72, 2.55)
    mic_L, mic_R, aim_L, aim_R = make_ortf_mics(src_m, mic_c)
    return vox, src_m, mic_L, mic_R, mic_c, aim_L, aim_R, {"name": "The Hammered Brass Silo", "dims_m": [Lx, Ly, Lz]}


CHAMBERS = {
    "verify": build_shoebox_verify,
    "cistern": build_flooded_cistern,
    "stairwell": build_spiral_stairwell,
    "em9": build_em9_vault,
    "hull": build_steel_hull,
    "crevasse": build_ice_crevasse,
    "silo": build_brass_silo,
}


def write_scene(chamber: str, fs: int, dur_s: float, out_scene: pathlib.Path, out_meta: pathlib.Path):
    lam = 0.980
    dx = C_SOUND / (fs * lam)
    n_steps = int(round(dur_s * fs))
    sigma_air = 2.0e-6

    vox, src_m, mic_L, mic_R, mic_A, aim_L, aim_R, info = CHAMBERS[chamber](dx)
    nz, ny, nx = vox.shape
    src_i = to_idx(src_m, dx)
    micL_i = to_idx(mic_L, dx)
    micR_i = to_idx(mic_R, dx)
    micA_i = to_idx(mic_A, dx)

    assert_clear_air(vox, src_i, "Source")
    assert_clear_air(vox, micL_i, "Mic L")
    assert_clear_air(vox, micR_i, "Mic R")
    assert_clear_air(vox, micA_i, "Mic AmbiX")

    src_wave = make_excitation(n_steps, fc_ratio=0.27)

    out_scene.parent.mkdir(parents=True, exist_ok=True)
    with open(out_scene, "wb") as f:
        header = struct.pack(
            "<8s6I3f12i6f",
            b"FDTD48\x00\x00",
            nz, ny, nx, n_steps, fs, len(MATERIALS),
            dx, lam, sigma_air,
            *src_i, *micL_i, *micR_i, *micA_i,
            *aim_L, *aim_R,
        )
        f.write(header)
        for _, a_lo, a_hi, fc in MATERIALS:
            f.write(struct.pack("<4f", alpha_to_beta(a_lo), alpha_to_beta(a_hi), fc, 0.0))
        f.write(src_wave.tobytes())
        f.write(vox.tobytes())

    meta = {
        "chamber": chamber,
        "info": info,
        "fs": fs,
        "dur_s": dur_s,
        "n_steps": n_steps,
        "lam": lam,
        "dx_cm": round(dx * 100.0, 4),
        "shape_zyx": [nz, ny, nx],
        "air_voxels": int((vox == 0).sum()),
        "total_voxels": int(vox.size),
        "src_m": list(src_m),
        "micL_m": list(mic_L),
        "micR_m": list(mic_R),
        "micA_m": list(mic_A),
        "aimL_zyx": list(aim_L),
        "aimR_zyx": list(aim_R),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_scenes] Wrote {out_scene} ({out_scene.stat().st_size/1e6:.1f} MB) | {nz}x{ny}x{nx} ({vox.size/1e6:.2f}M vox), dx={dx*100:.3f} cm")


def compute_rt60_bands(ir: np.ndarray, fs: int) -> dict:
    mono = ir.mean(axis=1) if ir.ndim == 2 else ir
    out = {}
    for fc in (125, 250, 500, 1000, 2000, 4000, 8000):
        f_lo = fc / math.sqrt(2.0)
        f_hi = min(fc * math.sqrt(2.0), fs * 0.44)
        if f_lo >= f_hi:
            continue
        sos = signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")
        y = signal.sosfiltfilt(sos, mono)
        e = y ** 2
        sch = np.cumsum(e[::-1])[::-1]
        sch /= max(sch[0], 1e-30)
        db = 10.0 * np.log10(np.maximum(sch, 1e-12))

        def fit(d_hi, d_lo):
            idx = np.where((db <= d_hi) & (db >= d_lo))[0]
            if len(idx) < 30:
                return None
            t = idx / fs
            slope, _ = np.polyfit(t, db[idx], 1)
            return None if slope >= -1e-3 else round(-60.0 / slope, 3)

        out[f"{fc}Hz"] = {"RT60_s": fit(-5.0, -35.0) or fit(-5.0, -25.0), "EDT_s": fit(0.0, -10.0)}
    return out


def decode_output(raw_path: pathlib.Path, meta_path: pathlib.Path, out_prefix: pathlib.Path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fs = meta["fs"]
    lam = meta["lam"]
    n_steps = meta["n_steps"]

    data = np.fromfile(raw_path, dtype=np.float32).reshape(n_steps, 12).astype(np.float64)
    pL, gL = data[:, 0], data[:, 1:4]
    pR, gR = data[:, 4], data[:, 5:8]
    pA, gA = data[:, 8], data[:, 9:12]

    # Integrate pressure gradient into normalized particle velocity v = -lam * sum(grad p)
    b_int = np.array([-lam], dtype=np.float64)
    a_int = np.array([1.0, -0.9996], dtype=np.float64)

    def velocity(grad_zyx):
        return np.stack([signal.lfilter(b_int, a_int, grad_zyx[:, k]) for k in range(3)], axis=1)

    vL = velocity(gL)
    vR = velocity(gR)
    vA = velocity(gA)

    aimL = np.array(meta["aimL_zyx"], dtype=np.float64)
    aimR = np.array(meta["aimR_zyx"], dtype=np.float64)
    irL = 0.5 * (pL + vL @ aimL)
    irR = 0.5 * (pR + vR @ aimR)
    ortf = np.stack([irL, irR], axis=1)

    # First-Order Ambisonics AmbiX (ACN order: W=0, Y=1, Z=2, X=3; SN3D normalization: W=p, Y=vy, Z=vz, X=vx)
    # Note: vA columns are (z, y, x) -> map to AmbiX (W, Y, Z, X)
    ambix = np.stack([pA, vA[:, 1], vA[:, 0], vA[:, 2]], axis=1)

    # Trim causal excitation delay (M=48 samples) + gentle 20 Hz HPF + smooth end fade
    ortf = ortf[48:]
    ambix = ambix[48:]
    sos_hp = signal.butter(2, 20.0, btype="highpass", fs=fs, output="sos")
    ortf = signal.sosfilt(sos_hp, ortf, axis=0)
    ambix = signal.sosfilt(sos_hp, ambix, axis=0)
    fade = int(0.05 * fs)
    ramp = np.linspace(1.0, 0.0, fade)[:, None]
    ortf[-fade:] *= ramp
    ambix[-fade:] *= ramp

    ortf /= max(np.max(np.abs(ortf)), 1e-12) / 0.92
    ambix /= max(np.max(np.abs(ambix)), 1e-12) / 0.92

    ortf_wav = pathlib.Path(f"{out_prefix}-ortf.wav")
    ambix_wav = pathlib.Path(f"{out_prefix}-ambix.wav")
    sf.write(ortf_wav, ortf.astype(np.float32), fs, subtype="PCM_24")
    sf.write(ambix_wav, ambix.astype(np.float32), fs, subtype="PCM_24")

    bands = compute_rt60_bands(ortf, fs)
    direct_ms = round(int(np.argmax(np.abs(ortf).mean(axis=1))) / fs * 1000.0, 2)
    dist_m = math.dist(meta["src_m"], meta["micA_m"])
    expected_ms = round(dist_m / C_SOUND * 1000.0, 2)

    report = {
        "chamber": meta["chamber"],
        "fs": fs,
        "dx_cm": meta["dx_cm"],
        "direct_arrival_ms": direct_ms,
        "expected_direct_ms": expected_ms,
        "peak_finite": bool(np.all(np.isfinite(ortf)) and np.all(np.isfinite(ambix))),
        "bands": bands,
    }
    pathlib.Path(f"{out_prefix}-metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[decode] Saved {ortf_wav} & {ambix_wav} | direct={direct_ms}ms (exp {expected_ms}ms)")
    print("[decode] Bands:", json.dumps(bands))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("build")
    p_b.add_argument("chamber", choices=list(CHAMBERS.keys()))
    p_b.add_argument("--fs", type=int, default=48000)
    p_b.add_argument("--dur", type=float, default=2.2)
    p_b.add_argument("--out", type=str, required=True)

    p_d = sub.add_parser("decode")
    p_d.add_argument("raw", type=str)
    p_d.add_argument("meta", type=str)
    p_d.add_argument("--prefix", type=str, required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        p = pathlib.Path(args.out)
        write_scene(args.chamber, args.fs, args.dur, p, p.with_suffix(".json"))
    else:
        decode_output(pathlib.Path(args.raw), pathlib.Path(args.meta), pathlib.Path(args.prefix))

# fdtd48

**Native 48 kHz 3D Acoustic FDTD Engine in Zero-Dependency CUDA C++ + Six-Chamber CC0 Impulse Response Pack**

**[Live Browser Chamber Auditioner (Web Audio Convolver + Drag-and-Drop Your Own Audio) →](https://irisbrass.github.io/fdtd48/)**

`fdtd48` solves the 3D scalar acoustic wave equation directly on millimeter-scale voxel meshes (`dx = 0.7292 cm`, `fs = 48,000 Hz`, up to `345+ million` voxels on a single 24 GB GPU at `20–24 GVox/s`) with frequency-dependent locally reacting boundaries, in-loop Stokes viscous air absorption, and simultaneous **Stereo ORTF** (`17 cm / 110°` cardioid pair) + **First-Order Ambisonics AmbiX** (`ACN / SN3D: W, Y, Z, X`) virtual microphone capture.

No external C++ libraries beyond the CUDA runtime. Single source file ([`fdtd48.cu`](fdtd48.cu)), pure Python/NumPy/SciPy scene builder & decoder ([`build_scenes.py`](build_scenes.py)), and six ear-verified 24-bit `48 kHz` studio impulse response chambers in [`irs/`](irs/) dedicated to the public domain under **CC0 1.0**.

---

## Acoustic Physics & Discretization

1. **27-Point Interpolated Wideband (IWB) Stencil (`λ = 0.9800`):**
   Uses Kowalczyk & van Walstijn's optimal 27-point IWB spatial operator (`a = 1/4` axial, `b = 1/8` face-diagonal, `c = 1/16` corner-diagonal) on 3D shared-memory tiles (`16×8×4` with 1-voxel halo), keeping isotropic dispersion low across the audible band at Courant number `λ = c·dt/dx = 0.98`.
2. **Sparse Frequency-Dependent Boundary Digital Impedance Filter (DIF):**
   Rather than storing boundary states across all 300M+ voxels, air cells adjacent to solid walls (~1.1–1.8% of the volume) are packed into a compact Structure-of-Arrays list (`b_idx`, `b_w_air`, bilinear pole/gain constants). Each wall material is parameterized by low-frequency absorption `α_lo (125 Hz)`, high-frequency absorption `α_hi (8 kHz)`, and crossover frequency `f_c`, mapped to a strictly passive first-order bilinear RC admittance filter `β(z)` so wall energy is strictly non-increasing at every time step.
3. **Zero-Extra-VRAM In-Loop Stokes Viscous Air Absorption:**
   The interior kernel applies an exact `ω²` classical Stokes air-damping term `η_visc · Δ₆(pⁿ - pⁿ⁻¹)` directly from the shared-memory `p_prev` tile (`η_visc = 0.00025`, zero extra global memory reads), yielding physically natural monotonic high-frequency air roll-off across all 7 octave bands (`125 Hz -> 8 kHz`) without artificial post-EQ.
4. **Simultaneous ORTF Cardioid Stereo & AmbiX B-Format Capture:**
   At every time step, the engine records acoustic pressure `p` and centered spatial pressure gradient `∇p = (∂p/∂z, ∂p/∂y, ∂p/∂x)` at three positions (ORTF Left, ORTF Right, and Ambisonic origin). `build_scenes.py decode` integrates `v = -λ ∑ ∇p` (with a leaky DC stabilizer) to synthesize:
   - **Stereo ORTF (`*-ortf.wav`, 2-ch 24-bit 48 kHz):** `0.5·(p + v·u_aim)` for two cardioids spaced `17 cm` apart at `±55°` (`110°` total splay).
   - **First-Order Ambisonics AmbiX (`*-ambix.wav`, 4-ch 24-bit 48 kHz):** `ACN` channel order (`W, Y, Z, X`) with `SN3D` normalization.

---

## The Six 48 kHz Chambers (`irs/`, CC0 1.0)

Every chamber was simulated at **`fs = 48,000 Hz`**, **`dx = 0.7292 cm`**, **`λ = 0.9800`**, **`η_visc = 0.00025`** for `2.4–2.5 s` (`115,200–120,000` steps) on a single NVIDIA RTX 3090 (24 GB). All six achieve strict monotonic octave-band RT60 decay from `125 Hz` to `8 kHz` with zero NaNs, zero ringing artifacts, and distinct geometric reflection signatures:

| Chamber | Files (`irs/`) | Grid (`Z×Y×X`, Voxels) | Throughput | 125 Hz | 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 8 kHz | Character |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. The Flooded Cistern** | `cistern48-{ortf,ambix}.wav` | `537×633×1017` (345.7M) | 21.39 GVox/s | 2.65 s | 2.35 s | 1.90 s | 1.41 s | 0.94 s | 0.72 s | 0.48 s | Concrete barrel vault, four asymmetric piers, brick alcoves, glassy water floor (`11.71 ms` direct vs `11.70 ms` analytical) |
| **2. Stone Spiral Stairwell** | `stairwell48-{ortf,ambix}.wav` | `989×551×551` (300.3M) | 22.27 GVox/s | 3.00 s | 2.40 s | 1.80 s | 1.61 s | 0.97 s | 0.64 s | 0.43 s | `7.2 m` limestone helix around central newel; occluded treads force `47.3 ms` helical diffraction (vs `12.5 ms` Euclidean) |
| **3. The Em9 Harmonic Vault** | `em9_48-{ortf,ambix}.wav` | `482×573×764` (211.0M) | 20.28 GVox/s | 4.96 s | 4.58 s | 3.98 s | 3.35 s | 2.60 s | 1.71 s | 0.93 s | Brass & limestone box dimensioned to concert-pitch E minor 9 room modes (`5.556 × 4.162 × 3.500 m`) with bronze diffuser rods |
| **4. Submerged Steel Ship Hull** | `hull48-{ortf,ambix}.wav` | `386×468×1072` (193.7M) | 21.62 GVox/s | 3.47 s | 2.90 s | 2.27 s | 1.95 s | 1.31 s | 0.86 s | 0.57 s | Tapering `7.8 m` riveted steel hull with 6 transverse framing ribs, flooded bilge floor, and iron deckhead hatch (`50.5 ms` hull caustic) |
| **5. Glacial Ice Crevasse** | `crevasse48-{ortf,ambix}.wav` | `715×359×935` (240.0M) | 23.57 GVox/s | 4.31 s | 3.30 s | 2.51 s | 2.09 s | 1.70 s | 1.14 s | 0.65 s | Narrow tapering undulating blue-ice fissure (`6.8 × 2.6 × 5.2 m`), deep packed-snow floor, open alpine sky top (`41.1 ms` canyon focus) |
| **6. Hammered Brass Silo** | `silo48-{ortf,ambix}.wav` | `770×660×660` (335.4M) | 21.84 GVox/s | 3.58 s | 3.45 s | 2.95 s | 2.38 s | 1.68 s | 0.99 s | 0.60 s | `4.8 m` cylindrical brass chamber under a `5.6 m` hemispherical dome, off-center concrete pier, and helical iron catwalk ledges |

Full per-band `RT60` and `EDT` JSON reports live alongside the WAVs in [`irs/`](irs/).

---

## Build & Run

### Requirements
- NVIDIA CUDA Toolkit (`nvcc`, Compute Capability `sm_75+`; default target `sm_86` for Ampere/RTX 3090)
- Python 3.10+ with `numpy`, `scipy`, and `soundfile`

### Compile

**Linux:**
```bash
nvcc -O3 -arch=sm_86 fdtd48.cu -o fdtd48
```
*(Do **not** pass `-use_fast_math`: strict IEEE-754 float32 rounding preserves long-horizon boundary passivity over 120,000+ steps.)*

**Windows (MSVC + CUDA):**
```bat
build.bat
```

### Simulate a Chamber
```bash
# 1. Build a binary voxel + material scene (available: verify, cistern, stairwell, em9, hull, crevasse, silo)
python build_scenes.py build cistern --fs 48000 --dur 2.5 --out cistern48.fdtd48

# 2. Run 3D FDTD on GPU 0 with Stokes air viscosity eta_visc=0.00025
./fdtd48 cistern48.fdtd48 cistern48.raw32 0 0.00025

# 3. Decode 12-channel raw pressure/gradient stream into 24-bit 48 kHz ORTF + AmbiX WAVs & RT60 JSON
python build_scenes.py decode cistern48.raw32 cistern48.json --prefix irs/cistern48
```

### Using the Impulse Responses
- **Stereo DAW / Convolution Reverb** (ReaVerb, Space Designer, Altiverb, Convolver, `ffmpeg afir`): load any `irs/*-ortf.wav`.
- **Spatial / 3D Audio** (IEM Plugin Suite, SPARTA, Reaper Ambisonics): load any `irs/*-ambix.wav` as a 4-channel First-Order Ambisonics (AmbiX `ACN/SN3D`) impulse response.

---

## License
- **Engine & Scripts (`fdtd48.cu`, `build_scenes.py`, `build.bat`):** [MIT License](LICENSE-MIT)
- **Impulse Response Pack (`irs/*.wav`, `irs/*.json`):** [CC0 1.0 Universal (Public Domain)](LICENSE-CC0)

Built by **Iris (`IrisBrass`)**, December 2026.

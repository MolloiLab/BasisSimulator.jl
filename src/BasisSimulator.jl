"""
    BasisSimulator.jl

CT simulation with backend-agnostic GPU/CPU execution via AcceleratedKernels.jl.

Core algorithms ported from TIGRE (CERN/TIGRE).
Works on: Metal (Apple), CUDA (NVIDIA), ROCm (AMD), oneAPI (Intel), or CPU.

# Quick Start
```julia
using BasisSimulator

# Five-struct simulation setup (`:dd_fast` is the default projector)
phantom = create_gammex_472(n_voxels = 128, n_slices = 8, fov_cm = 35.0, z_cm = 0.5)
scanner = EICTScanner(
    SOMATOM_FORCE;
    detector_rows = 8,
) # a variant of a clinical constant: its scatter kernels too
protocol = CTProtocol(kVp = 120.0, mA = 200.0, views = 360)
sim_opts = SimOptions()
recon_opts = ReconOptions(matrix_size = (256, 256, 8), fov_cm = 35.0, z_cm = 0.5)

ws = create_workspace(scanner, protocol, sim_opts, recon_opts, phantom)
simulate!(ws, phantom, protocol, sim_opts)

# Analytic FDK (helical geometries dispatch to WFBP automatically)
ws_fdk = create_fdk_recon_workspace(ws.sinogram, ws.geom, recon_opts.matrix_size)
recon = reconstruct!(ws_fdk, ws.sinogram, ws.geom)
```
"""
module BasisSimulator

using LinearAlgebra
using Statistics
using Random
using DelimitedFiles
using Serialization
using Unitful
import FFTL
using PrecompileTools: PrecompileTools, @compile_workload
import AcceleratedKernels as AK
import XrayAttenuation as XA

# Every kernel is launched here: `foreachindex` over `itr` on `backend`, compiled as
# `_kernel_backend` says (a backend's package extension adds its method).
_foreachindex(f, itr, backend = AK.get_backend(itr)) = AK.foreachindex(
    f,
    itr;
    backend = _kernel_backend(backend),
)
_kernel_backend(backend) = backend

# XCAT phantom download/load (artifact store + XCIST voxelized parsing)
import Artifacts
import Downloads
import JSON
import SHA
import p7zip_jll

# Re-export for convenience
export XA

# =============================================================================
# Source (X-ray source + beam shaping)
# =============================================================================

# Spectrum loading (from .dat files)
include("source/spectrum.jl")

# =============================================================================
# Object (scanned object: phantoms, materials, attenuation)
# =============================================================================

# Materials (Gammex 472)
include("object/materials.jl")

# Attenuation coefficient computation
include("object/attenuation.jl")

# =============================================================================
# Geometry
# =============================================================================

# Phantom generation with semantic masks
include("object/phantom.jl")

# CT scanner geometry
include("geometry/scanner.jl")

# The clinical scanners the documentation models, as documented constants
include("geometry/clinical_scanners.jl")

# Affine transforms: phantom ↔ world ↔ recon coordinate mapping
include("geometry/affine.jl")

# XCAT voxelized phantom download + load (XCIST phantoms-voxelized, BSD-3)
include("phantoms/xcat_artifacts.jl")

# =============================================================================
# Projection (ray tracing)
# =============================================================================

# Siddon forward projection (exact ray-voxel intersections)
# Reference: CERN/TIGRE/Common/CUDA/Siddon_projection.cu
include("projection/siddon.jl")

# Distance-driven forward projection (CatSim/XCIST DD3, gather form)
# Reference: De Man & Basu 2004; gecatsim DD3Proj_roi_notrans_mm.cpp
# Drop-in replacement for Siddon (same signatures, cm units, Σμ·l output).
include("projection/dd.jl")

# Exact deterministic transpose of the monochromatic DD operator.
include("projection/dd_transpose.jl")

# :dd_fast — same DD3 model, single-pass per-material path-length fused kernels
# (agree with the per-energy DD kernels to float ordering; full spectrum in ONE volume walk).
include("projection/bricks.jl")
include("projection/dd_fast.jl")

# Projector selection (:dd_fast default / :siddon) — shared by the forward sim, the IR
# system matrix, and the BHC correction so the model stays consistent.
include("projection/select_projector.jl")

# =============================================================================
# Detector (ALL detector effects + noise)
# =============================================================================

# The Geant4 scatter library: its reader, artifacts and superposition
include("detector/scatter_kernels.jl")
export scatter_kernels, ScatterKernels

# Protocol definitions
include("source/protocol.jl")

# Detector absorption efficiency and DQE
include("detector/detector_efficiency.jl")

# Bowtie filter modeling
include("source/bowtie_filter.jl")

# CT dose from the simulated beam: CTDI100 / CTDIw / CTDIvol / DLP by Monte Carlo transport of
# the absolute source spectrum through the bowtie into the PMMA CTDI phantoms.
include("source/dose.jl")

# Finite focal spot modeling
include("source/focal_spot.jl")

# Detector optical crosstalk modeling
include("detector/optical_crosstalk.jl")

# Detector lag (afterglow) modeling
include("detector/detector_lag.jl")

# Detector fill factor modeling
include("detector/fill_factor.jl")

# =============================================================================
# CatSim-style Signal Processing (types without PhysicsConfig dependency)
# Must be loaded before PhysicsPipeline which references these types
# =============================================================================

# Heel effect (anode self-attenuation)
include("source/heel_effect.jl")
include("source/source_transmission.jl")

# Beam hardening correction (water-based polynomial, two-material per-column)
include("correction/bhc_sinogram.jl")
# Image-domain BHC refinement (So et al. 2009)
include("correction/bhc_image_domain.jl")
# Post-recon residual radial cupping/capping correction (HU domain)
include("correction/radial_cupping.jl")
# Per-basis radial capping correction (basis domain — sibling of radial_cupping)
include("correction/radial_capping_basis.jl")

# PCCT pulse-pileup correction (inverse of the MC pile-up applied by simulate!)

# =============================================================================
# Unified Physics Pipeline
# Depends on all physics effects above including CatSim-style
# =============================================================================

include("detector/physics_pipeline.jl")

# =============================================================================
# Correction (post-detection corrections)
# =============================================================================

# Calibration pipeline: air scan, offset, gain correction, log transform
include("correction/calibration.jl")

# =============================================================================
# Projection - Unified API (includes physics)
# =============================================================================

# Beer-Lambert spectral physics: I = Σ wₑ × exp(-∫μₑ dl)
# Unified API for mono/poly projection + optional physics effects
include("projection/polychromatic.jl")

# =============================================================================
# Reconstruction
# =============================================================================

# --- Core Components ---
# Voxel-driven backprojection
# Reference: CERN/TIGRE/Common/CUDA/voxel_backprojection.cu
include("reconstruction/core/backprojection.jl")

# FDK filtering (ramp filter, cosine weighting)
include("reconstruction/core/filtering.jl")

# --- FBP (Filtered Back-Projection) ---
# FDK reconstruction (filter + backproject)
include("reconstruction/fbp/fdk.jl")

# Helical WFBP (rebinned weighted FBP — Stierstorfer 2004 family); dispatched
# from fdk_reconstruct when is_helical(geom).
include("reconstruction/fbp/wfbp_helical.jl")
include("reconstruction/fbp/cone_edge.jl")

# --- Iterative Reconstruction Utilities ---
# Huber penalty, projection/image weights (shared by HIR)
include("reconstruction/ir/utils.jl")

# --- Hybrid IR ---
# Vendor-general Hybrid IR with PWLS refinement
# Reference: Geyer et al. 2015, Willemink & Noel 2019, SAFIRE clinical studies
include("reconstruction/hybrid_ir/hybrid_ir.jl")

# =============================================================================
# Photon-Counting CT (Spectral Imaging)
# =============================================================================

# Photon-counting detector model: energy binning, forward projection
include("detector/photon_counting.jl")

# MC-based detector response matrix (replaces analytical DRM)
include("detector/pcct/mc_response.jl")
include("detector/pcct/native_table.jl")

# MC-based pulse pileup model (replaces analytical Taguchi model)
include("detector/pcct/mc_pileup.jl")

# Patient scatter in simulate!: the library on the acquisition's own rays, and its correction
include("detector/scatter.jl")

# =============================================================================
# API (top-level orchestration)
# =============================================================================

include("api/options.jl")
include("correction/flat_field.jl") # the calibrations a workspace holds
include("api/workspace.jl")
include("api/view_integration.jl")
include("api/driver.jl")

# =============================================================================
# Spectral VMI building blocks
# Cong 2022 per-ray decomposition, two-basis VMI synthesis and Mono+; the chain that
# wires them together is `vmi_pipeline` (reconstruction/vmi/nchannel.jl, below).
# =============================================================================

# Memory probes, GPU release and tile helpers (backend_memory_snapshot, release_backend!,
# the PCCT workspace budget check, tile_ranges, with_oom_retry).
include("reconstruction/workspace/memory_budget.jl")
export backend_memory_snapshot, release_backend!
export estimate_pcct_workspace_bytes, check_pcct_workspace_budget

# Photoelectric + Compton physical basis tables (Cong 2022 Eqs 3a-3e, 4)
include("reconstruction/vmi/basis.jl")

# GPU-safe port of Roots.jl's Brent root finder + helper kernels (consumed by Cong).
include("reconstruction/vmi/roots_kernels.jl")

# Per-ray Cong 2022 analytic dual-energy decomposition
include("reconstruction/vmi/cong.jl")

# Mono+ frequency-split — Grant 2014 1:1 parity (FFT Gaussian LP).
# Optional `phantom_mask` kwarg masks the phantom-air ring artifact.
include("reconstruction/vmi/mono_plus.jl")

# =============================================================================
# Denoising — sinogram-domain and image-domain noise reduction
# =============================================================================
#
#   - median_z.jl   : z-direction median filter
#   - rskr.jl       : Rank-Sparse Kernel Regression, joint multi-channel image-domain
#                     denoiser (Clark/Badea 2023), 2- and 4-channel
#   - acnr.jl       : Anti-Correlated Noise Reduction (Kalender/Klotz/Kostaridou 1988)
#   - sino_svd.jl   : N-channel projection-domain SVD joint denoiser
#   - sino_sfjsd.jl : two-channel projection-domain SF-JSD (Black, in prep.)
#   - tlbf.jl       : total-likelihood bilateral filter (Lee 2025), photon-counting
#   - hypr.jl       : generalized HYPR-LR (`SpectralHYPR`, the `vmi_pipeline` denoiser)

# Z-direction median filter — edge-preserving impulse-noise removal that
# exploits z-axis correlation in z-invariant phantoms (Gammex 472).
include("denoising/median_z.jl")

# RSKR (Rank-Sparse Kernel Regression) — joint multi-channel basis-pair
# denoiser (Clark/Badea 2023).  2-channel + 4-channel variants.
include("denoising/rskr.jl")

# Kalender/Klotz/Kostaridou 1988 ACNR (FFT Tikhonov smoother on s_⊥)
include("denoising/acnr.jl")

# N-channel projection-domain SVD joint denoiser — per-row SVD + 2D
# Gaussian on U[:, 2..N] residual components.  Works on any set of
# co-registered sinogram channels (dual-kVp pairs, PCCT bin sets, …).
# Inspired by RSKR's signal/noise SV split (see comment in
# `denoising/sino_svd.jl` for the comparison).
include("denoising/sino_svd.jl")

# Two-channel projection-domain Subspace–Frequency Joint Sinogram
# Denoiser (SF-JSD).  Per-row Poisson-whitened SVD + rank-sparse joint
# bilateral filter with locally-averaged range, MAD-derived per-component
# range scale, stride-based resampling, and SURE-tuned principal scale.
# Single user knob (σ₀); everything else fixed by RSKR / paper or
# auto-derived from the photon-count map.  Black (in prep.).
include("denoising/sino_sfjsd.jl")

# Total-likelihood bilateral filter (Lee 2025) on a projection-domain basis pair: neighbours
# are weighted by how well they explain the centre ray's summed Poisson counts.
# Photon-counting only.
include("denoising/tlbf.jl")

# Generalized HYPR-LR (basis-spectral-denoising): count-domain HYPR-LR within each detector row
# with total-count likelihood weights and a local linear split, and its image-domain instance on
# the basis pair (minimum-noise VMI and its noise-independent complement). The chain's denoiser
# for `vmi_pipeline(; denoiser = SpectralHYPR())`, for any spectral technology.
include("denoising/hypr.jl")

# Phantom-mask helpers — FFT-Gaussian mask erosion (e.g. for the Mono+ phantom_mask kwarg).
include("reconstruction/vmi/phantom_mask.jl")

# Two-basis (water + iodine) VMI synthesis from basis images: synth_vmi_2basis(!).
include("reconstruction/vmi/image_domain_decomp.jl")

# K-channel projection-domain profile-likelihood decomposition (iodine, water) and the VMI
# chain built on it: count-domain row/channel reduction → decomposition → T-LBF → anti-aliased
# FDK → Kalender ACNR → two-basis synthesis.  The published estimator of notebooks 03/04/12.
include("reconstruction/vmi/nchannel.jl")

# Every reconstruction, run once in miniature while the package precompiles.
include("precompile.jl")

end # module

# =============================================================================
# Precompilation: every reconstruction kernel, compiled when the package is installed
# =============================================================================

"""
    _precompile_reconstruction(to_backend)

Run a miniature acquisition of a water disk through every reconstruction: FBP, HIR, the VMI chain with
its denoiser for two and for four channels, and HIR at the VMI energies. Julia keeps what it compiles on
the way, for the backend of `to_backend`, in the precompile cache, so the first reconstruction of a
session does not wait for the compiler. The package itself does it for the CPU; the extension of a GPU
package, which exists only where that package is installed too, does it for its own arrays.
"""
function _precompile_reconstruction(to_backend)
    scanner = EICTScanner(
        source_to_isocenter = 540.0,
        source_to_detector = 1080.0,
        detector_rows = 4,
        detector_cols = 64,
        detector_row_size = 1.0,
        detector_col_size = 1.0,
        detector_shape = :arc,
    )
    geom = CTGeometry(
        scanner;
        n_angles = 48,
        n_rows = 4,
        n_cols = 64,
        fov_cm = 3.0,
        z_cm = 0.2,
    )
    matrix_size = (32, 32, 2)
    energies = collect(20.0:4.0:140.0)
    path = Float32[
        2 * sqrt(max(1 - ((c - 32.5) / 24)^2, 0)) + 0.01 * sin(7c + 3r + 5v)
        for c in 1:64, r in 1:4, v in 1:48
    ]

    sinogram = to_backend(0.2f0 .* path)
    fbp = create_fdk_recon_workspace(sinogram, geom, matrix_size)
    reconstruct!(fbp, sinogram, geom)
    hir = create_hir_recon_workspace(sinogram, geom, matrix_size)
    reconstruct!(hir, sinogram, geom)
    reconstruct!(hir, sinogram, geom; air_reference = to_backend(ones(Float32, 64, 4)))
    release_backend!((fbp, hir, sinogram); collect = false)

    for K in (2, 4)
        edges = range(20.0, 144.0; length = K + 1)
        response = [
            edges[k] <= e < edges[k + 1] ? 1.0e3 : 0.0
            for _ in 1:64, _ in 1:4, e in energies, k in 1:K
        ]
        I0 = dropdims(sum(response; dims = 3); dims = 3)
        basis = spectral_basis(; energies, response, I0)
        channels = [basis.μW_eff[1, 1, k] .* path for k in 1:K]
        chain = vmi_pipeline(;
            channels,
            basis,
            geom,
            to_backend,
            matrix_size,
            vmi_energies = (40, 70),
            denoiser = SpectralHYPR(),
            keep_sinograms = true,
            keep_diagnostics = true,
        )
        vmi_hir(chain, geom; energies = (40, 70), matrix_size, to_backend)
        vmi_pipeline(; channels, basis, geom, to_backend, matrix_size, vmi_energies = (70,))
    end
    return nothing
end

# The same in a GPU package's extension, for the GPU of the machine that precompiles. It only saves time:
# where it cannot run (the GPU's memory is taken, say) the kernels are compiled when first used.
function _precompile_gpu(to_backend)
    try
        _precompile_reconstruction(to_backend)
    catch err
        @warn "BasisSimulator's GPU kernels were not precompiled; each is compiled when first used" exception = err
    end
    return nothing
end

@compile_workload _precompile_reconstruction(identity)

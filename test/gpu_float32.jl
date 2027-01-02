# No kernel may use Float64: Metal has none, and every GPU is slower with it. The kernels are the same
# on every backend, so CUDA's compiled code answers for Metal as well. Needs the helpers of api.jl
# and scatter.jl.

# NVIDIA's `sinf` and `cosf` reduce a very large angle with one Float64 product: `x·(π/2·2⁻⁶⁴)`.
const _LIBDEVICE_ANGLE = r"sitofp i64 \S+ to double|fmul double \S+ 0x3BF921FB54442D19|fptrunc double \S+ to float"

# The kernels `f` launches whose optimised LLVM code still names a `double`, and how many it launches.
function _float64_kernels(f)
    GPUCompiler = only(m for (id, m) in Base.loaded_modules if id.name == "GPUCompiler")
    seen, wrong = Set{Any}(), String[]
    function look(job)
        job.source in seen && return
        push!(seen, job.source)
        code = sprint(
            io -> GPUCompiler.code_llvm(
                io,
                job;
                raw = false,
                debuginfo = :none,
                dump_module = true,
            ),
        )
        lines = filter(split(code, '\n')) do line
            contains(line, r"\bdouble\b") && !contains(line, _LIBDEVICE_ANGLE)
        end
        isempty(lines) ||
            push!(wrong, "$(job.source.specTypes)\n    " * join(first(lines, 3), "\n    "))
        return
    end
    GPUCompiler.with_compile_hook(f, look)
    return wrong, length(seen)
end

@testset "no kernel uses Float64" begin
    if GPU_BACKEND.name == "CUDA"
        wrong, n = _float64_kernels(() -> BS._precompile_reconstruction(to_gpu))
        @test n > 40
        @test isempty(wrong)
        foreach(println, wrong)

        # both detector technologies with everything they model: every defect, its calibration, noise
        phantom = _scatter_phantom(; a_cm = 30.0, lungs = true)
        materials = Dict{Int, Any}(i - 1 => m for (i, m) in enumerate(phantom.materials))
        gpu_phantom = BS.Phantom(to_gpu(phantom.mask), materials, phantom.voxel_size)
        protocol = BS.CTProtocol(; kVp = 120.0, mAs = 50.0, views = 24)
        opts = BS.SimOptions(; use_noise = true, use_scatter = true, seed = 1)
        small = (
            detector_rows = 4,
            detector_cols = 96,
            detector_col_size = 3.0,
            detector_row_size = 2.0,
            detector_col_offset = 0.0,
        )
        scanners = (
            BS.EICTScanner(
                BS.SOMATOM_FORCE;
                small...,
                scatter_kernels = _SCATTER_TEST_ENTRY,
            ),
            BS.PCCTScanner(BS.NAEOTOM_ALPHA; small..., scatter_kernels = "BS test counter"),
        )
        for scanner in scanners
            wrong, n = _float64_kernels() do
                calibration = BS.calibrate(
                    scanner,
                    protocol,
                    _SCATTER_RECON,
                    gpu_phantom;
                    sim_opts = opts,
                )
                ws = BS.create_workspace(
                    scanner,
                    protocol,
                    opts,
                    _SCATTER_RECON,
                    gpu_phantom;
                    calibration,
                )
                BS.simulate!(ws, gpu_phantom, protocol, opts; report_dose = false)
            end
            @test n > 10
            @test isempty(wrong)
            foreach(println, wrong)
        end

        # what those do not reach: Siddon's projector, a helical scan, the RSKR denoiser
        wrong, n = _float64_kernels() do
            volume = to_gpu(rand(Float32, 24, 24, 6))
            for orbit in ((;), (; pitch = 1.0))
                geom = BS.CTGeometry(
                    scanners[1];
                    n_angles = 72,
                    n_rows = 4,
                    n_cols = 96,
                    fov_cm = 20.0,
                    z_cm = 1.0,
                    orbit...,
                )
                BS.siddon_forward_project(volume, geom)
                sinogram = BS.dd_forward_project(volume, geom)
                BS.fdk_reconstruct(sinogram, geom, (24, 24, 6))
                ws = BS.create_hir_recon_workspace(
                    sinogram,
                    geom,
                    (24, 24, 6);
                    strength = 60,
                )
                BS.reconstruct!(ws, sinogram, geom)
            end
            pair = [Array(volume), Array(volume) .+ 1.0f0]
            BS.apply_rskr(
                pair;
                n_iter = 1,
                radius = 1,
                gpu_arr_type = to_gpu,
                verbose = false,
            )
        end
        @test n > 5
        @test isempty(wrong)
        foreach(println, wrong)
    else
        @test_skip "needs CUDA to read the compiled kernels"
    end
end

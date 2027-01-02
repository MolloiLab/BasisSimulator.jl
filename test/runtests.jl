using Test
using BasisSimulator
using Random
using Statistics: mean, std
using LinearAlgebra
const BS = BasisSimulator

# First, before any test fills them: some of these are keyed by object identity, so an entry saved
# by the precompile workload could answer for another object.
@testset "the precompile workload leaves no cache behind" begin
    @test isempty(BS._BASIS_CACHE) && isempty(BS._EXACT_ATTENUATION)
    @test isempty(BS._PCCT_DEFECTS_CACHE) && isempty(BS._PILEUP_MATRIX_CACHE)
    @test isempty(BS._SCATTER_KERNELS) && isempty(BS._CTDI_CACHE)
    @test BS._PCCT_NATIVE_TABLE[] === nothing && BS._PMMA_TABLE[] === nothing
end

include("scatter_library.jl")

@testset "BasisSimulator.jl" begin
    @testset "api/" begin
        include("api.jl")
    end
    @testset "bowtie/" begin
        include("bowtie.jl")
    end
    @testset "correction/" begin
        include("correction.jl")
    end
    @testset "denoising/" begin
        include("denoising.jl")
    end
    @testset "detector/" begin
        include("scatter.jl")
        include("gpu_float32.jl")
        include("detector.jl")
        include("detector_offset.jl")
        include("eict_signal.jl")
        include("pcct_modes.jl")
        include("defects.jl")
    end
    @testset "docs/" begin
        include("docs.jl")
    end
    @testset "dose/" begin
        include("dose.jl")
    end
    @testset "geometry/" begin
        include("geometry.jl")
    end
    @testset "filtering/" begin
        include("filtering.jl")
    end
    @testset "helical/" begin
        include("heel_axis.jl")
        include("helical.jl")
        include("hir_support.jl")
        include("z_edges.jl")
    end
    @testset "memory lifecycle/" begin
        include("memory_lifecycle.jl")
    end
    @testset "nchannel/" begin
        include("nchannel.jl")
        include("hypr.jl")
    end
    @testset "object/" begin
        include("object.jl")
    end
    @testset "paths/" begin
        include("paths.jl")
        include("view_integration.jl")
        include("pcct_bowtie.jl")
    end
    @testset "phantoms/" begin
        include("phantoms.jl")
    end
    @testset "projection/" begin
        include("projection.jl")
    end
    @testset "scanner families/" begin
        include("scanner_split.jl")
        include("clinical_scanners.jl")
    end
    @testset "source/" begin
        include("source.jl")
        include("source_transmission.jl")
    end
end

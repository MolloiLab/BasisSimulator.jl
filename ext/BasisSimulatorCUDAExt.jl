module BasisSimulatorCUDAExt

import BasisSimulator as BS
using CUDA: CUDABackend

# Every call in a kernel is inlined. Left to its heuristics the compiler keeps some as functions, and
# CUDA_Compiler_jll 0.6.6 then compiled the projector's walk of 4 lanes wrongly on a Blackwell card
# (line integrals 22 to 29 % off, no error); with everything inlined it is right on every toolchain tested.
BS._kernel_backend(b::CUDABackend) = CUDABackend(;
    prefer_blocks = b.prefer_blocks,
    always_inline = true,
    fastmath = b.fastmath,
)

end

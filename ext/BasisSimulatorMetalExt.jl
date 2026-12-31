module BasisSimulatorMetalExt

import BasisSimulator as BS
using Metal: Metal, MtlArray
using PrecompileTools: @compile_workload

# Only where Metal's own workload launches kernels too; elsewhere they are compiled when first used.
if BS._precompiles() &&
        isdefined(Metal, :can_precompile_launches) &&
        Metal.can_precompile_launches()
    @compile_workload begin
        BS._precompile_gpu(MtlArray)
        Metal.synchronize()
    end
end

end

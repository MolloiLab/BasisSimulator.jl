module BasisSimulatorAMDGPUExt

import BasisSimulator as BS
using AMDGPU: AMDGPU, ROCArray
using PrecompileTools: @compile_workload

# `AMDGPU.functional()` only says that ROCm's libraries were found, so the devices are counted as well.
function has_device()
    AMDGPU.functional() || return false
    isdefined(AMDGPU.HIP, :unchecked_hipGetDeviceCount) || return false
    count = Ref{Cint}(0)
    status = AMDGPU.HIP.unchecked_hipGetDeviceCount(count)
    return status == AMDGPU.HIP.hipSuccess && count[] > 0
end

# Without a GPU here (a cluster's login node) the kernels are compiled when first used.
if BS._precompiles() && has_device()
    @compile_workload begin
        BS._precompile_gpu(ROCArray)
        AMDGPU.synchronize()
    end
end

end

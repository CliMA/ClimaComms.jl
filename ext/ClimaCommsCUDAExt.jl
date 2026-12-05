module ClimaCommsCUDAExt

import CUDA

import Adapt
import ClimaComms
import ClimaComms: CUDADevice

function ClimaComms._assign_device(::CUDADevice, rank_number)
    CUDA.device!(rank_number % CUDA.ndevices())
    return nothing
end

const CUDA_DRIVER = parentmodule(CUDA.limit!)
const L2_FETCH_GRANULARITY = CUDA_DRIVER.CU_LIMIT_MAX_L2_FETCH_GRANULARITY

# Fetching 128 bytes from DRAM on each L2 cache miss, instead of the default 64,
# speeds up kernels whose neighboring warps read neighboring memory. The limit
# is a hint, which a platform such as a virtual GPU can reject. The device then
# keeps its default, and other errors are rethrown.
function ClimaComms.optimize_device(::CUDADevice)
    try
        CUDA.limit!(L2_FETCH_GRANULARITY, 128)
    catch err
        rejected = (
            CUDA_DRIVER.CUDA_ERROR_UNSUPPORTED_LIMIT,
            CUDA_DRIVER.CUDA_ERROR_NOT_SUPPORTED,
        )
        err isa CUDA_DRIVER.CuError && err.code in rejected || rethrow()
        @warn "CUDA rejected the L2 fetch granularity" exception = err
    end
    return nothing
end

# LLVM keeps an IEEE division, a sequence with a slow path, for `x / c` unless
# `1 / c` is exact. With `ClimaComms.OPTIMIZE_DEVICE`, a Float32 or Float64
# division by a constant on the device, such as a literal or a parameter stored
# in a type, multiplies by the rounded reciprocal instead. The result differs
# from the IEEE quotient by at most one unit in the last place. Other divisions
# stay IEEE divisions, since the reciprocal of a tiny divisor overflows. As in
# LLVM's own reciprocal transform, the reciprocal must be a normal number.
@static if ClimaComms.OPTIMIZE_DEVICE
    CUDA.@device_override @inline function Base.:/(
        x::T,
        y::T,
    ) where {T <: Union{Float32, Float64}}
        # `llvm.is.constant` is true if LLVM represents `y` as a constant after
        # the division is inlined and optimized.
        is_constant =
            T <: Float32 ?
            ccall("llvm.is.constant.f32", llvmcall, Bool, (Float32,), y) :
            ccall("llvm.is.constant.f64", llvmcall, Bool, (Float64,), y)
        reciprocal = Core.Intrinsics.div_float(one(T), y)
        return is_constant && floatmin(T) <= abs(reciprocal) <= floatmax(T) ?
               x * reciprocal : Core.Intrinsics.div_float(x, y)
    end
end

function ClimaComms.device_synchronize(::CUDADevice)
    CUDA.device_synchronize()
    return nothing
end

function Base.summary(io::IO, ::CUDADevice)
    dev = CUDA.device()
    name = CUDA.name(dev)
    uuid = CUDA.uuid(dev)
    print(io, "$name ($uuid)")
end

function ClimaComms.device_functional(::CUDADevice)
    return CUDA.functional()
end

function Adapt.adapt_structure(
    to::Type{<:CUDA.CuArray},
    ctx::ClimaComms.AbstractCommsContext,
)
    return ClimaComms.context(Adapt.adapt(to, ClimaComms.device(ctx)))
end

Adapt.adapt_structure(
    ::Type{<:CUDA.CuArray},
    device::ClimaComms.AbstractDevice,
) = ClimaComms.CUDADevice()

ClimaComms.array_type(::CUDADevice) = CUDA.CuArray
ClimaComms.free_memory(::CUDADevice) = CUDA.free_memory()
ClimaComms.total_memory(::CUDADevice) = CUDA.total_memory()
ClimaComms.allowscalar(f, ::CUDADevice, args...; kwargs...) =
    CUDA.@allowscalar f(args...; kwargs...)

# CUDA methods of the functional forms underlying the device-flexible
# macros (@sync, @time, etc.); macros cannot dispatch on the device type,
# so they call these functions.
ClimaComms.sync(f::F, ::CUDADevice, args...; kwargs...) where {F} =
    CUDA.@sync f(args...; kwargs...)
ClimaComms.device_sync(f::F, ::CUDADevice, args...; kwargs...) where {F} =
    CUDA.@sync f(args...; kwargs...)
ClimaComms.time(f::F, ::CUDADevice, args...; kwargs...) where {F} =
    CUDA.@time f(args...; kwargs...)
ClimaComms.elapsed(f::F, ::CUDADevice, args...; kwargs...) where {F} =
    CUDA.@elapsed f(args...; kwargs...)
ClimaComms.assert(::CUDADevice, cond::C, text::T) where {C, T} =
    isnothing(text) ? (CUDA.@cuassert cond()) : (CUDA.@cuassert cond() text())

ClimaComms.compile_kernel(::CUDADevice, f::F) where {F} =
    CUDA.@cuda always_inline = true launch = false f()
ClimaComms.launch_kernel(::CUDADevice, kernel, blocks, threads_in_block) =
    kernel(; blocks, threads = threads_in_block)
ClimaComms.max_blocks_in_kernel(::CUDADevice, kernel) = CUDA.attribute(
    CUDA.device(kernel.fun.mod.ctx),
    CUDA.DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
)
# cuOccupancyMaxPotentialBlockSize; with enough blocks, this value maximizes
# the occupancy of the GPU.
ClimaComms.max_threads_in_block(::CUDADevice, kernel, ::Val{:auto}, _) =
    CUDA.launch_configuration(kernel.fun).threads
ClimaComms.thread_index_in_kernel(::CUDADevice) =
    (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) +
    Int(CUDA.threadIdx().x)
ClimaComms.threads_in_kernel(::CUDADevice) =
    Int(CUDA.blockDim().x) * Int(CUDA.gridDim().x)

end

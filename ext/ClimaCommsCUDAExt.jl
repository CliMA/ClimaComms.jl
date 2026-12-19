module ClimaCommsCUDAExt

import CUDA

import Adapt
import ClimaComms
import ClimaComms: CUDADevice

const CUDA_DRIVER = parentmodule(CUDA.limit!)
const L2_FETCH_GRANULARITY = CUDA_DRIVER.CU_LIMIT_MAX_L2_FETCH_GRANULARITY

# Set the L2 fetch granularity to 128 bytes instead of the default 64. Each L2
# cache miss then fetches 128 bytes from DRAM. This speeds up kernels whose
# neighboring warps read neighboring memory. Some platforms, such as virtual
# GPUs, reject this limit. The device then keeps its default. Other errors are
# rethrown.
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

# With `ClimaComms.OPTIMIZE_DEVICE`, code compiled for a CUDA device uses faster
# versions of some Float32 and Float64 operations. Their results differ from the
# IEEE results by a few units in the last place. The overrides are foldable, so
# an operation on constants is computed when the code is compiled. Constants
# include parameters stored in types. The host computes such an operation with
# the method of Base. CUDA.jl overrides some of these methods too. A package
# cannot overwrite a method while it precompiles, so the overrides are defined
# when the extension is loaded.
@static if ClimaComms.OPTIMIZE_DEVICE
    __init__() = @eval begin
        # An IEEE division is a sequence of instructions with a slow path. LLVM
        # keeps it for `x / c` unless `1 / c` is exact. This override multiplies
        # by the rounded reciprocal of a constant instead. The product differs
        # from the IEEE quotient by at most one unit in the last place.
        # `llvm.is.constant` is true if LLVM represents `y` as a constant. LLVM
        # evaluates this intrinsic after it inlines and optimizes the division.
        # Other divisions stay IEEE divisions, since the reciprocal of a tiny
        # divisor overflows. As in LLVM's own reciprocal transform, the
        # reciprocal must be a normal number.
        CUDA.@device_override Base.@assume_effects :foldable function Base.:/(
            x::T,
            y::T,
        ) where {T <: Union{Float32, Float64}}
            is_constant =
                T <: Float32 ?
                ccall("llvm.is.constant.f32", llvmcall, Bool, (Cfloat,), y) :
                ccall("llvm.is.constant.f64", llvmcall, Bool, (Cdouble,), y)
            reciprocal = Core.Intrinsics.div_float(one(T), y)
            return is_constant &&
                   floatmin(T) <= abs(reciprocal) <= floatmax(T) ?
                   x * reciprocal : Core.Intrinsics.div_float(x, y)
        end

        # CUDA computes `x^y` with a long sequence of instructions. The sequence
        # extends the precision of an intermediate logarithm. This override
        # computes a power of a positive base as `exp2(y * log2(x))` instead.
        # For Float32 numbers, this is CUDA's fast power, which takes a few
        # approximate instructions. For Float64 numbers, it uses CUDA's `exp2`
        # and `log2`. The error of this formula grows with the sizes of `y` and
        # of `y * log2(x)`. The formula is NaN for a base that is not positive,
        # so such bases keep CUDA's power.
        CUDA.@device_override Base.@assume_effects :foldable Base.:^(
            x::Float32,
            y::Float32,
        ) =
            x > 0 ? Base.FastMath.pow_fast(x, y) :
            ccall("extern __nv_powf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
        CUDA.@device_override Base.@assume_effects :foldable Base.:^(
            x::Float64,
            y::Float64,
        ) =
            x > 0 ? exp2(y * log2(x)) :
            ccall(
                "extern __nv_pow",
                llvmcall,
                Cdouble,
                (Cdouble, Cdouble),
                x,
                y,
            )

        # The Float32 square root is `sqrt.approx.f32` (`FastMath.sqrt_fast`)
        # instead of an IEEE sequence with a slow path. Its relative error is at
        # most 2^-23 for positive finite inputs. It gives the IEEE results at
        # zero, infinity, and NaN. A negative input still throws a
        # `DomainError`, as in Base. Float64 numbers keep the IEEE square root,
        # since PTX has no approximate Float64 square root.
        CUDA.@device_override Base.@assume_effects :foldable Base.sqrt(
            x::Float32,
        ) =
            x < 0 ? Base.Math.throw_complex_domainerror(:sqrt, x) :
            Base.FastMath.sqrt_fast(x)
    end
end

function ClimaComms._assign_device(::CUDADevice, rank_number)
    CUDA.device!(rank_number % CUDA.ndevices())
    return nothing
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

function ClimaComms.max_active_blocks(::CUDADevice, kernel, threads_in_block)
    (; threads, blocks) = CUDA.launch_configuration(kernel.fun)
    threads == threads_in_block ||
        throw(ArgumentError("Custom block sizes are not fully supported yet"))
    return blocks
end

# cuOccupancyMaxPotentialBlockSize; with enough blocks, this value maximizes
# the occupancy of the GPU.
ClimaComms.max_threads_in_block(::CUDADevice, kernel, ::Val{:auto}) =
    CUDA.launch_configuration(kernel.fun).threads
ClimaComms.thread_index_in_kernel(::CUDADevice) =
    (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) +
    Int(CUDA.threadIdx().x)
ClimaComms.threads_in_kernel(::CUDADevice) =
    Int(CUDA.blockDim().x) * Int(CUDA.gridDim().x)

end

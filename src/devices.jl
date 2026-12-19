import ..ClimaComms
import Adapt

# ==============================================================================
# Device types
# ==============================================================================

"""
    AbstractDevice

The computing device on which code is executed.

Devices are empty structs: they carry no data and exist so that multiple
dispatch can select device-specific implementations (e.g., `Array` vs.
`CuArray`, a serial loop vs. a CUDA kernel).

Subtypes:
- [`CPUSingleThreaded`](@ref): a CPU using a single thread.
- [`CPUMultiThreaded`](@ref): a CPU using multiple threads.
- [`CUDADevice`](@ref): a single CUDA-enabled GPU.
- [`MetalDevice`](@ref): a single Apple GPU.

Use [`device`](@ref) to select a device at runtime from the
`CLIMACOMMS_DEVICE` environment variable.
"""
abstract type AbstractDevice end

"""
    AbstractCPUDevice

Abstract device type for single-threaded and multi-threaded CPU runs.

Subtypes:
- [`CPUSingleThreaded`](@ref): a CPU using a single thread.
- [`CPUMultiThreaded`](@ref): a CPU using multiple threads.
"""
abstract type AbstractCPUDevice <: AbstractDevice end


"""
    CPUSingleThreaded()

Use the CPU with a single thread.
"""
struct CPUSingleThreaded <: AbstractCPUDevice end

"""
    CPUMultiThreaded()

Use the CPU with multiple threads.
"""
struct CPUMultiThreaded <: AbstractCPUDevice end

"""
    AbstractGPUDevice

Abstract device type for GPUs.

Methods that are identical on every GPU dispatch on this type.

The extension of each GPU backend defines:
  [`compile_kernel`](@ref), [`launch_kernel`](@ref),
  [`max_blocks_in_kernel`](@ref), [`max_threads_in_block`](@ref),
  [`thread_index_in_kernel`](@ref), and [`threads_in_kernel`](@ref),
  on which the GPU methods of [`@threaded`](@ref) are built.

Subtypes:
- [`CUDADevice`](@ref): a single CUDA-enabled GPU.
- [`MetalDevice`](@ref): a single Apple GPU.
"""
abstract type AbstractGPUDevice <: AbstractDevice end

"""
    CUDADevice()

Use an NVIDIA GPU via [`CUDA.jl`](https://github.com/JuliaGPU/CUDA.jl).

`CUDA.jl` must be loaded for this device to be usable; see
[`@import_required_backends`](@ref).
"""
struct CUDADevice <: AbstractGPUDevice end

"""
    MetalDevice()

Use an Apple GPU via [`Metal.jl`](https://github.com/JuliaGPU/Metal.jl).

`Metal.jl` must be loaded for this device to be usable; see
[`@import_required_backends`](@ref). Apple GPUs do not support `Float64`.

Support for `MetalDevice` is experimental. No continuous integration runs the
tests on an Apple GPU, so a change to ClimaComms can break it without a failed
test.
"""
struct MetalDevice <: AbstractGPUDevice end

# ==============================================================================
# Device selection and introspection
# ==============================================================================

"""
    ClimaComms.device_functional(device)

Return `true` when the `device` is correctly set up (e.g., for a
[`CUDADevice`](@ref), when CUDA is available and functional).
"""
function device_functional end

device_functional(::CPUSingleThreaded) = true
device_functional(::CPUMultiThreaded) = true

"""
    ClimaComms.device_type()

Return the type of device requested by the `CLIMACOMMS_DEVICE` environment
variable, as a `Symbol` (e.g., `:CPUSingleThreaded` or `:CUDADevice`).

Called from [`device`](@ref), which constructs the device instance.
"""
function device_type()
    env_var = get(ENV, "CLIMACOMMS_DEVICE", "CPU")
    if env_var == "CPU"
        return Threads.nthreads() > 1 ? :CPUMultiThreaded : :CPUSingleThreaded
    elseif env_var == "CPUSingleThreaded"
        return :CPUSingleThreaded
    elseif env_var == "CPUMultiThreaded"
        return :CPUMultiThreaded
    elseif env_var == "CUDA"
        return :CUDADevice
    elseif env_var == "Metal"
        return :MetalDevice
    else
        error("Invalid CLIMACOMMS_DEVICE: $env_var")
    end
end

"""
    ClimaComms.device()

Construct the device specified by the `CLIMACOMMS_DEVICE` environment
variable.

Allowed values of `CLIMACOMMS_DEVICE`:
- `CPU` (default): [`CPUSingleThreaded`](@ref) or
  [`CPUMultiThreaded`](@ref), depending on the number of Julia threads;
- `CPUSingleThreaded`;
- `CPUMultiThreaded`;
- `CUDA`: [`CUDADevice`](@ref), which requires `CUDA.jl` to be loaded (see
  [`@import_required_backends`](@ref));
- `Metal`: [`MetalDevice`](@ref), which requires `Metal.jl` to be loaded.

# Examples
```julia
device = ClimaComms.device()
ArrayType = ClimaComms.array_type(device)
```

See also [`context`](@ref).
"""
function device()
    target_device = device_type()
    if target_device == :CUDADevice && !cuda_ext_is_loaded()
        error(
            "Loading CUDA.jl is required to use CUDADevice. You might want to call ClimaComms.@import_required_backends",
        )
    elseif target_device == :MetalDevice && !metal_ext_is_loaded()
        error(
            "Loading Metal.jl is required to use MetalDevice. You might want to call ClimaComms.@import_required_backends",
        )
    end
    DeviceConstructor = getproperty(ClimaComms, target_device)
    return DeviceConstructor()
end

Base.summary(io::IO, device::AbstractDevice) =
    print(io, nameof(typeof(device)))

"""
    ClimaComms.OPTIMIZE_DEVICE

Whether to set GPU options that speed up CliMA kernels. This is the value of the
compile-time preference `optimize_device` of ClimaComms, which is `false` by
default. An environment sets the preference in the `[preferences.ClimaComms]`
section of its `Project.toml` or `LocalPreferences.toml`.
"""
const OPTIMIZE_DEVICE = Preferences.@load_preference("optimize_device", false)

"""
    ClimaComms.optimize_device(device)

Set options of `device` that speed up CliMA kernels. The options apply to the
calling process. This is a no-op for CPU devices.

Called from [`init`](@ref) after the device is assigned, if
[`OPTIMIZE_DEVICE`](@ref ClimaComms.OPTIMIZE_DEVICE) is `true`.
"""
optimize_device(device) = nothing

"""
    ClimaComms.array_type(device::AbstractDevice)

Return the base array type used by the specified device (currently `Array`,
`CuArray`, or `MtlArray`).

# Examples
```julia
ArrayType = ClimaComms.array_type(ClimaComms.device())
x = ArrayType([1.0, 2.0, 3.0])
```
"""
array_type(::AbstractCPUDevice) = Array

"""
    ClimaComms._assign_device(device, id)

Assign the given `device` to the process identified by `id`; a no-op for
CPU devices.

Called from [`init`](@ref) to distribute GPUs among the MPI ranks on each
node.
"""
_assign_device(device, id) = nothing

"""
    ClimaComms.device_synchronize(device)

Synchronize all work queued on `device` across all streams; a no-op for CPU
devices.

Called from [`start`](@ref) and [`finish`](@ref) on MPI graph contexts, and
around MPI collectives on array buffers ([`reduce`](@ref), [`reduce!`](@ref),
[`allreduce`](@ref), [`allreduce!`](@ref), and [`gather`](@ref)), to order
GPU kernels on Julia's per-task non-blocking stream (`CUDA.stream()`) with
CUDA-aware MPI / UCX operations that run on separate CUDA streams.
"""
device_synchronize(::AbstractDevice) = nothing

"""
    ClimaComms.free_memory(device)

Return the bytes of memory that are currently available for allocation on
the `device`.
"""
free_memory(::AbstractCPUDevice) = Sys.free_memory()

"""
    ClimaComms.total_memory(device)

Return the bytes of memory that are theoretically available for allocation
on the `device`.
"""
total_memory(::AbstractCPUDevice) = Sys.total_memory()

"""
    ClimaComms.supports_float64(device)

Return `true` if the `device` can store `Float64` arrays and
evaluate `Float64` arithmetic in kernels.
"""
supports_float64(::AbstractDevice) = true
supports_float64(::MetalDevice) = false

# ==============================================================================
# Device-flexible operations
# ==============================================================================

"""
    ClimaComms.time(f, device, args...; kwargs...)

Device-flexible version of `@time`; functional form of [`@time`](@ref).

Calls
```julia
@time f(args...; kwargs...)
```
for CPU devices and
```julia
CUDA.@time f(args...; kwargs...)
```
for CUDA devices.
"""
function time(f::F, device::AbstractCPUDevice, args...; kwargs...) where {F}
    Base.@time begin
        f(args...; kwargs...)
    end
end

"""
    ClimaComms.elapsed(f, device, args...; kwargs...)

Device-flexible version of `@elapsed`; functional form of
[`@elapsed`](@ref).

Calls
```julia
@elapsed f(args...; kwargs...)
```
for CPU devices and
```julia
CUDA.@elapsed f(args...; kwargs...)
```
for CUDA devices.
"""
function elapsed(f::F, device::AbstractCPUDevice, args...; kwargs...) where {F}
    Base.@elapsed begin
        f(args...; kwargs...)
    end
end

"""
    ClimaComms.sync(f, device, args...; kwargs...)

Device-flexible version of `@sync`; functional form of [`@sync`](@ref).

Calls
```julia
@sync f(args...; kwargs...)
```
for CPU devices and
```julia
CUDA.@sync f(args...; kwargs...)
```
for CUDA devices.

An example use-case of this might be:
```julia
BenchmarkTools.@benchmark begin
    if ClimaComms.device() isa ClimaComms.CUDADevice
        CUDA.@sync begin
            launch_cuda_kernels_or_spawn_tasks!(...)
        end
    elseif ClimaComms.device() isa ClimaComms.CPUMultiThreading
        Base.@sync begin
            launch_cuda_kernels_or_spawn_tasks!(...)
        end
    end
end
```

If the CPU version of the above example does not leverage
spawned tasks (which require using `Base.sync` or `Threads.wait`
to synchronize), then you may want to simply use [`device_sync`](@ref).
"""
function sync(f::F, ::AbstractCPUDevice, args...; kwargs...) where {F}
    Base.@sync begin
        f(args...; kwargs...)
    end
end

"""
    ClimaComms.device_sync(f, device, args...; kwargs...)

Device-flexible version of `CUDA.@sync`; functional form of
[`@device_sync`](@ref).

Calls
```julia
f(args...; kwargs...)
```
for CPU devices and
```julia
CUDA.@sync f(args...; kwargs...)
```
for CUDA devices.
"""
function device_sync(f::F, ::AbstractCPUDevice, args...; kwargs...) where {F}
    f(args...; kwargs...)
end

"""
    ClimaComms.cuda_sync(f, device, args...; kwargs...)

Deprecated; use [`device_sync`](@ref).
"""
function cuda_sync(f::F, device::AbstractDevice, args...; kwargs...) where {F}
    Base.depwarn(
        "`ClimaComms.cuda_sync` and `ClimaComms.@cuda_sync` are deprecated; use `ClimaComms.device_sync` and `ClimaComms.@device_sync` instead.",
        :cuda_sync,
    )
    return device_sync(f, device, args...; kwargs...)
end

"""
    ClimaComms.allowscalar(f, device, args...; kwargs...)

Device-flexible version of `CUDA.@allowscalar`.

Lowers to
```julia
f(args...)
```
for CPU devices and
```julia
CUDA.@allowscalar f(args...)
```
for CUDA devices.

This is usefully written with closures via
```julia
allowscalar(device) do
    f()
end
```
"""
allowscalar(f, ::AbstractCPUDevice, args...; kwargs...) = f(args...; kwargs...)

# ==============================================================================
# Device-flexible macros
# ==============================================================================

"""
    @time device expr

Device-flexible `@time`.

Lowers to
```julia
@time expr
```
for CPU devices and
```julia
CUDA.@time expr
```
for CUDA devices.
"""
macro time(device, expr)
    __CC__ = ClimaComms
    return :($__CC__.time(() -> $(esc(expr)), $(esc(device))))
end

"""
    @sync device expr

Device-flexible `@sync`.

Lowers to
```julia
@sync expr
```
for CPU devices and
```julia
CUDA.@sync expr
```
for CUDA devices.

An example use-case of this might be:
```julia
BenchmarkTools.@benchmark begin
    if ClimaComms.device() isa ClimaComms.CUDADevice
        CUDA.@sync begin
            launch_cuda_kernels_or_spawn_tasks!(...)
        end
    elseif ClimaComms.device() isa ClimaComms.CPUMultiThreading
        Base.@sync begin
            launch_cuda_kernels_or_spawn_tasks!(...)
        end
    end
end
```

If the CPU version of the above example does not leverage
spawned tasks (which require using `Base.sync` or `Threads.wait`
to synchronize), then you may want to simply use [`@device_sync`](@ref).
"""
macro sync(device, expr)
    __CC__ = ClimaComms
    return :($__CC__.sync(() -> $(esc(expr)), $(esc(device))))
end

"""
    @device_sync device expr

Device-flexible `CUDA.@sync`.

Lowers to
```julia
expr
```
for CPU devices and
```julia
CUDA.@sync expr
```
for CUDA devices.
"""
macro device_sync(device, expr)
    __CC__ = ClimaComms
    return :($__CC__.device_sync(() -> $(esc(expr)), $(esc(device))))
end

"""
    @cuda_sync device expr

Deprecated; use [`@device_sync`](@ref).
"""
macro cuda_sync(device, expr)
    __CC__ = ClimaComms
    return :($__CC__.cuda_sync(() -> $(esc(expr)), $(esc(device))))
end

"""
    @elapsed device expr

Device-flexible `@elapsed`.

Lowers to
```julia
@elapsed expr
```
for CPU devices and
```julia
CUDA.@elapsed expr
```
for CUDA devices.
"""
macro elapsed(device, expr)
    __CC__ = ClimaComms
    return :($__CC__.elapsed(() -> $(esc(expr)), $(esc(device))))
end

"""
    @assert device cond [text]

Device-flexible `@assert`.

Lowers to
```julia
@assert cond [text]
```
for CPU devices and
```julia
CUDA.@cuassert cond [text]
```
for CUDA devices. On a Metal device, `text` is not evaluated, and a failed
assertion in a kernel throws a `KernelException` on the host at the next
synchronization.
"""
macro assert(device, cond, text = nothing)
    text_func = isnothing(text) ? nothing : :(() -> $(esc(text)))
    return :($assert($(esc(device)), () -> $(esc(cond)), $text_func))
end

"""
    ClimaComms.assert(device, cond, text)

Evaluate the thunks `cond` and `text` in a device-appropriate assertion.
Called from [`@assert`](@ref); the GPU methods are defined in the backend
extensions, and the Metal method does not evaluate `text`.
"""
assert(::AbstractCPUDevice, cond::C, text::T) where {C, T} =
    isnothing(text) ? (Base.@assert cond()) : (Base.@assert cond() text())

# ==============================================================================
# Threaded loops: @threaded, threaded, and run_threaded
# ==============================================================================

"""
    @threaded [device] [coarsen=...] [block_size=...] for ... end

Device-flexible generalization of `Threads.@threads`, which distributes the
iterations of a for-loop across multiple threads, with the option to control
thread coarsening and GPU kernel configuration. Coarsening makes each thread
evaluate more than one iteration of the loop, which can improve performance by
reducing the runtime overhead of launching additional threads (though too much
coarsening worsens performance because it reduces parallelization). The `device`
is either inferred by calling `ClimaComms.device()`, or it can be specified
manually, with the following device-dependent behavior:

 - When `device` is a `CPUSingleThreaded()`, the loop is evaluated as-is. This
   avoids the runtime overhead of calling `Threads.@threads` with a single
   thread, and, when the device type is statically inferrable, it also avoids
   compilation overhead.

 - When `device` is a `CPUMultiThreaded()`, the loop is passed to
   `Threads.@threads`. This supports three different kinds of "schedulers" for
   determining how many iterations of the loop to evaluate in each thread:
     1) (default) a "dynamic" scheduler that changes the number of iterations as
        new threads are launched,
     2) a "static" scheduler that evaluates a fixed number of iterations per
        thread, and
     3) a "greedy" scheduler that uses a small number of threads, continuously
        evaluating iterations in each thread until the loop is completed (only
        available as of Julia 1.11).
   Setting `coarsen` to `:dynamic` or `:greedy` launches threads with those
   schedulers. Setting it to `:static` or an integer value launches threads with
   static scheduling (using `:static` is similar to using `1`, but slightly more
   performant). To read more about multi-threading, see the documentation for
   [`Threads.@threads`](https://docs.julialang.org/en/v1/base/multi-threading/#Base.Threads.@threads).

 - When `device` is an `AbstractGPUDevice`, the loop is compiled into a GPU
   kernel and launched without waiting for it to finish; use
   [`@device_sync`](@ref) to wait for it. Because the iterations of each thread
   are fixed when the kernel is launched, only static scheduling can be used.
   Setting `coarsen` to any symbol causes each thread to evaluate a single
   iteration (default), and setting it to an integer value causes each thread to
   evaluate that number of iterations (the default is similar to using `1`, but
   slightly more performant). If the total number of iterations in the loop is
   extremely large, the specified coarsening may require more threads than can
   be simultaneously launched on the GPU, in which case the amount of
   coarsening is automatically increased.

   An iterator that cannot be constructed on GPU host devices, such as a range
   whose bounds are stored in device-side arrays, must be annotated with a `\$`
   symbol; e.g., `@threaded for i in \$(i_min[]:i_max[]) ... end`. Since the
   iterator is only constructed after the kernel has been launched, the launch
   configuration is chosen independently of the iterator's size. This is similar
   to the "greedy" scheduler available on CPUs, though GPU threads are still
   assigned a fixed number of iterations once the iterator has been constructed.

   The optional argument `block_size` is also available for manually specifying
   the size of each block on a GPU. With the default value of `:auto`, the
   backend chooses the number of threads in each block: on a `CUDADevice`, the
   largest value that permits a high GPU "occupancy" (the number of active
   thread warps in each multiprocessor executing the kernel), and on a
   `MetalDevice`, the largest multiple of the SIMD width for which the loop
   launches at least a fixed number of blocks for each GPU core, if the loop
   has enough iterations. An integer can be used instead of `:auto` to override
   this default. If the specified value exceeds the total number of threads, it
   is automatically decreased to avoid idle threads. If it exceeds the number of
   threads in a block that the kernel allows, the launch throws an error.

Any iterator with methods for `firstindex`, `length`, and `getindex` can be used
in a `@threaded` loop. All lazy iterators from `Base` and `Base.Iterators`, such
as `zip`, `enumerate`, `Iterators.product`, and generator expressions, are also
compatible with `@threaded`. (Although these iterators do not define methods for
`getindex`, they are automatically modified by `threadable` to support
`getindex`.) Using multiple iterators with `@threaded` is equivalent to looping
over a single `Iterators.product`, with the innermost iterator of the loop
appearing first in the product, and the outermost iterator appearing last.

!!! note
    When a value in the body of the loop has a type that cannot be inferred
    by the compiler, an `InvalidIRError` will be thrown during compilation
    for a `CUDADevice()`. In particular, global variables are not
    inferrable, so `@threaded` must be wrapped in a function whenever it is
    used in the REPL:

```julia-repl
julia> a = CUDA.CuArray{Int}(undef, 100); b = similar(a);

julia> threaded_copyto!(a, b) = ClimaComms.@threaded for i in axes(a, 1)
           a[i] = b[i]
       end
threaded_copyto! (generic function with 1 method)

julia> threaded_copyto!(a, b)

julia> ClimaComms.@threaded for i in axes(a, 1)
           a[i] = b[i]
       end
ERROR: InvalidIRError: ...
```

Moreover, type variables are not inferrable across function boundaries, so types
used in a threaded loop cannot be precomputed before the loop:

```julia-repl
julia> threaded_add_epsilon!(a) = ClimaComms.@threaded for i in axes(a, 1)
           FT = eltype(a)
           a[i] += eps(FT)
       end
threaded_add_epsilon! (generic function with 1 method)

julia> threaded_add_epsilon!(a)

julia> function threaded_add_epsilon!(a)
           FT = eltype(a)
           ClimaComms.@threaded for i in axes(a, 1)
               a[i] += eps(FT)
           end
       end
threaded_add_epsilon! (generic function with 1 method)

julia> threaded_add_epsilon!(a)
ERROR: InvalidIRError: ...
```

To fix other kinds of inference issues on GPUs, especially ones brought about by
indexing into iterators with nonuniform element types, see
[`UnrolledUtilities.jl`](https://github.com/CliMA/UnrolledUtilities.jl).
"""
macro threaded(args...)
    usage_string = "Usage: @threaded [device] [coarsen=...] [block_size=...] for ... end"
    (device_and_kwarg_exprs..., loop_block_expr) = args

    if all(expr -> Meta.isexpr(expr, :(=)), device_and_kwarg_exprs)
        device_expr = :($ClimaComms.device())
        kwarg_exprs = device_and_kwarg_exprs
    elseif all(expr -> Meta.isexpr(expr, :(=)), device_and_kwarg_exprs[2:end])
        (device_expr, kwarg_exprs...) = device_and_kwarg_exprs
    else
        throw(ArgumentError(usage_string))
    end
    for kwarg_expr in kwarg_exprs
        if kwarg_expr.args[2] isa QuoteNode
            kwarg_expr.args[2] = :(Val($(kwarg_expr.args[2])))
        end
    end

    loop_expr = if Meta.isexpr(loop_block_expr, :for)
        loop_block_expr
    elseif (
        Meta.isexpr(loop_block_expr, :block) &&
        length(loop_block_expr.args) == 2 &&
        Meta.isexpr(loop_block_expr.args[2], :for)
    )
        loop_block_expr.args[2]
    else
        throw(ArgumentError(usage_string))
    end
    (var_and_itr_expr, loop_body) = loop_expr.args

    # Parse iterators that are annotated with $ symbols as function definitions,
    # then drop the annotations from the original loop expression.
    itr_expr(expr) = Meta.isexpr(expr, :$) ? :(() -> $(expr.args[1])) : expr
    single_cpu_itr_expr(expr) = Meta.isexpr(expr, :$) ? expr.args[1] : expr
    if Meta.isexpr(var_and_itr_expr, :(=))
        var_exprs = Any[var_and_itr_expr.args[1]]
        itr_exprs = Any[itr_expr(var_and_itr_expr.args[2])]
        var_and_itr_expr.args[2] = single_cpu_itr_expr(var_and_itr_expr.args[2])
    elseif (
        Meta.isexpr(var_and_itr_expr, :block) &&
        all(expr -> Meta.isexpr(expr, :(=)), var_and_itr_expr.args)
    )
        # Reverse the order of iterators to match standard for-loop behavior
        # (for-loops go from outermost iterator to innermost iterator, whereas
        # Iterators.product goes from innermost iterator to outermost iterator).
        reversed_exprs = reverse(var_and_itr_expr.args)
        var_exprs = Base.mapany(expr -> expr.args[1], reversed_exprs)
        itr_exprs = Base.mapany(expr -> itr_expr(expr.args[2]), reversed_exprs)
        for expr in var_and_itr_expr.args
            expr.args[2] = single_cpu_itr_expr(expr.args[2])
        end
    else
        throw(ArgumentError("Invalid for-loop expression: $var_and_itr_expr"))
    end

    # Improve latency by inlining the loop on single-threaded CPU devices.
    return quote
        device = $(esc(device_expr))
        device isa CPUSingleThreaded ? $(esc(loop_expr)) :
        threaded(
            ($(Base.mapany(esc, var_exprs)...),) -> $(esc(loop_body)),
            device,
            $(Base.mapany(esc, itr_exprs)...);
            $(Base.mapany(esc, kwarg_exprs)...),
        )
    end
end

"""
    ClimaComms.threaded(f, device, itrs...; kwargs...)

Functional form of [`@threaded`](@ref). If there are `n` iterators and `f`
is a function of `n` arguments, the `threaded` function is similar to

```julia
@threaded device [kwargs...] for xₙ in itrs[n], ..., x₂ in itrs[2], x₁ in itrs[1]
    f(x₁, x₂, ..., xₙ)
end
```

On single-threaded CPU devices, the `@threaded` macro inlines the for-loop
without any intermediate function calls, so that it has a lower latency than the
`threaded` function. On other devices, the only difference between the macro and
the function is that keyword argument symbols like `:dynamic` and `:auto` must
be wrapped in `Val`s for the function.
"""
function threaded(f::F, device, itrs...; kwargs...) where {F}
    is_func = Base.Fix2(isa, Function)
    product_itr =
        all(!is_func, itrs) ? Iterators.product(itrs...) :
        () -> Iterators.product(map(itr -> is_func(itr) ? itr() : itr, itrs)...)
    threaded(splat(f), device, product_itr; kwargs...)
end

threaded(
    f::F,
    device,
    itr::I;
    coarsen = Val(:dynamic),
    block_size = Val(:auto),
) where {F, I} =
    run_threaded(f, device, coarsen, threadable(device, itr); block_size)

"""
    ClimaComms.run_threaded(f, device, coarsen, itr; block_size)

Evaluate `f` on every item of `itr`, distributed across threads according
to the `device` and the `coarsen` scheduler.

Called from [`threaded`](@ref) after the iterator has been made indexable
by [`threadable`](@ref). The methods for an [`AbstractGPUDevice`](@ref) call the
functions that the extension of its backend defines.
"""
run_threaded(f::F, device::AbstractCPUDevice, coarsen, itr; _...) where {F} =
    run_threaded(f, device, coarsen, itr)

run_threaded(f::F, ::CPUSingleThreaded, _, itr) where {F} =
    for item in itr
        f(item)
    end

run_threaded(f::F, ::CPUMultiThreaded, ::Val{:dynamic}, itr) where {F} =
    Threads.@threads :dynamic for item in itr
        f(item)
    end

run_threaded(f::F, ::CPUMultiThreaded, ::Val{:static}, itr) where {F} =
    Threads.@threads :static for item in itr
        f(item)
    end

@static if VERSION >= v"1.11"
    run_threaded(f::F, ::CPUMultiThreaded, ::Val{:greedy}, itr) where {F} =
        Threads.@threads :greedy for item in itr
            f(item)
        end
end

# Fallback for scheduler symbols with no matching method; without it, the
# keyword-stripping method above re-dispatches to itself and overflows the
# stack.
run_threaded(f::F, ::CPUMultiThreaded, coarsen, itr) where {F} =
    throw(
        ArgumentError(
            "Invalid `coarsen` value: $(coarsen isa Val ? coarsen : repr(coarsen)). " *
            "Expected `:dynamic`, `:static`, `:greedy` (requires Julia 1.11 " *
            "or greater), or a positive `Int`.",
        ),
    )

function run_threaded(
    f::F,
    ::CPUMultiThreaded,
    items_in_thread::Int,
    itr,
) where {F}
    items_in_thread > 0 || throw(ArgumentError("`coarsen` is not positive"))
    n_items = length(itr)
    Threads.@threads :static for thread_index in 1:cld(n_items, items_in_thread)
        first_item_index = items_in_thread * (thread_index - 1) + 1
        last_item_index = items_in_thread * thread_index
        for item_index in first_item_index:min(last_item_index, n_items)
            @inbounds f(itr[firstindex(itr) + item_index - 1])
        end
    end
end

"""
    ClimaComms.compile_kernel(device::AbstractGPUDevice, f)

Compile the function `f`, which takes no arguments, into a kernel for the
`device` without launching it.
"""
function compile_kernel end

"""
    ClimaComms.launch_kernel(device::AbstractGPUDevice, kernel, blocks, threads_in_block)

Launch a `kernel` from [`compile_kernel`](@ref) on `blocks` blocks of
`threads_in_block` threads each, without waiting for it to finish. Throw an
error if `threads_in_block` exceeds the number of threads in a block that the
`kernel` allows.
"""
function launch_kernel end

"""
    ClimaComms.max_blocks_in_kernel(device::AbstractGPUDevice, kernel)

Return the largest number of blocks with which the `kernel` can be launched,
as a positive integer.
"""
function max_blocks_in_kernel end

"""
    ClimaComms.max_active_blocks(device::AbstractGPUDevice, kernel, threads_in_block)

Return the largest number of blocks that can simultaneously be active for the
`kernel`, given the number of threads in each block.
"""
function max_active_blocks end

"""
    ClimaComms.max_threads_in_block(device::AbstractGPUDevice, kernel, block_size, [n_threads])

Return the number of threads in each block of a launch of the `kernel`, as a
positive `Int`, for a loop that needs `n_threads` threads; if `n_threads` is
smaller, the launch has one block of `n_threads` threads. The argument
`block_size` is that of [`@threaded`](@ref), either an `Int` or `Val(:auto)`.
For an `Int`, the result is `block_size`. The extension of each GPU backend
defines the method for `Val(:auto)`.
"""
max_threads_in_block(device::AbstractGPUDevice, kernel, block_size, n_threads) =
    max_threads_in_block(device, kernel, block_size)

max_threads_in_block(device::AbstractGPUDevice, kernel, block_size::Int) =
    block_size

"""
    ClimaComms.thread_index_in_kernel(device::AbstractGPUDevice)

Return the index of the calling thread as an `Int` between 1 and
[`threads_in_kernel`](@ref). Called from device code.
"""
function thread_index_in_kernel end

"""
    ClimaComms.threads_in_kernel(device::AbstractGPUDevice)

Return the number of threads in the kernel being executed by the calling thread
as an `Int`. Called from device code.
"""
function threads_in_kernel end

function run_threaded(
    f::F,
    device::AbstractGPUDevice,
    ::Val,
    itr_func::I;
    block_size,
) where {F, I <: Function}
    function call_f_from_thread()
        itr = itr_func()
        item_indices =
            thread_index_in_kernel(device):threads_in_kernel(device):length(itr)
        for item_index in item_indices
            @inbounds f(itr[firstindex(itr) + item_index - 1])
        end
        return nothing
    end
    kernel = compile_kernel(device, call_f_from_thread)
    threads_in_block = max_threads_in_block(device, kernel, block_size)
    blocks = max_active_blocks(device, kernel, threads_in_block)
    launch_kernel(device, kernel, blocks, threads_in_block)
end

function run_threaded(
    f::F,
    device::AbstractGPUDevice,
    ::Val,
    itr;
    block_size,
) where {F}
    n_items = length(itr)
    n_items > 0 || return nothing

    function call_f_from_thread()
        item_index = thread_index_in_kernel(device)
        item_index <= n_items &&
            @inbounds f(itr[firstindex(itr) + item_index - 1])
        return nothing
    end
    kernel = compile_kernel(device, call_f_from_thread)
    max_blocks = max_blocks_in_kernel(device, kernel)
    threads_limit = max_threads_in_block(device, kernel, block_size, n_items)

    # If there are too many items, coarsen by the smallest possible amount.
    n_items <= max_blocks * threads_limit ||
        return run_threaded(f, device, 1, itr; block_size)

    threads_in_block = min(threads_limit, n_items)
    blocks = cld(n_items, threads_in_block)
    launch_kernel(device, kernel, blocks, threads_in_block)
end

function run_threaded(
    f::F,
    device::AbstractGPUDevice,
    min_items_in_thread::Int,
    itr;
    block_size,
) where {F}
    min_items_in_thread > 0 || throw(ArgumentError("`coarsen` is not positive"))
    n_items = length(itr)
    n_items > 0 || return nothing

    function call_f_from_thread()
        item_indices =
            thread_index_in_kernel(device):threads_in_kernel(device):n_items
        for item_index in item_indices
            @inbounds f(itr[firstindex(itr) + item_index - 1])
        end
        return nothing
    end
    kernel = compile_kernel(device, call_f_from_thread)
    max_blocks = max_blocks_in_kernel(device, kernel)
    max_required_threads = cld(n_items, min_items_in_thread)
    threads_limit =
        max_threads_in_block(device, kernel, block_size, max_required_threads)

    # If there are too many items to use the specified coarsening, increase it
    # by the smallest possible amount.
    items_in_thread =
        max_required_threads <= max_blocks * threads_limit ?
        min_items_in_thread : cld(n_items, max_blocks * threads_limit)

    threads_in_block = min(threads_limit, max_required_threads)
    blocks = cld(n_items, items_in_thread * threads_in_block)
    launch_kernel(device, kernel, blocks, threads_in_block)
end

# ==============================================================================
# Threadable iterator wrappers
# ==============================================================================

"""
    ClimaComms.threadable(device, itr)

Return a version of the iterator `itr` that can be used in a
[`@threaded`](@ref) loop; either `itr` itself or a
[`ThreadableWrapper`](@ref) of `itr`.
"""
threadable(_, itr) = itr

# On CPUs, iterators are constructed as soon as they are passed to threadable.
# On GPUs, iterators can remain un-constructed until the kernel gets launched,
# and once inside the kernel they are passed to threadable with a CPU device
# (avoiding Base.multiplicativeinverse, which breaks GPU kernel compilation).
threadable(device::AbstractCPUDevice, itr_func::I) where {I <: Function} =
    threadable(device, itr_func())
threadable(device::AbstractGPUDevice, itr_func::I) where {I <: Function} =
    () -> threadable(CPUSingleThreaded(), itr_func())

"""
    ThreadableWrapper

Wrapper for an iterator from `Base` or `Iterators` that can be used in
`@threaded`, with methods for `firstindex`, `length`, and `getindex`. The
`getindex` method only supports linear indices between `firstindex` and
`firstindex + length - 1`. For the `ThreadableWrapper` of `Iterators.product`,
`getindex` converts each linear index to a Cartesian index using regular integer
division on CPUs and `Base.multiplicativeinverse` on GPUs.
"""
abstract type ThreadableWrapper end
Base.firstindex(::ThreadableWrapper) = 1
Base.iterate(wrapper::ThreadableWrapper, state = 1) =
    state > length(wrapper) ? nothing : (wrapper[state], state + 1)

struct ThreadableGenerator{F, I} <: ThreadableWrapper
    f::F
    itr::I
end
Adapt.@adapt_structure ThreadableGenerator
threadable(device, (; f, iter)::Base.Generator) =
    ThreadableGenerator(f, threadable(device, iter))
Base.length((; itr)::ThreadableGenerator) = length(itr)
Base.@propagate_inbounds Base.getindex(
    (; f, itr)::ThreadableGenerator,
    i::Integer,
) = f(itr[firstindex(itr) + i - 1])

struct ThreadableReverse{I} <: ThreadableWrapper
    itr::I
end
Adapt.@adapt_structure ThreadableReverse
threadable(device, (; itr)::Iterators.Reverse) =
    ThreadableReverse(threadable(device, itr))
Base.length((; itr)::ThreadableReverse) = length(itr)
Base.@propagate_inbounds Base.getindex((; itr)::ThreadableReverse, i::Integer) =
    itr[firstindex(itr) + length(itr) - i]

struct ThreadableEnumerate{I} <: ThreadableWrapper
    itr::I
end
Adapt.@adapt_structure ThreadableEnumerate
threadable(device, (; itr)::Iterators.Enumerate) =
    ThreadableEnumerate(threadable(device, itr))
Base.length((; itr)::ThreadableEnumerate) = length(itr)
Base.@propagate_inbounds Base.getindex(
    (; itr)::ThreadableEnumerate,
    i::Integer,
) = (i, itr[firstindex(itr) + i - 1])

struct ThreadableZip{I} <: ThreadableWrapper
    itrs::I
end
Adapt.@adapt_structure ThreadableZip
threadable(device, (; is)::Iterators.Zip) =
    ThreadableZip(map(itr -> threadable(device, itr), is))
Base.length((; itrs)::ThreadableZip) = minimum(length, itrs)
Base.@propagate_inbounds Base.getindex((; itrs)::ThreadableZip, i::Integer) =
    map(itr -> itr[firstindex(itr) + i - 1], itrs)

struct ThreadableProduct{I, D} <: ThreadableWrapper
    itrs::I
    divisors::D
end
Adapt.@adapt_structure ThreadableProduct
function threadable(device, (; iterators)::Iterators.ProductIterator)
    itrs = map(itr -> threadable(device, itr), iterators)
    divisors = reverse(cumprod((1, map(length, itrs[1:(end - 1)])...)))
    device_optimized_divisors =
        device isa AbstractCPUDevice ? divisors :
        map(Base.multiplicativeinverse, divisors) # Avoid Int division on GPUs.
    return ThreadableProduct(itrs, device_optimized_divisors)
end
Base.length((; itrs)::ThreadableProduct) = prod(length, itrs)
Base.@propagate_inbounds function Base.getindex(
    (; itrs, divisors)::ThreadableProduct,
    i::Integer,
)
    reversed_offset_remainder_pairs =
        accumulate(divisors; init = (0, i - 1)) do (_, remainder), divisor
            divrem(remainder, divisor)
        end
    offsets = map(first, reverse(reversed_offset_remainder_pairs))
    return map((itr, offset) -> itr[firstindex(itr) + offset], itrs, offsets)
end

struct ThreadableFlatten{I, O} <: ThreadableWrapper
    itrs::I
    offsets::O
end
Adapt.@adapt_structure ThreadableFlatten
function threadable(device, (; it)::Iterators.Flatten)
    itrs = map(itr -> threadable(device, itr), it)
    offsets = cumsum((0, map(length, itrs[1:(end - 1)])...))
    return ThreadableFlatten(itrs, offsets)
end
Base.length((; itrs)::ThreadableFlatten) = sum(length, itrs)
Base.@propagate_inbounds function Base.getindex(
    (; itrs, offsets)::ThreadableFlatten,
    i::Integer,
)
    # TODO: Implement binary search (searchsortedfirst doesn't work for tuples).
    n = 0
    while n < length(offsets) && i > offsets[n + 1]
        n += 1
    end
    return itrs[n][firstindex(itrs[n]) - offsets[n] + i - 1]
end

struct ThreadablePartition{I} <: ThreadableWrapper
    itr::I
    partition_size::Int
end
Adapt.@adapt_structure ThreadablePartition
threadable(device, (; c, n)::Iterators.PartitionIterator) =
    ThreadablePartition(threadable(device, c), n)
Base.length((; itr, partition_size)::ThreadablePartition) =
    cld(length(itr), partition_size)
Base.@propagate_inbounds function Base.getindex(
    (; itr, partition_size)::ThreadablePartition,
    i::Integer,
)
    first_index_in_partition = firstindex(itr) + (i - 1) * partition_size
    last_index_in_partition =
        firstindex(itr) + min(i * partition_size, length(itr)) - 1
    return (itr[i] for i in first_index_in_partition:last_index_in_partition)
end

# TODO: Check whether conversion of every Int to Int32 improves GPU performance.

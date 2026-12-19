using Test
using ClimaComms
ClimaComms.@import_required_backends

context = ClimaComms.context()
pid, nprocs = ClimaComms.init(context)
device = ClimaComms.device(context)
AT = ClimaComms.array_type(device)
FTs = ClimaComms.supports_float64(device) ? (Float32, Float64) : (Float32,)
FT = last(FTs)

if ClimaComms.iamroot(context)
    @info "Running test" context device AT
end

if haskey(ENV, "CLIMACOMMS_TEST_DEVICE")
    if ENV["CLIMACOMMS_TEST_DEVICE"] == "CPU"
        @test device isa ClimaComms.AbstractCPUDevice
    elseif ENV["CLIMACOMMS_TEST_DEVICE"] == "CPUSingleThreaded"
        @test device isa ClimaComms.CPUSingleThreaded
    elseif ENV["CLIMACOMMS_TEST_DEVICE"] == "CPUMultiThreaded"
        @test device isa ClimaComms.CPUMultiThreaded
    elseif ENV["CLIMACOMMS_TEST_DEVICE"] == "CUDA"
        @test device isa ClimaComms.CUDADevice
    elseif ENV["CLIMACOMMS_TEST_DEVICE"] == "Metal"
        @test device isa ClimaComms.MetalDevice
    end
end

using SafeTestsets
@safetestset "macro hygiene" begin
    include("hygiene.jl")
end

if context isa ClimaComms.MPICommsContext
    graph_opt_list = [(; persistent = true), (; persistent = false)]
else
    graph_opt_list = [()]
end
@testset "tree test $graph_opt" for graph_opt in graph_opt_list
    for FT in FTs
        # every process communicates with the root
        if ClimaComms.iamroot(context)
            # send 2*n items to the nth pid, receive 3*n
            sendpids = collect(2:nprocs)
            sendlengths = [2 * dest for dest in sendpids]
            sendarray = AT(fill(zero(FT), (2, sum(sendpids))))
            recvpids = collect(2:nprocs)
            recvlengths = [3 * dest for dest in recvpids]
            recvarray = AT(fill(zero(FT), (3, sum(recvpids))))
        else
            # send 3*pid items to the 1st pid, receive 2*pid
            sendpids = [1]
            sendlengths = [3 * pid]
            sendarray = AT(fill(zero(FT), (3, pid)))
            recvpids = [1]
            recvlengths = [2 * pid]
            recvarray = AT(fill(zero(FT), (2, pid)))
        end
        graph_context = ClimaComms.graph_context(
            context,
            sendarray,
            sendlengths,
            sendpids,
            recvarray,
            recvlengths,
            recvpids;
            graph_opt...,
        )

        # 1) fill buffers with pid
        fill!(sendarray, FT(pid))

        ClimaComms.start(graph_context)
        ClimaComms.progress(graph_context)
        ClimaComms.finish(graph_context)

        if ClimaComms.iamroot(context)
            offset = 0
            for s in 2:nprocs
                @test all(
                    ==(FT(s)),
                    view(recvarray, :, (offset + 1):(offset + s)),
                )
                offset += s
            end
        else
            @test all(==(FT(1)), recvarray)
        end

        # 2) send everything back
        if ClimaComms.iamroot(context)
            sendarray .= view(recvarray, 1:2, :)
        else
            sendarray .= FT(1)
        end

        ClimaComms.start(graph_context)
        ClimaComms.progress(graph_context)
        ClimaComms.finish(graph_context)

        @test all(==(FT(pid)), recvarray)
    end
end

@testset "linear test $graph_opt" for graph_opt in graph_opt_list
    for FT in FTs
        # send 2 values up
        if pid < nprocs
            sendpids = Int[pid + 1]
            sendlengths = Int[2]
            sendarray = AT(fill(zero(FT), (2,)))
        else
            sendpids = Int[]
            sendlengths = Int[]
            sendarray = AT(fill(zero(FT), (0,)))
        end
        if pid > 1
            recvpids = Int[pid - 1]
            recvlengths = Int[2]
            recvarray = AT(fill(zero(FT), (2,)))
        else
            recvpids = Int[]
            recvlengths = Int[]
            recvarray = AT(fill(zero(FT), (0,)))
        end
        graph_context = ClimaComms.graph_context(
            context,
            sendarray,
            sendlengths,
            sendpids,
            recvarray,
            recvlengths,
            recvpids;
            graph_opt...,
        )

        # 1) send pid
        if pid < nprocs
            sendarray .= FT(pid)
        end
        ClimaComms.start(graph_context)
        ClimaComms.progress(graph_context)
        ClimaComms.finish(graph_context)

        if pid > 1
            @test all(==(FT(pid - 1)), recvarray)
        end

        # 2) send next
        if 1 < pid < nprocs
            sendarray .= recvarray
        end

        ClimaComms.start(graph_context)
        ClimaComms.progress(graph_context)
        ClimaComms.finish(graph_context)

        if pid > 2
            @test all(==(FT(pid - 2)), recvarray)
        end
    end
end

@testset "gather" begin
    for FT in FTs
        local_array = AT(fill(FT(pid), (3, pid)))
        gathered = ClimaComms.gather(context, local_array)
        if ClimaComms.iamroot(context)
            @test gathered isa AT
            @test gathered ==
                  AT(reduce(hcat, [fill(FT(i), (3, i)) for i in 1:nprocs]))
        else
            @test isnothing(gathered)
        end
    end
end

@testset "reduce/reduce!/allreduce" begin
    for FT in FTs
        pidsum = div(nprocs * (nprocs + 1), 2)

        sendrecvbuf = AT(fill(FT(pid), 3))
        ClimaComms.allreduce!(context, sendrecvbuf, +)
        @test sendrecvbuf == AT(fill(FT(pidsum), 3))

        sendrecvbuf = AT(fill(FT(pid), 3))
        ClimaComms.reduce!(context, sendrecvbuf, +)
        if ClimaComms.iamroot(context)
            @test sendrecvbuf == AT(fill(FT(pidsum), 3))
        end

        sendbuf = AT(fill(FT(pid), 2))
        recvbuf = AT(zeros(FT, 2))
        ClimaComms.reduce!(context, sendbuf, recvbuf, +)
        if ClimaComms.iamroot(context)
            @test recvbuf == AT(fill(FT(pidsum), 2))
        end

        sendbuf = AT(fill(FT(pid), 2))
        recvbuf = AT(zeros(FT, 2))
        ClimaComms.allreduce!(context, sendbuf, recvbuf, +)
        @test recvbuf == AT(fill(FT(pidsum), 2))

        recvval = ClimaComms.allreduce(context, FT(pid), +)
        @test recvval == FT(pidsum)

        recvval = ClimaComms.reduce(context, FT(pid), +)
        if ClimaComms.iamroot(context)
            @test recvval == FT(pidsum)
        end
    end
end

@testset "bcast" begin
    @test ClimaComms.bcast(context, ClimaComms.iamroot(context))
    @test ClimaComms.bcast(context, pid) == 1
    @test ClimaComms.bcast(context, "root pid is $pid") == "root pid is 1"
    @test ClimaComms.bcast(context, AT(fill(Float32(pid), 3))) ==
          AT(fill(Float32(1), 3))
    if Float64 in FTs
        @test ClimaComms.bcast(context, AT(fill(Float64(pid), 3))) ==
              AT(fill(Float64(1), 3))
    end
end

include("device_interface.jl")
@testset "device interface" begin
    @test ClimaComms.CUDADevice() isa ClimaComms.AbstractGPUDevice
    @test ClimaComms.MetalDevice() isa ClimaComms.AbstractGPUDevice
    @test !(ClimaComms.CPUSingleThreaded() isa ClimaComms.AbstractGPUDevice)
    @test !ClimaComms.supports_float64(ClimaComms.MetalDevice())
    test_device_interface(device)
    a = ClimaComms.array_type(device)(zeros(Float32, 3))
    message =
        r"`ClimaComms.cuda_sync` and `ClimaComms.@cuda_sync` are deprecated"
    x = @test_deprecated message ClimaComms.cuda_sync(fill!, device, a, 2)
    @test x == ClimaComms.array_type(device)(fill(2.0f0, 3))
    @test_logs macroexpand(
        @__MODULE__,
        :(ClimaComms.@cuda_sync $device nothing),
    )
    x = @test_deprecated message ClimaComms.@cuda_sync device fill!(a, 3)
    @test x == ClimaComms.array_type(device)(fill(3.0f0, 3))
end

if device isa ClimaComms.CUDADevice
    @testset "init changes the L2 granularity" begin
        ext = Base.get_extension(ClimaComms, :ClimaCommsCUDAExt)
        CUDA.limit!(ext.L2_FETCH_GRANULARITY, 64)
        limit = CUDA.limit(ext.L2_FETCH_GRANULARITY)
        ClimaComms.init(context)
        @test CUDA.limit(ext.L2_FETCH_GRANULARITY) ==
              (ClimaComms.OPTIMIZE_DEVICE ? 128 : limit)
    end
end

if device isa ClimaComms.CUDADevice && ClimaComms.OPTIMIZE_DEVICE
    @testset "optimized $FT division by constants" for FT in (Float32, Float64)
        # 1 / 3 is not exact, so the quotients round twice with the override
        divide_by_three(x) = x / 3
        x = FT.(1:1000) ./ 7
        @test x .* (1 / FT(3)) != x ./ 3
        y = CUDA.CuArray(x)
        @test Array(divide_by_three.(y)) == x .* (1 / FT(3))
        # a divisor that is not a constant keeps the IEEE division
        @test Array(y ./ CUDA.CuArray(fill(FT(3), 1000))) == x ./ 3
        # a division of constants is computed when the code is compiled
        scaled_quotient(x) = x * (oftype(x, 2.5) / oftype(x, 3))
        @test Array(scaled_quotient.(y)) == x .* (FT(2.5) / FT(3))
    end

    @testset "optimized $FT powers" for FT in (Float32, Float64)
        power(x, y) = x^y
        x = FT.(1:1000) ./ 7
        y = CUDA.CuArray(x)
        # exp2(p * log2(x)) differs from the accurate power of the CPU
        p = FT(2.5)
        fast = Array(
            FT <: Float32 ? Base.FastMath.pow_fast.(y, p) :
            exp2.(p .* log2.(y)),
        )
        @test fast != x .^ p
        @test Array(power.(y, p)) == fast
        # a power of constants is computed when the code is compiled
        scaled_power(x) = x * oftype(x, 2.5)^oftype(x, 0.7)
        @test Array(scaled_power.(y)) == x .* FT(2.5)^FT(0.7)
        # bases that are not positive keep the accurate power
        bases = CUDA.CuArray(FT[-2, 0, -0.5, 0])
        exponents = CUDA.CuArray(FT[3, 0, 2, 2])
        @test Array(power.(bases, exponents)) == FT[-8, 1, 0.25, 0]
    end

    @testset "optimized Float32 square roots" begin
        x = Float32.(1:1000) ./ 7
        y = CUDA.CuArray(x)
        # the relative error of sqrt.approx.f32 is at most 2^-23, up to two
        # units in the last place
        fast = Array(Base.FastMath.sqrt_fast.(y))
        @test all(abs.(fast .- sqrt.(x)) .<= 2 .* eps.(sqrt.(x)))
        @test Array(sqrt.(y)) == fast
        # a square root of a constant is computed when the code is compiled
        scaled_root(x) = x * sqrt(2.5f0)
        @test Array(scaled_root.(y)) == x .* sqrt(2.5f0)
        # zero, infinity, and NaN keep the IEEE results
        special = Float32[0, -0.0, Inf, NaN]
        @test isequal(Array(sqrt.(CUDA.CuArray(special))), sqrt.(special))
    end
end

if device isa ClimaComms.MetalDevice
    @testset "device_synchronize with a kernel from another task" begin
        function slow_fill!(a, value, device)
            ClimaComms.@threaded device for i in axes(a, 1)
                x = zero(value)
                for _ in 1:2_000_000
                    x = muladd(x, 0.999999f0, 1.0f-7)
                end
                a[i] = value + 0 * x
            end
        end
        a = Metal.MtlArray{Float32, 1, Metal.SharedStorage}(undef, 65536)
        wait(Threads.@spawn slow_fill!(a, 1.0f0, device))
        ClimaComms.device_synchronize(device)
        @test count(==(1), unsafe_wrap(Array, a)) == 65536
    end

    @testset "threadgroups of @threaded" begin
        function write_launch_shape!(groups, simd_widths)
            ClimaComms.@threaded device for i in axes(groups, 1)
                groups[i] = Metal.threadgroups_per_grid().x
                simd_widths[i] = Metal.threads_per_simdgroup()
            end
        end
        # A loop launches at least as many threadgroups as GPU cores, or one
        # threadgroup for each SIMD group of items if there are fewer.
        for n_items in (1024, 65536, 2^20)
            groups = AT{Int32}(undef, n_items)
            simd_widths = AT{Int32}(undef, n_items)
            write_launch_shape!(groups, simd_widths)
            groups, simd_widths = Array(groups), Array(simd_widths)
            @test allequal(groups) && allequal(simd_widths)
            @test first(groups) >=
                  min(Metal.num_gpu_cores(), fld(n_items, first(simd_widths)))
        end
    end
end

@testset "context interface" begin
    # Every context operation must have a method for every context type,
    # including operations that are rarely exercised (issue: `abort` was
    # missing for SingletonCommsContext).
    @test hasmethod(
        ClimaComms.abort,
        Tuple{ClimaComms.SingletonCommsContext, Int},
    )
end

@testset "singleton results do not alias inputs" begin
    # The MPI methods return newly allocated arrays, so the singleton
    # methods must not return the input buffer itself.
    sctx = ClimaComms.SingletonCommsContext(device)
    buf = AT(FT[1, 2, 3])
    @test ClimaComms.allreduce(sctx, buf, +) == buf
    @test ClimaComms.allreduce(sctx, buf, +) !== buf
    @test ClimaComms.reduce(sctx, buf, +) == buf
    @test ClimaComms.reduce(sctx, buf, +) !== buf
    @test ClimaComms.gather(sctx, buf) == buf
    @test ClimaComms.gather(sctx, buf) !== buf
    @test ClimaComms.reduce(sctx, 1.0, +) === 1.0
end

@testset "backend error hints" begin
    # A MethodError for a ClimaComms function called with a CUDADevice /
    # MPICommsContext should hint that the backend package is unloaded.
    # Only meaningful when the extension is not loaded.
    if !ClimaComms.cuda_ext_is_loaded()
        msg = try
            ClimaComms.array_type(ClimaComms.CUDADevice())
        catch e
            sprint(showerror, e)
        end
        @test occursin("CUDA.jl is not loaded", msg)
    end
    if !ClimaComms.metal_ext_is_loaded()
        msg = try
            ClimaComms.array_type(ClimaComms.MetalDevice())
        catch e
            sprint(showerror, e)
        end
        @test occursin("Metal.jl is not loaded", msg)
    end
    if !ClimaComms.mpi_ext_is_loaded()
        msg = try
            ClimaComms.MPICommsContext(device)
        catch e
            sprint(showerror, e)
        end
        @test occursin("MPI.jl is not loaded", msg)
    end
end

@testset "assert_backend_available" begin
    # A hard dependency is always available; a nonexistent package errors
    # with an actionable message.
    @test ClimaComms.assert_backend_available("Adapt", "test") === nothing
    @test_throws ErrorException ClimaComms.assert_backend_available(
        "NonexistentBackend12345",
        "test",
    )
end

@testset "allowscalar" begin
    a = AT(rand(FT, 3))
    local x
    ClimaComms.allowscalar(device) do
        x = a[1]
    end
    device isa ClimaComms.CUDADevice && @test_throws ErrorException a[1]
    @test x == Array(a)[1]
end

@testset "threaded" begin
    a = AT(rand(FT, 100))
    b = AT(rand(FT, 100))

    kernel1!(a, b) = ClimaComms.@threaded for i in axes(a, 1)
        a[i] = b[i]
    end
    kernel1!(a, b)
    @test a == b

    kernel2!(a, b) = ClimaComms.@threaded coarsen = :static for i in axes(a, 1)
        a[i] = 2 * b[i]
    end
    kernel2!(a, b)
    @test a == 2 * b

    kernel3!(a, b) = ClimaComms.@threaded device coarsen = 3 for i in axes(a, 1)
        a[i] = 3 * b[i]
    end
    kernel3!(a, b)
    @test a == 3 * b

    kernel4!(a, b) = ClimaComms.@threaded device coarsen = 400 for i in
                                                                   axes(a, 1)
        a[i] = 4 * b[i]
    end
    kernel4!(a, b)
    @test a == 4 * b

    kernel5!(a, b) = ClimaComms.@threaded block_size = 50 for i in axes(a, 1)
        a[i] = 5 * b[i]
    end
    kernel5!(a, b)
    @test a == 5 * b

    # An unknown scheduler must throw an ArgumentError, not overflow the
    # stack (e.g., `coarsen = :greedy` on Julia < 1.11, or a typo).
    @test_throws ArgumentError ClimaComms.threaded(
        identity,
        ClimaComms.CPUMultiThreaded(),
        1:3;
        coarsen = Val(:bogus),
    )
    @test_throws ArgumentError ClimaComms.threaded(
        identity,
        ClimaComms.CPUMultiThreaded(),
        1:3;
        coarsen = 1.5,
    )
end

@testset "threaded with lazy iterators" begin
    a = AT(rand(FT, 100))
    b = AT(rand(FT, 100))

    kernel1!(a, b) = ClimaComms.@threaded device for (i, b_i) in enumerate(b)
        a[i] = b_i
    end
    kernel1!(a, b)
    @test a == b

    kernel2!(a, b) = ClimaComms.@threaded device begin
        for ((i, b_i), b_i′) in zip(enumerate(b), b)
            a[i] = b_i + b_i′
        end
    end
    kernel2!(a, b)
    @test a == 2 * b

    kernel3!(a, b) = ClimaComms.@threaded device begin
        for (i, b_reversed_i) in enumerate(Iterators.reverse(b))
            a[length(b) - i + 1] = 3 * b_reversed_i
        end
    end
    kernel3!(a, b)
    @test a == 3 * b

    kernel4!(a, b) = ClimaComms.@threaded device begin
        for (i, b_i_times_4) in enumerate(4 * b_i for b_i in b)
            a[i] = b_i_times_4
        end
    end
    kernel4!(a, b)
    @test a == 4 * b

    kernel5!(a, b) = ClimaComms.@threaded device begin
        for (i′, (b_i, i)) in enumerate(Iterators.product(b, axes(a, 1)))
            if i′ == length(b) * (i - 1) + i
                a[i] = 5 * b_i
            end
        end
    end
    kernel5!(a, b)
    @test a == 5 * b

    kernel6!(a, b) = ClimaComms.@threaded device begin
        for (i′, b_i) in enumerate(Iterators.flatten((b, b)))
            i = i′ <= length(b) ? i′ : i′ - length(b)
            if (iseven(i) && i′ <= length(b)) || (isodd(i) && i′ > length(b))
                a[i] = 6 * b_i
            end
        end
    end
    kernel6!(a, b)
    @test a == 6 * b

    kernel7!(a, b) = ClimaComms.@threaded device begin
        for is_and_b_is in Iterators.partition(enumerate(b), 3)
            for (i, b_i) in is_and_b_is
                a[i] = 7 * b_i
            end
        end
    end
    kernel7!(a, b)
    @test a == 7 * b
end

@testset "threaded with multiple iterators" begin
    a = AT(rand(FT, 100, 1000))
    b1 = AT(rand(FT, 100))
    b2 = AT(rand(FT, 1000))

    kernel1!(a, b1, b2) = ClimaComms.@threaded device begin
        for i in axes(a, 1), j in axes(a, 2)
            a[i, j] = b1[i] * b2[j]
        end
    end
    kernel1!(a, b1, b2)
    @test a == b1 * b2'

    kernel2!(a, b1, b2) = ClimaComms.@threaded device begin
        for (i, b1_i) in enumerate(b1), (j, b2_j) in enumerate(b2)
            a[i, j] = 2 * b1_i * b2_j
        end
    end
    kernel2!(a, b1, b2)
    @test a == 2 * b1 * b2'

    kernel3!(a, b1, b2) = ClimaComms.@threaded device begin
        for (i, b1_i) in enumerate(b1), (j, b2_j) in enumerate(b2), b2_j′ in b2
            if b2_j == b2_j′
                a[i, j] = 3 * b1_i * b2_j
            end
        end
    end
    kernel3!(a, b1, b2)
    @test a == 3 * b1 * b2'
end

@testset "threaded with device-side iterators" begin
    a = AT(rand(FT, 100, 1000))
    b1 = AT(rand(FT, 100))
    b2 = AT(rand(FT, 1000))
    i_max = AT([100])

    kernel1!(a, b1, b2) = ClimaComms.@threaded device begin
        for i in $(1:i_max[]), j in axes(a, 2)
            a[i, j] = b1[i] * b2[j]
        end
    end
    kernel1!(a, b1, b2)
    @test a == b1 * b2'

    kernel2!(a, b1, b2) = ClimaComms.@threaded device begin
        for is in $(Iterators.partition(1:i_max[], 3)), j in axes(a, 2)
            for i in is
                a[i, j] = 2 * b1[i] * b2[j]
            end
        end
    end
    kernel2!(a, b1, b2)
    @test a == 2 * b1 * b2'
end

import Adapt
@testset "Adapt" begin
    @test Adapt.adapt(Array, ClimaComms.CUDADevice()) ==
          ClimaComms.CPUSingleThreaded()
    @static if ClimaComms.device() isa ClimaComms.CUDADevice
        @test Adapt.adapt(Array, ClimaComms.CUDADevice()) ==
              ClimaComms.CPUSingleThreaded()
        @test Adapt.adapt(CUDA.CuArray, ClimaComms.CUDADevice()) ==
              ClimaComms.CUDADevice()
        @test Adapt.adapt(CUDA.CuArray, ClimaComms.CPUSingleThreaded()) ==
              ClimaComms.CUDADevice()
    end

    @test Adapt.adapt(Array, ClimaComms.context(ClimaComms.CUDADevice())) ==
          ClimaComms.context(ClimaComms.CPUSingleThreaded())
    @test Adapt.adapt(Array, ClimaComms.MetalDevice()) ==
          ClimaComms.CPUSingleThreaded()
    @static if ClimaComms.device() isa ClimaComms.CUDADevice
        @test Adapt.adapt(Array, ClimaComms.context(ClimaComms.CUDADevice())) ==
              ClimaComms.context(ClimaComms.CPUSingleThreaded())
        @test Adapt.adapt(
            CUDA.CuArray,
            ClimaComms.context(ClimaComms.CUDADevice()),
        ) == ClimaComms.context(ClimaComms.CUDADevice())
        @test Adapt.adapt(
            CUDA.CuArray,
            ClimaComms.context(ClimaComms.CPUSingleThreaded()),
        ) == ClimaComms.context(ClimaComms.CUDADevice())
    end
end

@testset "Logging" begin
    include("logging.jl")
end

include("threaded_benchmark.jl")

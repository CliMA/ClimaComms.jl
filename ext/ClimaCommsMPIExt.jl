module ClimaCommsMPIExt

import Logging
import MPI
import ClimaComms

ClimaComms.MPICommsContext(device = ClimaComms.device()) =
    ClimaComms.MPICommsContext(device, MPI.COMM_WORLD)

function ClimaComms.local_communicator(ctx::ClimaComms.MPICommsContext)
    return MPI.Comm_split_type(
        ctx.mpicomm,
        MPI.COMM_TYPE_SHARED,
        MPI.Comm_rank(ctx.mpicomm),
    )
end

function ClimaComms.local_communicator(
    f::Function,
    ctx::ClimaComms.MPICommsContext,
)
    local_comm = MPI.Comm_split_type(
        ctx.mpicomm,
        MPI.COMM_TYPE_SHARED,
        MPI.Comm_rank(ctx.mpicomm),
    )
    try
        return f(local_comm)
    finally
        MPI.free(local_comm)
    end
end

function ClimaComms.init(ctx::ClimaComms.MPICommsContext)
    if !MPI.Initialized()
        MPI.Init()
        Logging.global_logger(ClimaComms.OnlyRootLogger(ctx))
    end
    # TODO: Generalize this to arbitrary accelerators
    if ClimaComms.device(ctx) isa ClimaComms.CUDADevice
        if !MPI.has_cuda()
            error(
                "MPI implementation is not built with CUDA-aware interface. If your MPI is not OpenMPI, you have to set JULIA_MPI_HAS_CUDA to `true`",
            )
        end
        # assign GPUs based on local rank
        ClimaComms.local_communicator(ctx) do local_comm
            ClimaComms._assign_device(
                ClimaComms.device(ctx),
                MPI.Comm_rank(local_comm),
            )
        end
    end
    ClimaComms.OPTIMIZE_DEVICE &&
        ClimaComms.optimize_device(ClimaComms.device(ctx))
    return ClimaComms.mypid(ctx), ClimaComms.nprocs(ctx)
end

ClimaComms.device(ctx::ClimaComms.MPICommsContext) = ctx.device

ClimaComms.mypid(ctx::ClimaComms.MPICommsContext) =
    MPI.Comm_rank(ctx.mpicomm) + 1
ClimaComms.iamroot(ctx::ClimaComms.MPICommsContext) = ClimaComms.mypid(ctx) == 1
ClimaComms.nprocs(ctx::ClimaComms.MPICommsContext) = MPI.Comm_size(ctx.mpicomm)

ClimaComms.barrier(ctx::ClimaComms.MPICommsContext) = MPI.Barrier(ctx.mpicomm)

# Order MPI operations on array buffers, which may reside in device memory, with
# work queued on the device's streams. Scalars and Refs are host values that
# need no synchronization.
_device_synchronize(ctx, buf) = nothing
_device_synchronize(ctx, ::Union{AbstractArray, MPI.Buffer}) =
    ClimaComms.device_synchronize(ClimaComms.device(ctx))

function ClimaComms.reduce(ctx::ClimaComms.MPICommsContext, val, op)
    _device_synchronize(ctx, val)
    res = MPI.Reduce(val, op, 0, ctx.mpicomm)
    _device_synchronize(ctx, val)
    return res
end

function ClimaComms.reduce!(
    ctx::ClimaComms.MPICommsContext,
    sendbuf,
    recvbuf,
    op,
)
    _device_synchronize(ctx, sendbuf)
    MPI.Reduce!(sendbuf, recvbuf, op, ctx.mpicomm; root = 0)
    _device_synchronize(ctx, sendbuf)
    return nothing
end

function ClimaComms.reduce!(ctx::ClimaComms.MPICommsContext, sendrecvbuf, op)
    _device_synchronize(ctx, sendrecvbuf)
    MPI.Reduce!(sendrecvbuf, op, ctx.mpicomm; root = 0)
    _device_synchronize(ctx, sendrecvbuf)
    return nothing
end

function ClimaComms.allreduce(ctx::ClimaComms.MPICommsContext, sendbuf, op)
    _device_synchronize(ctx, sendbuf)
    res = MPI.Allreduce(sendbuf, op, ctx.mpicomm)
    _device_synchronize(ctx, sendbuf)
    return res
end

function ClimaComms.allreduce!(
    ctx::ClimaComms.MPICommsContext,
    sendbuf,
    recvbuf,
    op,
)
    _device_synchronize(ctx, sendbuf)
    MPI.Allreduce!(sendbuf, recvbuf, op, ctx.mpicomm)
    _device_synchronize(ctx, sendbuf)
    return nothing
end

function ClimaComms.allreduce!(ctx::ClimaComms.MPICommsContext, sendrecvbuf, op)
    _device_synchronize(ctx, sendrecvbuf)
    MPI.Allreduce!(sendrecvbuf, op, ctx.mpicomm)
    _device_synchronize(ctx, sendrecvbuf)
    return nothing
end

ClimaComms.bcast(ctx::ClimaComms.MPICommsContext, object) =
    MPI.bcast(object, ctx.mpicomm; root = 0)

function ClimaComms.gather(ctx::ClimaComms.MPICommsContext, array)
    ClimaComms.device_synchronize(ClimaComms.device(ctx))
    dims = size(array)
    lengths = MPI.Gather(dims[end], 0, ctx.mpicomm)
    if ClimaComms.iamroot(ctx)
        dimsout = (dims[1:(end - 1)]..., sum(lengths))
        arrayout = similar(array, dimsout)
        recvbuf = MPI.VBuffer(arrayout, lengths .* prod(dims[1:(end - 1)]))
    else
        recvbuf = nothing
    end
    res = MPI.Gatherv!(array, recvbuf, 0, ctx.mpicomm)
    ClimaComms.device_synchronize(ClimaComms.device(ctx))
    return res
end

ClimaComms.abort(ctx::ClimaComms.MPICommsContext, status::Int) =
    MPI.Abort(ctx.mpicomm, status)


# Give each graph context a distinct tag, so that concurrent exchanges do
# not intercept each other's messages. Tags cannot be reclaimed when graph
# contexts are garbage-collected, because there is no guarantee that all
# ranks run finalizers at the same time.
const TAG = Ref(Cint(0))
function newtag(ctx::ClimaComms.MPICommsContext)
    TAG[] = tag = mod(TAG[] + 1, 32767) # TODO: this should query MPI_TAG_UB attribute (https://github.com/JuliaParallel/MPI.jl/pull/551)
    if tag == 0
        @warn("MPICommsMPI: tag overflow")
    end
    return tag
end

"""
    MPISendRecvGraphContext

A graph context for exchanging ghost (halo) data using MPI `Isend` /
`Irecv!` operations, which are posted anew by each [`ClimaComms.start`](@ref).
"""
mutable struct MPISendRecvGraphContext <: ClimaComms.AbstractGraphContext
    ctx::ClimaComms.MPICommsContext
    tag::Cint
    send_bufs::Vector{MPI.Buffer}
    send_ranks::Vector{Cint}
    send_reqs::MPI.UnsafeMultiRequest
    recv_bufs::Vector{MPI.Buffer}
    recv_ranks::Vector{Cint}
    recv_reqs::MPI.UnsafeMultiRequest
end

"""
    MPIPersistentSendRecvGraphContext

A graph context for exchanging ghost (halo) data using persistent MPI
send/receive requests, which are set up once and restarted by each
[`ClimaComms.start`](@ref); this reduces the overhead of repeated
exchanges.
"""
struct MPIPersistentSendRecvGraphContext <: ClimaComms.AbstractGraphContext
    ctx::ClimaComms.MPICommsContext
    tag::Cint
    send_bufs::Vector{MPI.Buffer}
    send_ranks::Vector{Cint}
    send_reqs::MPI.UnsafeMultiRequest
    recv_bufs::Vector{MPI.Buffer}
    recv_ranks::Vector{Cint}
    recv_reqs::MPI.UnsafeMultiRequest
end

function graph_context(
    ctx::ClimaComms.MPICommsContext,
    send_array,
    send_lengths,
    send_pids,
    recv_array,
    recv_lengths,
    recv_pids,
    ::Type{GCT},
) where {
    GCT <: Union{MPISendRecvGraphContext, MPIPersistentSendRecvGraphContext},
}
    @assert length(send_pids) == length(send_lengths)
    @assert length(recv_pids) == length(recv_lengths)

    tag = newtag(ctx)

    send_bufs = MPI.Buffer[]
    total_len = 0
    for len in send_lengths
        buf = MPI.Buffer(view(send_array, (total_len + 1):(total_len + len)))
        push!(send_bufs, buf)
        total_len += len
    end
    send_ranks = Cint[pid - 1 for pid in send_pids]
    send_reqs = MPI.UnsafeMultiRequest(length(send_ranks))

    recv_bufs = MPI.Buffer[]
    total_len = 0
    for len in recv_lengths
        buf = MPI.Buffer(view(recv_array, (total_len + 1):(total_len + len)))
        push!(recv_bufs, buf)
        total_len += len
    end
    recv_ranks = Cint[pid - 1 for pid in recv_pids]
    recv_reqs = MPI.UnsafeMultiRequest(length(recv_ranks))
    args = (
        ctx,
        tag,
        send_bufs,
        send_ranks,
        send_reqs,
        recv_bufs,
        recv_ranks,
        recv_reqs,
    )
    if GCT == MPIPersistentSendRecvGraphContext
        # Allocate a persistent receive request
        for n in 1:length(recv_bufs)
            MPI.Recv_init(
                recv_bufs[n],
                ctx.mpicomm,
                recv_reqs[n];
                source = recv_ranks[n],
                tag = tag,
            )
        end
        # Allocate a persistent send request
        for n in 1:length(send_bufs)
            MPI.Send_init(
                send_bufs[n],
                ctx.mpicomm,
                send_reqs[n];
                dest = send_ranks[n],
                tag = tag,
            )
        end
        MPIPersistentSendRecvGraphContext(args...)
    else
        MPISendRecvGraphContext(args...)
    end
end

ClimaComms.graph_context(
    ctx::ClimaComms.MPICommsContext,
    send_array,
    send_lengths,
    send_pids,
    recv_array,
    recv_lengths,
    recv_pids;
    persistent::Bool = true,
) = graph_context(
    ctx,
    send_array,
    send_lengths,
    send_pids,
    recv_array,
    recv_lengths,
    recv_pids,
    persistent ? MPIPersistentSendRecvGraphContext : MPISendRecvGraphContext,
)

function ClimaComms.start(
    ghost::MPISendRecvGraphContext;
    dependencies = nothing,
)
    if !all(MPI.isnull, ghost.recv_reqs)
        error("Must finish() before next start()")
    end
    ClimaComms.device_synchronize(ClimaComms.device(ghost.ctx))
    # post receives
    for n in 1:length(ghost.recv_bufs)
        MPI.Irecv!(
            ghost.recv_bufs[n],
            ghost.recv_ranks[n],
            ghost.tag,
            ghost.ctx.mpicomm,
            ghost.recv_reqs[n],
        )
    end
    # post sends
    for n in 1:length(ghost.send_bufs)
        MPI.Isend(
            ghost.send_bufs[n],
            ghost.send_ranks[n],
            ghost.tag,
            ghost.ctx.mpicomm,
            ghost.send_reqs[n],
        )
    end
end

function ClimaComms.start(
    ghost::MPIPersistentSendRecvGraphContext;
    dependencies = nothing,
)
    ClimaComms.device_synchronize(ClimaComms.device(ghost.ctx))
    MPI.Startall(ghost.recv_reqs) # post receives
    MPI.Startall(ghost.send_reqs) # post sends
end

function ClimaComms.progress(
    ghost::Union{MPISendRecvGraphContext, MPIPersistentSendRecvGraphContext},
)
    if isdefined(MPI, :MPI_ANY_SOURCE) # < v0.20
        MPI.Iprobe(MPI.MPI_ANY_SOURCE, ghost.tag, ghost.ctx.mpicomm)
    else # >= v0.20
        MPI.Iprobe(MPI.ANY_SOURCE, ghost.tag, ghost.ctx.mpicomm)
    end
end

function ClimaComms.finish(
    ghost::Union{MPISendRecvGraphContext, MPIPersistentSendRecvGraphContext};
    dependencies = nothing,
)
    # wait on previous receives
    MPI.Waitall(ghost.recv_reqs)
    # ensure that sends have completed
    # TODO: these could be moved to start()? but we would need to add a finalizer to make sure they complete.
    MPI.Waitall(ghost.send_reqs)
    ClimaComms.device_synchronize(ClimaComms.device(ghost.ctx))
end

function Base.summary(io::IO, ctx::ClimaComms.MPICommsContext)
    if !MPI.Initialized()
        ClimaComms.iamroot(ctx) && @warn "MPI is not initialized."
        return nothing
    end
    ClimaComms.barrier(ctx)

    if ClimaComms.iamroot(ctx)
        println(io, "Context: $(nameof(typeof(ctx)))")
        println(io, "Device: $(typeof(ClimaComms.device(ctx)))")
        println(io, "Total Processes: $(ClimaComms.nprocs(ctx))")
    end

    ClimaComms.barrier(ctx)
    rank = MPI.Comm_rank(ctx.mpicomm)
    node_name = MPI.Get_processor_name()

    if ClimaComms.device(ctx) isa ClimaComms.CUDADevice
        ClimaComms.local_communicator(ctx) do local_comm
            local_rank = MPI.Comm_rank(local_comm)
            local_size = MPI.Comm_size(local_comm)
            dev_summary = sprint(summary, ClimaComms.device(ctx))
            println(
                io,
                "Rank: $rank, Local Rank: $local_rank, Node: $node_name, Device: $dev_summary",
            )
        end
    else
        println(io, "Rank: $rank, Node: $node_name")
    end
end

end

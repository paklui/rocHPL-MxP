# pmpi_prof

Minimal PMPI profiler for rocHPL-MxP. It wraps the common MPI calls
(Send/Recv/Isend/Irecv/Wait/Waitall/Waitany/Test/Bcast/Barrier/Allreduce/
Reduce/Sendrecv/Allgather(v)) and writes one text file per rank with:

- call count, time and bytes per call
- a send-size histogram (floor log2 of bytes)
- bytes sent per peer rank

## Build

    mpicc -shared -fPIC -O2 -o libpmpiprof.so pmpi_prof.c

## Use

    mpirun -np 8 ... -x LD_PRELOAD=$PWD/libpmpiprof.so \
        -x PMPIPROF_OUT=$PWD/prof  rochplmxp -P 2 -Q 4 -N 327680 -NB 2048

Output goes to `$PMPIPROF_OUT.<rank>.txt` (default prefix `pmpiprof`).
Only the C bindings are wrapped; per-call times include blocking inside
Wait/Waitany, which is where most of the time goes for this code.

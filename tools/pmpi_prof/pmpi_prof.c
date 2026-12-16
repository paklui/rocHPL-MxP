/* Minimal PMPI profiler: per-call count/bytes/time, send-size histogram, per-peer bytes.
 * Use: LD_PRELOAD=libpmpiprof.so mpirun -x LD_PRELOAD ...   Output: $PMPIPROF_OUT.<rank>.txt */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { F_SEND, F_RECV, F_ISEND, F_IRECV, F_WAIT, F_WAITALL, F_WAITANY, F_TEST, F_BCAST, F_BARRIER,
       F_ALLREDUCE, F_REDUCE, F_SENDRECV, F_ALLGATHER, F_NF };
static const char *nm[F_NF] = {"Send","Recv","Isend","Irecv","Wait","Waitall","Waitany","Test","Bcast",
  "Barrier","Allreduce","Reduce","Sendrecv","Allgather(v)"};
static double tm[F_NF]; static long cnt[F_NF]; static double by[F_NF];
static long hist[40]; static double histb[40]; static double *peer; static int wsize = 0;
static double t_init;
static void rec(int f, double dt, double b) { cnt[f]++; tm[f] += dt; by[f] += b; }
static void sendrec(int peerrank, double b) {
  int k = 0; double v = b; while (v > 1 && k < 39) { v /= 2; k++; }
  hist[k]++; histb[k] += b; if (peer && peerrank >= 0 && peerrank < wsize) peer[peerrank] += b;
}
static double dsz(int n, MPI_Datatype t) { int s; PMPI_Type_size(t, &s); return (double)n * s; }
int MPI_Init(int *a, char ***v) { int r = PMPI_Init(a, v); PMPI_Comm_size(MPI_COMM_WORLD, &wsize);
  peer = calloc(wsize, sizeof(double)); t_init = PMPI_Wtime(); return r; }
int MPI_Init_thread(int *a, char ***v, int req, int *prov) { int r = PMPI_Init_thread(a, v, req, prov);
  PMPI_Comm_size(MPI_COMM_WORLD, &wsize); peer = calloc(wsize, sizeof(double)); t_init = PMPI_Wtime(); return r; }
#define W(f, call, bytes, dest) { double t0 = PMPI_Wtime(); int r = call; rec(f, PMPI_Wtime() - t0, bytes); \
  if (dest >= -1) sendrec(dest, bytes); return r; }
int MPI_Send(const void *b, int n, MPI_Datatype t, int d, int g, MPI_Comm c) W(F_SEND, PMPI_Send(b,n,t,d,g,c), dsz(n,t), d)
int MPI_Isend(const void *b, int n, MPI_Datatype t, int d, int g, MPI_Comm c, MPI_Request *q) W(F_ISEND, PMPI_Isend(b,n,t,d,g,c,q), dsz(n,t), d)
int MPI_Recv(void *b, int n, MPI_Datatype t, int s, int g, MPI_Comm c, MPI_Status *st) W(F_RECV, PMPI_Recv(b,n,t,s,g,c,st), dsz(n,t), -2)
int MPI_Irecv(void *b, int n, MPI_Datatype t, int s, int g, MPI_Comm c, MPI_Request *q) W(F_IRECV, PMPI_Irecv(b,n,t,s,g,c,q), dsz(n,t), -2)
int MPI_Wait(MPI_Request *q, MPI_Status *s) W(F_WAIT, PMPI_Wait(q,s), 0, -2)
int MPI_Waitall(int n, MPI_Request *q, MPI_Status *s) W(F_WAITALL, PMPI_Waitall(n,q,s), 0, -2)
int MPI_Waitany(int n, MPI_Request *q, int *i, MPI_Status *s) W(F_WAITANY, PMPI_Waitany(n,q,i,s), 0, -2)
int MPI_Test(MPI_Request *q, int *f, MPI_Status *s) W(F_TEST, PMPI_Test(q,f,s), 0, -2)
int MPI_Bcast(void *b, int n, MPI_Datatype t, int root, MPI_Comm c) W(F_BCAST, PMPI_Bcast(b,n,t,root,c), dsz(n,t), -2)
int MPI_Barrier(MPI_Comm c) W(F_BARRIER, PMPI_Barrier(c), 0, -2)
int MPI_Allreduce(const void *s, void *r_, int n, MPI_Datatype t, MPI_Op o, MPI_Comm c) W(F_ALLREDUCE, PMPI_Allreduce(s,r_,n,t,o,c), dsz(n,t), -2)
int MPI_Reduce(const void *s, void *r_, int n, MPI_Datatype t, MPI_Op o, int root, MPI_Comm c) W(F_REDUCE, PMPI_Reduce(s,r_,n,t,o,root,c), dsz(n,t), -2)
int MPI_Sendrecv(const void *sb, int sn, MPI_Datatype st, int d, int stg, void *rb, int rn, MPI_Datatype rt, int s, int rtg, MPI_Comm c, MPI_Status *x)
  W(F_SENDRECV, PMPI_Sendrecv(sb,sn,st,d,stg,rb,rn,rt,s,rtg,c,x), dsz(sn,st), d)
int MPI_Allgather(const void *sb, int sn, MPI_Datatype st, void *rb, int rn, MPI_Datatype rt, MPI_Comm c) W(F_ALLGATHER, PMPI_Allgather(sb,sn,st,rb,rn,rt,c), dsz(sn,st), -2)
int MPI_Allgatherv(const void *sb, int sn, MPI_Datatype st, void *rb, const int *rc, const int *dp, MPI_Datatype rt, MPI_Comm c)
  W(F_ALLGATHER, PMPI_Allgatherv(sb,sn,st,rb,rc,dp,rt,c), dsz(sn,st), -2)
int MPI_Finalize(void) {
  int rank; PMPI_Comm_rank(MPI_COMM_WORLD, &rank); double wall = PMPI_Wtime() - t_init;
  const char *p = getenv("PMPIPROF_OUT"); char fn[512]; snprintf(fn, sizeof fn, "%s.%d.txt", p ? p : "pmpiprof", rank);
  FILE *f = fopen(fn, "w");
  if (f) { fprintf(f, "rank %d wall_since_init %.3f s\ncall count time_s bytes\n", rank, wall);
    for (int i = 0; i < F_NF; i++) if (cnt[i]) fprintf(f, "%s %ld %.4f %.0f\n", nm[i], cnt[i], tm[i], by[i]);
    fprintf(f, "send-size histogram (floor log2 bytes): bucket count bytes\n");
    for (int k = 0; k < 40; k++) if (hist[k]) fprintf(f, "%d %ld %.0f\n", k, hist[k], histb[k]);
    fprintf(f, "send bytes per peer rank:\n");
    for (int i = 0; i < wsize; i++) if (peer[i] > 0) fprintf(f, "%d %.0f\n", i, peer[i]);
    fclose(f); }
  return PMPI_Finalize(); }

/* ---------------------------------------------------------------------
 * -- High Performance Computing Linpack Benchmark (HPL)
 *    HPL - 2.2 - February 24, 2016
 *    Antoine P. Petitet
 *    University of Tennessee, Knoxville
 *    Innovative Computing Laboratory
 *    (C) Copyright 2000-2008 All Rights Reserved
 *
 *    Modified by: Noel Chalmers
 *    (C) 2018-2022 Advanced Micro Devices, Inc.
 *    See the rocHPL/LICENCE file for details.
 *
 *    SPDX-License-Identifier: (BSD-3-Clause)
 * ---------------------------------------------------------------------
 */

#include "hplmxp.hpp"

#include <cstdlib>
#include <vector>

namespace {
/* Chunk size in bytes (default 2 MiB) and number of chunks in flight per
   direction (default 1): HPLMXP_BCAST_CHUNK, HPLMXP_BCAST_WINDOW. The
   defaults reproduce the original stop-and-wait pipeline. */
size_t bcast_env(const char* name, size_t def) {
  const char* v = std::getenv(name);
  if(v == nullptr) return def;
  const long long x = std::atoll(v);
  return (x > 0) ? static_cast<size_t>(x) : def;
}
} // namespace

template <typename T>
int HPLMXP_bcast_1ring(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM) {

  int rank, size;
  MPI_Comm_rank(COMM, &rank);
  MPI_Comm_size(COMM, &size);

  if(size <= 1) return (MPI_SUCCESS);

  static const size_t chunk_bytes = bcast_env("HPLMXP_BCAST_CHUNK", 1 << 21);
  static const int    W =
      static_cast<int>(std::min<size_t>(bcast_env("HPLMXP_BCAST_WINDOW", 1), 64));

  size_t csz = chunk_bytes / sizeof(T);
  if(csz < 1) csz = 1;
  if(csz > static_cast<size_t>(SCOUNT)) csz = SCOUNT;
  const int chunk_size = static_cast<int>(csz);
  const int Nchunks    = (SCOUNT + chunk_size - 1) / chunk_size;

  const int tag  = rank;
  const int next = MModAdd1(rank, size);
  const int prev = MModSub1(rank, size);

  rank = MModSub(rank, ROOT, size);
  const bool doRecv = (rank != 0);
  const bool doSend = (rank != size - 1);

  /* slots 0..W-1: receives, W..2W-1: sends */
  std::vector<MPI_Request> req(2 * W, MPI_REQUEST_NULL);
  std::vector<int>         slot(2 * W, -1);
  std::vector<char>        got(Nchunks, doRecv ? 0 : 1);

  int rposted = doRecv ? 0 : Nchunks, rdone = rposted, rcontig = rposted;
  int sposted = doSend ? 0 : Nchunks, sdone = sposted;

  auto len = [&](int c) {
    return std::min(chunk_size, SCOUNT - c * chunk_size);
  };

  while(rdone < Nchunks || sdone < Nchunks) {
    while(rposted < Nchunks && rposted - rdone < W) {
      int s = 0;
      while(slot[s] != -1) ++s;
      slot[s] = rposted;
      MPI_Irecv(SBUF + static_cast<size_t>(rposted) * chunk_size,
                len(rposted), T2MPI<T>::type, prev, prev, COMM, &req[s]);
      ++rposted;
    }
    while(sposted < rcontig && sposted - sdone < W) {
      int s = W;
      while(slot[s] != -1) ++s;
      slot[s] = sposted;
      MPI_Isend(SBUF + static_cast<size_t>(sposted) * chunk_size,
                len(sposted), T2MPI<T>::type, next, tag, COMM, &req[s]);
      ++sposted;
    }

    int index = -1;
    MPI_Waitany(2 * W, req.data(), &index, MPI_STATUSES_IGNORE);
    if(index == MPI_UNDEFINED || index < 0) break;

    if(index < W) { /* received a chunk from the left */
      got[slot[index]] = 1;
      ++rdone;
      while(rcontig < Nchunks && got[rcontig]) ++rcontig;
    } else { /* a chunk went to the right */
      ++sdone;
    }
    slot[index] = -1;
    req[index]  = MPI_REQUEST_NULL;
  }

  return MPI_SUCCESS;
}

template int HPLMXP_bcast_1ring(double*  SBUF,
                                int      SCOUNT,
                                int      ROOT,
                                MPI_Comm COMM);

template int HPLMXP_bcast_1ring(float*   SBUF,
                                int      SCOUNT,
                                int      ROOT,
                                MPI_Comm COMM);

template int HPLMXP_bcast_1ring(__half*  SBUF,
                                int      SCOUNT,
                                int      ROOT,
                                MPI_Comm COMM);

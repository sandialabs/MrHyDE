#include "memoryInfo.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace MrHyDE;

static int failures = 0;

static void expect(const bool ok, const std::string & what) {
  if (!ok) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::cout << "FAIL (rank " << rank << "): " << what << std::endl;
    ++failures;
  }
}

static bool sameOnAllRanks(const std::uint64_t v) {
  std::uint64_t lo = 0, hi = 0;
  MPI_Allreduce(&v, &lo, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&v, &hi, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  return lo == hi;
}

static double mb(const std::uint64_t b) { return static_cast<double>(b)/1048576.0; }

int main(int argc, char ** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  const RankMemoryBudget b = rankMemoryBudget(MPI_COMM_WORLD, 0.0, 0.5);
  for (int r = 0; r < np; ++r) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (r == rank) {
      std::cout << "rank " << rank << ": resident " << mb(b.resident) << " MB, ranks on node " << b.ranks_on_node
                << ", node available " << mb(b.node_available) << " MB, budget " << mb(b.bytes) << " MB" << std::endl;
      for (const MemoryReading & m : b.sources) {
        std::cout << "  source " << memorySourceName(m.source) << ": " << mb(m.bytes) << " MB" << std::endl;
      }
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::cout << b.text << std::endl;
  }

  expect(b.bytes > 0, "budget > 0");
  expect(b.resident > 0, "resident > 0");
  expect(b.node_available > 0, "node available > 0");
  expect(b.ranks_on_node == np && ranksOnNode(MPI_COMM_WORLD) == np, "ranks on node = np on one node");
  expect(!b.from_deck && b.bound != MemorySource::Unknown && b.bound != MemorySource::Deck, "bound by a node source");
  expect(sameOnAllRanks(b.bytes) && sameOnAllRanks(static_cast<std::uint64_t>(b.bound))
         && sameOnAllRanks(static_cast<std::uint64_t>(b.bound_rank)), "budget identical on every rank");
  expect(static_cast<long double>(b.bytes) <= 0.5L*b.bound_node_available/b.bound_ranks_on_node + 1.0L,
         "budget = 0.5 x available / ranks on node");
  expect((rank == 0) == !b.sources.empty() || np == 1, "sources read once per node");

  // resident memory follows touched pages
  const std::uint64_t before = residentBytes();
  std::vector<char> block(64*1048576);
  std::memset(block.data(), 1, block.size());
  const std::uint64_t after = residentBytes();
  expect(after >= before + 60*1048576ULL, "resident grows by a touched 64 MB block (" + std::to_string(mb(before))
         + " -> " + std::to_string(mb(after)) + " MB)");
  expect(block[12345] == 1, "block touched");

  const RankMemoryBudget d = rankMemoryBudget(MPI_COMM_WORLD, 1000.0, 0.5);
  expect(d.bytes == 1000ULL*1048576 && d.from_deck && d.bound == MemorySource::Deck, "deck budget wins");
  const RankMemoryBudget h = rankMemoryBudget(MPI_COMM_WORLD, 0.5, 1.0);
  expect(h.bytes == 524288ULL, "half a MB");
  if (rank == 0) {
    std::cout << d.text << std::endl;
  }

  // every rank throws on a bad deck value, before any collective
  const double bad[][2] = {{0.0, 0.0}, {0.0, 1.5}, {0.0, std::nan("")}, {-1.0, 0.5}, {INFINITY, 0.5}};
  for (const auto & p : bad) {
    int threw = 0, all = 0;
    try {
      rankMemoryBudget(MPI_COMM_WORLD, p[0], p[1]);
    }
    catch (const std::invalid_argument &) {
      threw = 1;
    }
    MPI_Allreduce(&threw, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    expect(all == 1, "budget " + std::to_string(p[0]) + ", fraction " + std::to_string(p[1]) + " throws on every rank");
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    std::cout << (total == 0 ? "PASS" : "FAIL") << ": memory info on " << np << " rank(s)" << std::endl;
  }
  MPI_Finalize();
  return total == 0 ? 0 : 1;
}

/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_MEMORY_INFO_H
#define MRHYDE_MEMORY_INFO_H

#include <mpi.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace MrHyDE {

  enum class MemorySource { Unknown, Deck, MemAvailable, CgroupV2, CgroupV1, SlurmMemPerNode, SlurmMemPerCpu, MacVmStatistics };

  inline const char * memorySourceName(const MemorySource source) {
    switch (source) {
      case MemorySource::Unknown: return "unknown";
      case MemorySource::Deck: return "memory budget per rank";
      case MemorySource::MemAvailable: return "/proc/meminfo MemAvailable";
      case MemorySource::CgroupV2: return "cgroup v2 memory.max - memory.current + file cache";
      case MemorySource::CgroupV1: return "cgroup v1 memory.limit_in_bytes - memory.usage_in_bytes + file cache";
      case MemorySource::SlurmMemPerNode: return "SLURM_MEM_PER_NODE";
      case MemorySource::SlurmMemPerCpu: return "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE";
      case MemorySource::MacVmStatistics: return "host_statistics64 free + inactive + purgeable";
    }
    return "unknown";
  }

  struct MemoryReading {
    MemorySource source;
    std::uint64_t bytes;
  };

  inline bool memoryReadFile(const std::string & path, std::string & text) {
    std::ifstream in(path);
    if (!in) {
      return false;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
    return true;
  }

  // The whole string, surrounding whitespace aside, must be one unsigned integer.
  inline bool memoryParseUnsigned(const std::string & text, std::uint64_t & value) {
    const size_t b = text.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
      return false;
    }
    const size_t e = text.find_last_not_of(" \t\r\n");
    const std::string token = text.substr(b, e - b + 1);
    if (token.find_first_not_of("0123456789") != std::string::npos || token.size() > 20) {
      return false;
    }
    char * end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(token.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') {
      return false;
    }
    value = static_cast<std::uint64_t>(v);
    return true;
  }

  inline bool memoryReadUnsigned(const std::string & path, std::uint64_t & value) {
    std::string text;
    return memoryReadFile(path, text) && memoryParseUnsigned(text, value);
  }

  inline bool readMemAvailable(const std::string & root, std::uint64_t & bytes) {
    std::ifstream in(root + "/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
      if (line.compare(0, 13, "MemAvailable:") == 0) {
        std::istringstream ss(line.substr(13));
        std::string number, unit;
        std::uint64_t kb = 0;
        ss >> number >> unit;
        if (unit == "kB" && memoryParseUnsigned(number, kb) && kb <= UINT64_MAX/1024) {
          bytes = kb*1024;
          return true;
        }
        return false;
      }
    }
    return false;
  }

  // Sum of the named counters in a cgroup memory.stat; 0 for any it lacks.
  inline std::uint64_t memoryStatSum(const std::string & path, const std::vector<std::string> & keys) {
    std::ifstream in(path);
    std::string key, value;
    std::uint64_t sum = 0, v = 0;
    while (in >> key >> value) {
      if (std::find(keys.begin(), keys.end(), key) != keys.end() && memoryParseUnsigned(value, v) && v <= UINT64_MAX - sum) {
        sum += v;
      }
    }
    return sum;
  }

  // Tightest limit minus usage from this process's cgroup up to the hierarchy's mount point.
  inline bool readCgroupHeadroom(const std::string & root, const bool v2, std::uint64_t & bytes) {
    std::ifstream cg(root + "/proc/self/cgroup");
    std::string line, path;
    bool have_path = false;
    while (!have_path && std::getline(cg, line)) {
      const size_t a = line.find(':');
      const size_t b = (a == std::string::npos) ? a : line.find(':', a + 1);
      if (b == std::string::npos) {
        continue;
      }
      const std::string id = line.substr(0, a), controllers = line.substr(a + 1, b - a - 1);
      if (v2) {
        have_path = (id == "0" && controllers.empty());
      }
      else {
        std::istringstream list(controllers);
        std::string name;
        while (std::getline(list, name, ',')) {
          have_path = have_path || (name == "memory");
        }
      }
      if (have_path) {
        path = line.substr(b + 1);
      }
    }
    if (!have_path) {
      return false;
    }

    // mountinfo: id parent major:minor root mount-point options [optional...] - fstype source super-options
    std::ifstream mi(root + "/proc/self/mountinfo");
    std::string mount_root, mount_point;
    bool have_mount = false;
    while (!have_mount && std::getline(mi, line)) {
      std::istringstream ss(line);
      std::vector<std::string> f;
      std::string w;
      while (ss >> w) {
        f.push_back(w);
      }
      const auto dash = std::find(f.begin(), f.end(), "-");
      if (f.size() < 5 || dash == f.end() || f.end() - dash < 4) {
        continue;
      }
      const std::string & fstype = *(dash + 1);
      const std::string super = "," + *(dash + 3) + ",";
      if ((v2 && fstype == "cgroup2") || (!v2 && fstype == "cgroup" && super.find(",memory,") != std::string::npos)) {
        mount_root = f[3];
        mount_point = f[4];
        have_mount = true;
      }
    }
    if (!have_mount) {
      return false;
    }

    // a namespaced mount shows only the subtree below its root
    std::string rel;
    if (mount_root == "/") {
      rel = path;
    }
    else if (path.compare(0, mount_root.size(), mount_root) == 0 &&
             (path.size() == mount_root.size() || path[mount_root.size()] == '/')) {
      rel = path.substr(mount_root.size());
    }
    while (!rel.empty() && rel.back() == '/') {
      rel.pop_back();
    }

    const std::string limit_file = v2 ? "/memory.max" : "/memory.limit_in_bytes";
    const std::string usage_file = v2 ? "/memory.current" : "/memory.usage_in_bytes";
    // usage includes the page cache, which the kernel reclaims as MemAvailable assumes; v1 totals the subtree
    const std::vector<std::string> file_pages = v2 ? std::vector<std::string>{"active_file", "inactive_file"}
                                                   : std::vector<std::string>{"total_active_file", "total_inactive_file"};
    // cgroup v1 reports no limit as PAGE_COUNTER_MAX pages, just under 2^63
    const std::uint64_t unlimited = 1ULL << 62;
    bool found = false;
    while (true) {
      const std::string dir = root + mount_point + rel;
      std::uint64_t limit = 0, usage = 0;
      if (memoryReadUnsigned(dir + limit_file, limit) && limit < unlimited &&
          memoryReadUnsigned(dir + usage_file, usage)) {
        const std::uint64_t cache = memoryStatSum(dir + "/memory.stat", file_pages);
        const std::uint64_t used = (usage > cache) ? usage - cache : 0;
        const std::uint64_t room = (limit > used) ? limit - used : 0;
        bytes = found ? std::min(bytes, room) : room;
        found = true;
      }
      if (rel.empty()) {
        break;
      }
      rel = rel.substr(0, rel.rfind('/'));
    }
    return found;
  }

  // The job's memory on this node from SLURM, less what the job's ranks there already hold.
  inline bool readSlurmLimit(const std::uint64_t job_resident_on_node, MemorySource & source, std::uint64_t & bytes) {
    std::uint64_t mb = 0, per_cpu = 0, cpus = 0;
    const char * per_node = std::getenv("SLURM_MEM_PER_NODE");
    const char * mem_cpu = std::getenv("SLURM_MEM_PER_CPU");
    const char * on_node = std::getenv("SLURM_CPUS_ON_NODE");
    if (per_node && memoryParseUnsigned(per_node, mb) && mb > 0) {
      source = MemorySource::SlurmMemPerNode;
    }
    else if (mem_cpu && on_node && memoryParseUnsigned(mem_cpu, per_cpu) && memoryParseUnsigned(on_node, cpus) &&
             per_cpu > 0 && cpus > 0 && per_cpu <= UINT64_MAX/cpus) {
      mb = per_cpu*cpus;
      source = MemorySource::SlurmMemPerCpu;
    }
    else {
      return false;
    }
    const std::uint64_t limit = (mb <= UINT64_MAX/1048576) ? mb*1048576 : UINT64_MAX;
    bytes = (limit > job_resident_on_node) ? limit - job_resident_on_node : 0;
    return true;
  }

  inline bool readMacAvailable(std::uint64_t & bytes) {
#if defined(__APPLE__)
    const mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool ok = host_page_size(host, &page) == KERN_SUCCESS &&
                    host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (ok) {
      bytes = (static_cast<std::uint64_t>(vm.free_count) + vm.inactive_count + vm.purgeable_count)*page;
    }
    return ok;
#else
    (void)bytes;
    return false;
#endif
  }

  // Every node-memory source readable here; 'root' prefixes /proc and /sys, and a nonempty one skips the host query.
  inline std::vector<MemoryReading> availableMemorySources(const std::uint64_t job_resident_on_node = 0,
                                                           const std::string & root = "") {
    std::vector<MemoryReading> out;
    std::uint64_t bytes = 0;
    MemorySource source = MemorySource::Unknown;
    if (readMemAvailable(root, bytes)) {
      out.push_back({MemorySource::MemAvailable, bytes});
    }
    if (readCgroupHeadroom(root, true, bytes)) {
      out.push_back({MemorySource::CgroupV2, bytes});
    }
    if (readCgroupHeadroom(root, false, bytes)) {
      out.push_back({MemorySource::CgroupV1, bytes});
    }
    if (readSlurmLimit(job_resident_on_node, source, bytes)) {
      out.push_back({source, bytes});
    }
    if (root.empty() && readMacAvailable(bytes)) {
      out.push_back({MemorySource::MacVmStatistics, bytes});
    }
    return out;
  }

  struct NodeMemory {
    std::uint64_t bytes = 0;
    MemorySource bound = MemorySource::Unknown;
    std::vector<MemoryReading> sources;
  };

  inline NodeMemory nodeAvailableMemory(const std::uint64_t job_resident_on_node = 0, const std::string & root = "") {
    NodeMemory node;
    node.sources = availableMemorySources(job_resident_on_node, root);
    for (const MemoryReading & r : node.sources) {
      if (node.bound == MemorySource::Unknown || r.bytes < node.bytes) {
        node.bytes = r.bytes;
        node.bound = r.source;
      }
    }
    return node;
  }

  // 0 when the platform gives no reading.
  inline std::uint64_t residentBytes() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
      return static_cast<std::uint64_t>(info.resident_size);
    }
    return 0;
#else
    std::ifstream in("/proc/self/statm");
    std::uint64_t size = 0, resident = 0;
    const long page = sysconf(_SC_PAGESIZE);
    if (in >> size >> resident && page > 0) {
      return resident*static_cast<std::uint64_t>(page);
    }
    return 0;
#endif
  }

  inline int ranksOnNode(MPI_Comm comm) {
    int rank = 0, size = 1;
    MPI_Comm node;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_size(node, &size);
    MPI_Comm_free(&node);
    return size;
  }

  struct RankMemoryBudget {
    std::uint64_t bytes = 0;                 // per rank, the same on every rank
    // A deck budget counts what the rank already holds; a node budget comes from free memory, which excludes it.
    bool from_deck = false;
    MemorySource bound = MemorySource::Unknown;
    int bound_rank = 0;                      // rank whose node share set the minimum
    int bound_ranks_on_node = 0;
    std::uint64_t bound_node_available = 0;
    int ranks_on_node = 1;                   // this rank's node
    std::uint64_t node_available = 0;        // this rank's node, before the fraction
    std::uint64_t resident = 0;              // this rank at the call
    std::vector<MemoryReading> sources;      // filled on the first rank of each node
    std::string text;
  };

  // Collective: 'budget_mb' > 0 wins, else 'fraction' of the node's available memory over its ranks, minimized over ranks.
  inline RankMemoryBudget rankMemoryBudget(MPI_Comm comm, const double budget_mb, const double fraction) {

    const std::string where = "Error: Solver: Trajectory checkpointing: ";
    if (!std::isfinite(budget_mb) || budget_mb < 0.0) {
      throw std::invalid_argument(where + "'memory budget per rank' must be a number of MB >= 0, with 0 to use 'memory fraction'.");
    }
    if (!(fraction > 0.0 && fraction <= 1.0)) {
      throw std::invalid_argument(where + "'memory fraction' must be in (0, 1].");
    }

    RankMemoryBudget out;
    int rank = 0, node_rank = 0;
    MPI_Comm node;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &node_rank);
    MPI_Comm_size(node, &out.ranks_on_node);

    out.resident = residentBytes();
    std::uint64_t node_resident = 0;
    MPI_Allreduce(&out.resident, &node_resident, 1, MPI_UINT64_T, MPI_SUM, node);

    // one reader per node, so its ranks share one reading
    std::uint64_t reading[2] = {0, static_cast<std::uint64_t>(MemorySource::Unknown)};
    if (node_rank == 0) {
      const NodeMemory nm = nodeAvailableMemory(node_resident);
      out.sources = nm.sources;
      reading[0] = nm.bytes;
      reading[1] = static_cast<std::uint64_t>(nm.bound);
    }
    MPI_Bcast(reading, 2, MPI_UINT64_T, 0, node);
    MPI_Comm_free(&node);
    out.node_available = reading[0];
    const MemorySource node_bound = static_cast<MemorySource>(reading[1]);

    int found = (node_bound != MemorySource::Unknown) ? 1 : 0, all_found = 0;
    MPI_Allreduce(&found, &all_found, 1, MPI_INT, MPI_MIN, comm);

    const long double share_ld = static_cast<long double>(fraction)*out.node_available/out.ranks_on_node;
    const std::uint64_t share = static_cast<std::uint64_t>(std::floor(share_ld));
    std::uint64_t min_share = 0;
    MPI_Allreduce(&share, &min_share, 1, MPI_UINT64_T, MPI_MIN, comm);
    int candidate = (share == min_share) ? rank : INT_MAX;
    MPI_Allreduce(&candidate, &out.bound_rank, 1, MPI_INT, MPI_MIN, comm);
    std::uint64_t binder[3] = {static_cast<std::uint64_t>(node_bound), out.node_available,
                               static_cast<std::uint64_t>(out.ranks_on_node)};
    MPI_Bcast(binder, 3, MPI_UINT64_T, out.bound_rank, comm);
    out.bound_node_available = binder[1];
    out.bound_ranks_on_node = static_cast<int>(binder[2]);

    char buf[320];
    if (budget_mb > 0.0) {
      const long double b = static_cast<long double>(budget_mb)*1048576.0L;
      out.bytes = (b >= 9.0e18L) ? 9000000000000000000ULL : static_cast<std::uint64_t>(b);
      out.from_deck = true;
      out.bound = MemorySource::Deck;
      std::snprintf(buf, sizeof(buf), "**** Memory budget per rank: %.1f MB from 'memory budget per rank'",
                    static_cast<double>(out.bytes)/1048576.0);
      out.text = buf;
      return out;
    }
    if (all_found == 0) {
      throw std::runtime_error(where + "the available memory could not be read on every node; "
                               "set 'memory budget per rank' in MB.");
    }
    out.bytes = min_share;
    out.bound = static_cast<MemorySource>(binder[0]);
    std::snprintf(buf, sizeof(buf), "**** Memory budget per rank: %.1f MB = %.3g x %.1f MB available / %d ranks"
                  " on the node of rank %d, bound by %s", static_cast<double>(out.bytes)/1048576.0, fraction,
                  static_cast<double>(out.bound_node_available)/1048576.0, out.bound_ranks_on_node, out.bound_rank,
                  memorySourceName(out.bound));
    out.text = buf;
    return out;
  }

}

#endif

#include "memoryInfo.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using namespace MrHyDE;
namespace fs = std::filesystem;

static int failures = 0;

static void expect(const bool ok, const std::string & what) {
  if (!ok) {
    std::cout << "FAIL: " << what << std::endl;
    ++failures;
  }
}

static void put(const fs::path & file, const std::string & text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file) << text;
}

static std::uint64_t find(const std::vector<MemoryReading> & r, const MemorySource s) {
  for (const MemoryReading & m : r) {
    if (m.source == s) {
      return m.bytes;
    }
  }
  return 0;
}

static void clearSlurm() {
  unsetenv("SLURM_MEM_PER_NODE");
  unsetenv("SLURM_MEM_PER_CPU");
  unsetenv("SLURM_CPUS_ON_NODE");
}

int main(int argc, char ** argv) {
  const fs::path top = fs::absolute((argc > 1) ? argv[1] : "memory_parse_root");
  fs::remove_all(top);
  clearSlurm();
  const std::uint64_t GiB = 1073741824ULL, MiB = 1048576ULL;
  const std::string v1_unlimited = "9223372036854771712\n";

  // cgroup v2 under a SLURM step, limit two levels above the task
  {
    const fs::path r = top/"v2";
    put(r/"proc/meminfo", "MemTotal:       263842244 kB\nMemFree:         1000000 kB\nMemAvailable:    8000000 kB\n");
    put(r/"proc/self/cgroup", "0::/system.slice/slurmstepd.scope/job_1/step_0/user/task_0\n");
    put(r/"proc/self/mountinfo",
        "25 1 0:22 / /proc rw,nosuid shared:13 - proc proc rw\n"
        "30 25 0:26 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw,nsdelegate\n");
    const fs::path job = r/"sys/fs/cgroup/system.slice/slurmstepd.scope/job_1";
    put(r/"sys/fs/cgroup/system.slice/memory.max", "max\n");
    put(r/"sys/fs/cgroup/system.slice/memory.current", "99999999999\n");
    put(job/"memory.max", std::to_string(4*GiB) + "\n");
    put(job/"memory.current", std::to_string(GiB) + "\n");
    put(job/"step_0/memory.max", "max\n");
    put(job/"step_0/memory.current", std::to_string(512*MiB) + "\n");
    put(job/"step_0/user/task_0/memory.max", "max\n");
    put(job/"step_0/user/task_0/memory.current", "100\n");
    NodeMemory nm = nodeAvailableMemory(0, r.string());
    expect(find(nm.sources, MemorySource::MemAvailable) == 8000000ULL*1024, "v2 tree: MemAvailable");
    expect(find(nm.sources, MemorySource::CgroupV2) == 3*GiB, "v2 tree: job limit minus usage");
    expect(nm.bound == MemorySource::CgroupV2 && nm.bytes == 3*GiB, "v2 tree: cgroup binds");
    expect(nm.sources.size() == 2, "v2 tree: two sources");

    // a tighter step limit below the job's wins
    put(job/"step_0/memory.max", std::to_string(2*GiB) + "\n");
    put(job/"step_0/memory.current", std::to_string(1536*MiB) + "\n");
    nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 512*MiB && nm.bound == MemorySource::CgroupV2, "v2 tree: tightest level binds");

    // usage above the limit leaves nothing
    put(job/"memory.current", std::to_string(5*GiB) + "\n");
    nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 0 && nm.bound == MemorySource::CgroupV2, "v2 tree: usage over the limit gives 0");
  }

  // cgroup v2 mounted at a namespaced subtree
  {
    const fs::path r = top/"v2ns";
    put(r/"proc/self/cgroup", "0::/job_7/step_0\n");
    put(r/"proc/self/mountinfo", "30 25 0:26 /job_7 /sys/fs/cgroup rw,relatime shared:4 - cgroup2 cgroup2 rw\n");
    put(r/"sys/fs/cgroup/step_0/memory.max", std::to_string(GiB) + "\n");
    put(r/"sys/fs/cgroup/step_0/memory.current", std::to_string(768*MiB) + "\n");
    put(r/"sys/fs/cgroup/memory.max", std::to_string(2*GiB) + "\n");
    put(r/"sys/fs/cgroup/memory.current", std::to_string(GiB) + "\n");
    const NodeMemory nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 256*MiB && nm.bound == MemorySource::CgroupV2 && nm.sources.size() == 1,
           "namespaced v2: mount root stripped, the step level read");
  }

  // a container sees its own cgroup as the root
  {
    const fs::path r = top/"v2root";
    put(r/"proc/self/cgroup", "0::/\n");
    put(r/"proc/self/mountinfo", "30 25 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
    put(r/"sys/fs/cgroup/memory.max", std::to_string(2*GiB) + "\n");
    put(r/"sys/fs/cgroup/memory.current", std::to_string(256*MiB) + "\n");
    NodeMemory nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 2*GiB - 256*MiB, "container v2: limit at the mount point");

    // a written trajectory file fills the cgroup with page cache, which is reclaimable
    put(r/"sys/fs/cgroup/memory.current", std::to_string(2*GiB - MiB) + "\n");
    put(r/"sys/fs/cgroup/memory.stat", "anon 268435456\nfile 1879048192\nactive_file " + std::to_string(GiB)
        + "\ninactive_file " + std::to_string(767*MiB) + "\nshmem 0\n");
    nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 2*GiB - 256*MiB, "container v2: file cache counts as available");
    put(r/"sys/fs/cgroup/memory.stat", "active_file " + std::to_string(3*GiB) + "\n");
    nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 2*GiB, "container v2: file cache above usage leaves the whole limit");
    put(r/"sys/fs/cgroup/memory.current", std::to_string(256*MiB) + "\n");
    fs::remove(r/"sys/fs/cgroup/memory.stat");
  }

  // cgroup v1: the memory hierarchy, not the first one listed
  {
    const fs::path r = top/"v1";
    put(r/"proc/self/cgroup",
        "12:cpu,cpuacct:/slurm/uid_5/job_9/step_0\n11:memory:/slurm/uid_5/job_9/step_0\n1:name=systemd:/user.slice\n");
    put(r/"proc/self/mountinfo",
        "41 30 0:36 / /sys/fs/cgroup/cpu,cpuacct rw,nosuid shared:21 - cgroup cgroup rw,cpu,cpuacct\n"
        "40 30 0:35 / /sys/fs/cgroup/memory rw,nosuid shared:20 - cgroup cgroup rw,memory\n");
    const fs::path m = r/"sys/fs/cgroup/memory";
    put(m/"memory.limit_in_bytes", v1_unlimited);
    put(m/"memory.usage_in_bytes", std::to_string(100*GiB) + "\n");
    put(m/"slurm/uid_5/job_9/memory.limit_in_bytes", std::to_string(6*GiB) + "\n");
    put(m/"slurm/uid_5/job_9/memory.usage_in_bytes", std::to_string(2*GiB) + "\n");
    put(m/"slurm/uid_5/job_9/step_0/memory.limit_in_bytes", v1_unlimited);
    put(m/"slurm/uid_5/job_9/step_0/memory.usage_in_bytes", "1000\n");
    NodeMemory nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 4*GiB && nm.bound == MemorySource::CgroupV1 && nm.sources.size() == 1,
           "v1 tree: job limit minus usage, unlimited levels skipped");

    // v1 counts the subtree's cache under total_, and the level's own under the bare names
    put(m/"slurm/uid_5/job_9/memory.stat", "cache 1610612736\nactive_file 1\ninactive_file 1\ntotal_active_file "
        + std::to_string(GiB) + "\ntotal_inactive_file " + std::to_string(512*MiB) + "\n");
    nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 5*GiB + 512*MiB, "v1 tree: total file cache counts as available");

    // no limit anywhere gives no reading rather than a bogus 8 EiB bound
    put(m/"slurm/uid_5/job_9/memory.limit_in_bytes", v1_unlimited);
    expect(nodeAvailableMemory(0, r.string()).sources.empty(), "v1 tree: unlimited everywhere gives no source");
  }

  // hybrid hierarchy: both versions present
  {
    const fs::path r = top/"hybrid";
    put(r/"proc/self/cgroup", "11:memory:/job_3\n0::/job_3\n");
    put(r/"proc/self/mountinfo",
        "40 30 0:35 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n"
        "42 30 0:37 / /sys/fs/cgroup/unified rw - cgroup2 cgroup2 rw\n");
    put(r/"sys/fs/cgroup/memory/job_3/memory.limit_in_bytes", std::to_string(3*GiB) + "\n");
    put(r/"sys/fs/cgroup/memory/job_3/memory.usage_in_bytes", std::to_string(GiB) + "\n");
    put(r/"sys/fs/cgroup/unified/job_3/memory.max", "max\n");
    put(r/"sys/fs/cgroup/unified/job_3/memory.current", "1\n");
    const NodeMemory nm = nodeAvailableMemory(0, r.string());
    expect(nm.bytes == 2*GiB && nm.bound == MemorySource::CgroupV1 && find(nm.sources, MemorySource::CgroupV2) == 0
           && nm.sources.size() == 1, "hybrid: v1 limit read, v2 'max' everywhere gives no reading");
  }

  // malformed and missing files give no reading
  {
    const fs::path r = top/"bad";
    put(r/"proc/meminfo", "MemAvailable:    abc kB\n");
    put(r/"proc/self/cgroup", "garbage\n");
    expect(nodeAvailableMemory(0, r.string()).bound == MemorySource::Unknown, "malformed files: no source");
    expect(nodeAvailableMemory(0, (top/"missing").string()).sources.empty(), "missing tree: no source");
  }

  // SLURM: per node, per cpu, less what the job's ranks hold
  {
    const std::string empty = (top/"missing").string();
    setenv("SLURM_MEM_PER_NODE", "2048", 1);
    NodeMemory nm = nodeAvailableMemory(512*MiB, empty);
    expect(nm.bound == MemorySource::SlurmMemPerNode && nm.bytes == 1536*MiB, "SLURM_MEM_PER_NODE less resident");
    nm = nodeAvailableMemory(4*GiB, empty);
    expect(nm.bytes == 0, "SLURM_MEM_PER_NODE below resident gives 0");
    setenv("SLURM_MEM_PER_NODE", "0", 1);
    setenv("SLURM_MEM_PER_CPU", "1000", 1);
    setenv("SLURM_CPUS_ON_NODE", "4", 1);
    nm = nodeAvailableMemory(0, empty);
    expect(nm.bound == MemorySource::SlurmMemPerCpu && nm.bytes == 4000*MiB, "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE");
    setenv("SLURM_CPUS_ON_NODE", "4x", 1);
    expect(nodeAvailableMemory(0, empty).sources.empty(), "malformed SLURM_CPUS_ON_NODE ignored");

    // SLURM loses to a tighter cgroup on the same node
    setenv("SLURM_CPUS_ON_NODE", "4", 1);
    nm = nodeAvailableMemory(0, (top/"v2root").string());
    expect(nm.bound == MemorySource::CgroupV2 && nm.sources.size() == 2, "cgroup tighter than SLURM binds");
    clearSlurm();
  }

  fs::remove_all(top);
  if (failures == 0) {
    std::cout << "PASS: memory parse" << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

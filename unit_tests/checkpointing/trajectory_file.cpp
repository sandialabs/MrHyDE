#include "trajectoryFile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <csignal>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

using namespace MrHyDE;

static int checks = 0, failures = 0;

static void expect(const bool ok, const std::string & what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << std::endl;
  }
}

template<class E>
static bool throwsWith(const std::function<void()> & f, const std::vector<std::string> & words = {}) {
  try {
    f();
  }
  catch (const E & e) {
    const std::string msg = e.what();
    for (const std::string & w : words) {
      if (msg.find(w) == std::string::npos) {
        std::cout << "  message '" << msg << "' lacks '" << w << "'" << std::endl;
        return false;
      }
    }
    return true;
  }
  return false;
}

static bool exists(const std::string & path) {
  struct stat st;
  return ::stat(path.c_str(), &st) == 0;
}

// Random bits plus the values a byte-level round trip must keep: signed zero, denormals, infinities, a NaN payload.
static std::vector<double> slotData(std::mt19937_64 & rng, const size_t n) {
  std::vector<double> x(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t bits = rng();
    std::memcpy(&x[i], &bits, sizeof(double));
  }
  const double specials[] = {-0.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
  for (size_t i = 0; i < 5 && i < n; ++i) {
    x[(rng() % n)] = specials[i];
  }
  return x;
}

static bool sameBits(const std::vector<double> & a, const std::vector<double> & b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(double)) == 0;
}

static std::string pathOf(const std::string & dir, const std::string & tag, const int rank) {
  return dir + "/" + tag + ".r" + std::to_string(rank) + ".bin";
}

// Writes every slot in one random order, reads them in another, and overwrites a few.
static void roundTrip(const std::string & dir, const size_t slots, const size_t n, const bool bypass, std::mt19937_64 & rng) {
  const std::string what = "round trip (" + std::to_string(slots) + " x " + std::to_string(n)
                           + (bypass ? ", cache bypass)" : ")");
  std::vector<std::vector<double> > data(slots);
  std::string path;
  {
    TrajectoryFile f(dir, "state", 3, slots, n, bypass);
    path = f.path();
    expect(path == pathOf(dir, "state", 3), what + ": path " + path);
    // the name is gone once open; the preallocated size is read through the descriptor
    expect(!exists(path), what + ": no name in the directory while open");
    expect(f.fileBytes() == static_cast<long long>(slots*n*sizeof(double)), what + ": preallocated size");

    std::vector<size_t> order(slots);
    for (size_t k = 0; k < slots; ++k) order[k] = k;
    std::shuffle(order.begin(), order.end(), rng);
    for (const size_t k : order) {
      data[k] = slotData(rng, n);
      f.write(k, data[k].data(), n);
    }
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<double> y(n);
    bool all = true;
    for (const size_t k : order) {
      std::fill(y.begin(), y.end(), 0.0);
      f.read(k, y.data(), n);
      all = all && sameBits(y, data[k]);
    }
    expect(all, what + ": every slot read back bit for bit");

    for (size_t i = 0; i < std::min<size_t>(slots, 7); ++i) {
      const size_t k = order[i];
      data[k] = slotData(rng, n);
      f.write(k, data[k].data(), n);
    }
    all = true;
    for (size_t k = 0; k < slots; ++k) {
      f.read(k, y.data(), n);
      all = all && sameBits(y, data[k]);
    }
    expect(all, what + ": overwritten slots read back, the rest unchanged");

    const size_t extra = std::min<size_t>(slots, 7);
    expect(f.bytesWritten() == (slots + extra)*n*sizeof(double), what + ": bytes written counter");
    expect(f.bytesRead() == 2*slots*n*sizeof(double), what + ": bytes read counter");
    expect(f.secondsWritten() > 0.0 && f.secondsRead() > 0.0, what + ": time counters");
    expect(f.fileBytes() == static_cast<long long>(slots*n*sizeof(double)), what + ": size unchanged by writes");
  }
  expect(!exists(path), what + ": file removed by the destructor");
}

static void run(const std::string & root) {
  std::mt19937_64 rng(20261116);

  // a directory two levels deep that does not exist yet
  const std::string dir = root + "/node_local/run";
  roundTrip(dir, 257, 1031, false, rng);
  expect(exists(dir), "missing directories created");
  roundTrip(dir, 64, 4096, true, rng);
  roundTrip(dir, 3, 300001, false, rng);
  roundTrip(dir, 1, 1, false, rng);

  {
    // two trajectories of one rank, and one trajectory of two ranks, interleaved
    const size_t slots = 40, n = 777;
    TrajectoryFile state(dir, "state", 0, slots, n);
    TrajectoryFile tangent(dir, "tangent", 0, slots, n);
    TrajectoryFile other_rank(dir, "state", 1, slots, n, true);
    std::vector<std::vector<double> > a(slots), b(slots), c(slots);
    for (size_t k = 0; k < slots; ++k) {
      a[k] = slotData(rng, n);
      b[k] = slotData(rng, n);
      c[k] = slotData(rng, n);
    }
    for (size_t k = 0; k < slots; ++k) {
      state.write(k, a[k].data(), n);
      tangent.write(slots - 1 - k, b[slots - 1 - k].data(), n);
      other_rank.write(k, c[k].data(), n);
    }
    std::vector<double> y(n);
    bool ok = true;
    for (size_t i = 0; i < slots; ++i) {
      const size_t k = (i*17) % slots;
      state.read(k, y.data(), n);
      ok = ok && sameBits(y, a[k]);
      tangent.read(k, y.data(), n);
      ok = ok && sameBits(y, b[k]);
      other_rank.read(slots - 1 - k, y.data(), n);
      ok = ok && sameBits(y, c[slots - 1 - k]);
    }
    expect(ok, "three files open at once keep their own data");
    expect(state.path() != tangent.path() && state.path() != other_rank.path(), "three distinct paths");

    // a second object on the same path gets a new file and leaves the live one untouched
    {
      TrajectoryFile again(dir, "state", 0, slots, n);
      const std::vector<double> z = slotData(rng, n);
      again.write(5, z.data(), n);
      again.read(5, y.data(), n);
      expect(sameBits(y, z), "a second object on a live path keeps its own data");
    }
    state.read(5, y.data(), n);
    expect(sameBits(y, a[5]), "the live file is untouched by a second object on its path");

    expect(throwsWith<std::out_of_range>([&]() { state.write(slots, y.data(), n); }, {state.path()}),
           "slot past the end throws");
    expect(throwsWith<std::invalid_argument>([&]() { state.read(0, y.data(), n - 1); }, {state.path()}),
           "wrong slot length throws");
  }

  {
    // a stale file from a dead run: longer than the new one and full of junk
    const std::string stale = pathOf(dir, "state", 7);
    {
      FILE * fp = std::fopen(stale.c_str(), "wb");
      std::vector<double> junk(5000, 12345.0);
      std::fwrite(junk.data(), sizeof(double), junk.size(), fp);
      std::fclose(fp);
    }
    TrajectoryFile f(dir, "state", 7, 4, 100);
    expect(f.fileBytes() == 4*100*8, "stale file cut to the new size");
    expect(!exists(stale), "stale file name removed");
    std::vector<double> y(100, -1.0);
    expect(throwsWith<std::runtime_error>([&]() { f.read(2, y.data(), 100); }, {f.path(), "before it was written"}),
           "reading a slot never written throws");
    expect(!f.written(2), "slot 2 not written");
    std::vector<double> x = slotData(rng, 100);
    f.write(2, x.data(), 100);
    f.read(2, y.data(), 100);
    expect(sameBits(x, y) && f.written(2), "written after the stale file was reset");
  }

  {
    // a lock held on the path (a writer between its open and unlink) is refused
    const std::string held = pathOf(dir, "state", 8);
    const int fd = ::open(held.c_str(), O_RDWR | O_CREAT, 0600);
    expect(fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0, "test holds a lock on " + held);
    expect(throwsWith<std::runtime_error>([&]() { TrajectoryFile f(dir, "state", 8, 2, 2); },
                                          {held, "held by another TrajectoryFile"}),
           "a locked path throws");
    expect(exists(held), "the locked file is left to its holder");
    ::close(fd);
    ::unlink(held.c_str());
  }

  {
    // a process killed with the file open leaves no name behind
    const std::string crash = pathOf(dir, "crash", 0);
    std::cout.flush();
    const pid_t pid = ::fork();
    if (pid == 0) {
      try {
        TrajectoryFile f(dir, "crash", 0, 16, 1024);
        std::vector<double> x(1024, 1.0);
        f.write(0, x.data(), 1024);
        ::kill(::getpid(), SIGKILL);
      }
      catch (...) {
      }
      ::_exit(1);
    }
    int status = 0;
    expect(pid > 0 && ::waitpid(pid, &status, 0) == pid, "child started and reaped");
    expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL, "child killed by SIGKILL");
    expect(!exists(crash), "no file left by the killed child");
  }

  // an unwritable directory, unless running as root, which ignores the mode
  const std::string locked = root + "/read_only";
  ::mkdir(locked.c_str(), 0500);
  if (::geteuid() != 0) {
    expect(throwsWith<std::runtime_error>([&]() { TrajectoryFile f(locked, "state", 0, 2, 2); },
                                          {pathOf(locked, "state", 0), std::strerror(EACCES)}),
           "an unwritable directory throws, naming the path and the system error");
    expect(throwsWith<std::runtime_error>([&]() { TrajectoryFile f(locked + "/sub", "state", 0, 2, 2); },
                                          {locked + "/sub", std::strerror(EACCES)}),
           "a directory that cannot be created throws");
  }
  ::chmod(locked.c_str(), 0700);

  // a path component that is a regular file
  const std::string plain = root + "/plain_file";
  std::fclose(std::fopen(plain.c_str(), "w"));
  expect(throwsWith<std::runtime_error>([&]() { TrajectoryFile f(plain + "/dir", "state", 0, 2, 2); }, {plain}),
         "a file where a directory should be throws");

  expect(throwsWith<std::invalid_argument>([&]() { TrajectoryFile f(dir, "state", 0, 0, 2); }), "zero slots throws");
  expect(throwsWith<std::invalid_argument>([&]() { TrajectoryFile f(dir, "state", 0, size_t(1) << 40, size_t(1) << 40); }),
         "offset overflow throws");

  ::unlink(plain.c_str());
  ::rmdir(locked.c_str());
  ::rmdir(dir.c_str());
  ::rmdir((root + "/node_local").c_str());
  expect(::rmdir(root.c_str()) == 0, "no files left behind in " + root);
}

int main(int argc, char ** argv) {
  std::string base = (argc > 1) ? argv[1] : "";
  if (base.empty() && std::getenv("TMPDIR")) base = std::getenv("TMPDIR");
  if (base.empty()) base = "/tmp";
  std::string templ = base + "/trajectory_file_XXXXXX";
  std::vector<char> buf(templ.begin(), templ.end());
  buf.push_back('\0');
  if (::mkdtemp(buf.data()) == nullptr) {
    std::cout << "trajectory_file: cannot create a test directory under " << base << ": " << std::strerror(errno) << std::endl;
    return 1;
  }
  try {
    run(std::string(buf.data()));
  }
  catch (const std::exception & e) {
    expect(false, std::string("unexpected exception: ") + e.what());
  }
  std::cout << "trajectory_file: " << checks << " checks, " << failures << " failed" << std::endl;
  return failures == 0 ? 0 : 1;
}

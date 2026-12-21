/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_TRAJECTORY_FILE_H
#define MRHYDE_TRAJECTORY_FILE_H

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/vfs.h>
#endif

namespace MrHyDE {

  // True when 'dir' is on tmpfs or ramfs, whose files live in RAM; false where that cannot be told.
  inline bool trajectoryDirectoryInRam(const std::string & dir) {
#if defined(__linux__)
    struct statfs fs;
    if (::statfs(dir.c_str(), &fs) != 0) {
      return false;
    }
    const unsigned long type = static_cast<unsigned long>(fs.f_type);
    return type == 0x01021994UL || type == 0x858458f6UL;    // TMPFS_MAGIC, RAMFS_MAGIC
#else
    (void)dir;
    return false;
#endif
  }

  // One rank's states of one trajectory in '<dir>/<tag>.r<rank>.bin': fixed-length slots, deleted with the object.
  class TrajectoryFile {

  public:

    TrajectoryFile(const std::string & dir, const std::string & tag, const int rank,
                   const size_t num_slots, const size_t slot_length, const bool bypass_cache = false)
      : path_(dir + "/" + tag + ".r" + std::to_string(rank) + ".bin"),
        num_slots_(num_slots), slot_length_(slot_length), bypass_cache_(bypass_cache) {

      if (num_slots == 0 || slot_length == 0) {
        throw std::invalid_argument("TrajectoryFile '" + path_ + "': needs at least one slot of at least one double.");
      }
      const uint64_t max_bytes = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
      if (slot_length > max_bytes/sizeof(double)/num_slots) {
        throw std::invalid_argument("TrajectoryFile '" + path_ + "': " + std::to_string(num_slots) + " slots of "
                                    + std::to_string(slot_length) + " doubles overflow the file offset.");
      }
      written_.assign(num_slots, false);

      makeDirectories(dir);

      fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
      if (fd_ < 0) {
        throw error("open", errno);
      }

      // A held lock is a live writer on the same path; an unlocked file is left over from a dead run and is truncated.
      if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
        const int err = errno;
        if (err != ENOLCK && err != ENOTSUP && err != EOPNOTSUPP && err != EINVAL && err != ENOSYS) {
          ::close(fd_);
          fd_ = -1;
          if (err == EWOULDBLOCK) {
            throw std::runtime_error("TrajectoryFile '" + path_ + "' is held by another TrajectoryFile in this or"
                                     " another process (same directory, tag and rank): " + std::strerror(err));
          }
          throw error("flock", err);
        }
      }

      // Unlinked once open, so the blocks are freed when the process exits, crash included; a restart would need the name kept.
      if (::unlink(path_.c_str()) != 0) {
        const int err = errno;
        ::close(fd_);
        fd_ = -1;
        throw error("unlink", err);
      }

      try {
        this->allocate();
#if defined(__APPLE__)
        if (bypass_cache_ && ::fcntl(fd_, F_NOCACHE, 1) == -1) {
          throw error("fcntl(F_NOCACHE)", errno);
        }
#endif
      }
      catch (...) {
        ::close(fd_);
        fd_ = -1;
        throw;
      }
    }

    ~TrajectoryFile() {
      if (fd_ >= 0) {
        ::close(fd_);
      }
    }

    TrajectoryFile(const TrajectoryFile &) = delete;
    TrajectoryFile & operator=(const TrajectoryFile &) = delete;

    void write(const size_t k, const double * x, const size_t n) {
      this->checkSlot(k, n);
      const auto start = std::chrono::steady_clock::now();
      this->transfer(true, k, reinterpret_cast<char *>(const_cast<double *>(x)));
      this->dropCached(k, true);
      written_[k] = true;
      seconds_written_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      bytes_written_ += slotBytes();
    }

    void read(const size_t k, double * x, const size_t n) {
      this->checkSlot(k, n);
      if (!written_[k]) {
        throw std::runtime_error("TrajectoryFile '" + path_ + "': slot " + std::to_string(k)
                                 + " read before it was written.");
      }
      const auto start = std::chrono::steady_clock::now();
      this->transfer(false, k, reinterpret_cast<char *>(x));
      this->dropCached(k, false);
      seconds_read_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      bytes_read_ += slotBytes();
    }

    const std::string & path() const { return path_; }
    size_t numSlots() const { return num_slots_; }
    size_t slotLength() const { return slot_length_; }
    bool bypassCache() const { return bypass_cache_; }
    bool written(const size_t k) const { return k < num_slots_ && written_[k]; }

    long long fileBytes() const {
      struct stat st;
      return ::fstat(fd_, &st) == 0 ? static_cast<long long>(st.st_size) : -1;
    }

    uint64_t bytesWritten() const { return bytes_written_; }
    uint64_t bytesRead() const { return bytes_read_; }
    double secondsWritten() const { return seconds_written_; }
    double secondsRead() const { return seconds_read_; }

  private:

    size_t slotBytes() const { return slot_length_*sizeof(double); }

    std::runtime_error error(const std::string & what, const int err) const {
      return std::runtime_error("TrajectoryFile: " + what + " '" + path_ + "': " + std::strerror(err));
    }

    static void makeDirectories(const std::string & dir) {
      if (dir.empty()) {
        throw std::invalid_argument("TrajectoryFile: empty directory name.");
      }
      size_t end = 0;
      while (end != std::string::npos) {
        end = dir.find('/', end + 1);
        const std::string part = dir.substr(0, end);
        if (::mkdir(part.c_str(), 0700) != 0) {
          const int err = errno;
          struct stat st;
          if (::stat(part.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            throw std::runtime_error("TrajectoryFile: mkdir '" + part + "': "
                                     + std::strerror(err == EEXIST ? ENOTDIR : err));
          }
        }
      }
    }

    void allocate() {
      const off_t bytes = static_cast<off_t>(num_slots_*slotBytes());
      if (::ftruncate(fd_, 0) != 0) {
        throw error("ftruncate", errno);
      }
#if defined(__linux__)
      // fallocate(2) rather than glibc's posix_fallocate, which emulates an unsupported call by writing every block
      int rc = 0;
      do {
        rc = ::fallocate(fd_, 0, 0, bytes);
      } while (rc != 0 && errno == EINTR);
      if (rc == 0) {
        return;
      }
      // a file system without fallocate gets a sparse file; any other error, such as ENOSPC, is fatal
      const int err = errno;
      if (err != EOPNOTSUPP && err != ENOSYS && err != EINVAL) {
        throw error("fallocate", err);
      }
#endif
      if (::ftruncate(fd_, bytes) != 0) {
        throw error("ftruncate", errno);
      }
    }

    void checkSlot(const size_t k, const size_t n) const {
      if (k >= num_slots_) {
        throw std::out_of_range("TrajectoryFile '" + path_ + "': slot " + std::to_string(k) + " of "
                                + std::to_string(num_slots_) + ".");
      }
      if (n != slot_length_) {
        throw std::invalid_argument("TrajectoryFile '" + path_ + "': " + std::to_string(n)
                                    + " doubles for a slot of " + std::to_string(slot_length_) + ".");
      }
    }

    // pread and pwrite may move fewer bytes than asked; 1 GiB calls stay below the INT_MAX limit some systems impose
    void transfer(const bool writing, const size_t k, char * buf) {
      const size_t bytes = slotBytes();
      const off_t base = static_cast<off_t>(k*bytes);
      const size_t max_chunk = size_t(1) << 30;
      size_t done = 0;
      while (done < bytes) {
        const size_t chunk = std::min(bytes - done, max_chunk);
        const off_t offset = base + static_cast<off_t>(done);
        const ssize_t moved = writing ? ::pwrite(fd_, buf + done, chunk, offset)
                                      : ::pread(fd_, buf + done, chunk, offset);
        if (moved < 0 && errno == EINTR) {
          continue;
        }
        if (moved < 0) {
          throw error(std::string(writing ? "pwrite" : "pread") + " of slot " + std::to_string(k) + " in", errno);
        }
        if (moved == 0) {
          throw std::runtime_error("TrajectoryFile '" + path_ + "': " + (writing ? "pwrite" : "pread") + " of slot "
                                   + std::to_string(k) + " stopped at byte " + std::to_string(offset)
                                   + " (file shorter than " + std::to_string(num_slots_*bytes) + " bytes).");
        }
        done += static_cast<size_t>(moved);
      }
    }

    void dropCached(const size_t k, const bool after_write) {
#if defined(__linux__)
      if (!bypass_cache_) {
        return;
      }
      const off_t offset = static_cast<off_t>(k*slotBytes());
      const off_t bytes = static_cast<off_t>(slotBytes());
      // FADV_DONTNEED drops only clean pages, so write the slot back first
      if (after_write &&
          ::sync_file_range(fd_, offset, bytes, SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE
                                                | SYNC_FILE_RANGE_WAIT_AFTER) != 0 &&
          ::fdatasync(fd_) != 0) {
        throw error("fdatasync", errno);
      }
      ::posix_fadvise(fd_, offset, bytes, POSIX_FADV_DONTNEED);
#else
      (void)k;
      (void)after_write;
#endif
    }

    std::string path_;
    size_t num_slots_, slot_length_;
    bool bypass_cache_;
    int fd_ = -1;
    std::vector<bool> written_;
    uint64_t bytes_written_ = 0, bytes_read_ = 0;
    double seconds_written_ = 0.0, seconds_read_ = 0.0;
  };

}

#endif

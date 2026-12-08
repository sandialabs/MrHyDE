/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_PARAMETER_FILE_H
#define MRHYDE_PARAMETER_FILE_H

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "Teuchos_ParameterList.hpp"

namespace MrHyDE {

  // 'text', the default: Matrix Market files through rank 0; 'binary': one file per rank, gradient files included.
  inline bool binaryParameterFiles(const Teuchos::ParameterList & analysis, const std::string & key) {
    if (!analysis.isParameter(key)) {
      return false;
    }
    const std::string format = analysis.get<std::string>(key);
    TEUCHOS_TEST_FOR_EXCEPTION(format != "text" && format != "binary", std::runtime_error,
                               "Error: 'Analysis: " + key + "' must be text or binary, not '" + format + "'.");
    return format == "binary";
  }

  // Start of one rank's binary parameter file; the row ids and then one block of values per time step follow it.
  struct ParameterFileHeader {
    char tag[8] = {'M','r','H','y','D','E','p','f'};
    uint64_t version = 1;
    uint64_t num_ranks = 0;
    uint64_t rank = 0;
    uint64_t global_rows = 0;
    uint64_t local_rows = 0;
    uint64_t num_steps = 0;
    uint64_t layout_check = 0;
    uint64_t dump_id = 0;
  };

  static_assert(sizeof(ParameterFileHeader) == 72, "ParameterFileHeader must have no padding");

  inline off_t parameterStepOffset(const uint64_t local_rows, const size_t t) {
    return static_cast<off_t>(sizeof(ParameterFileHeader) + (1 + t)*local_rows*sizeof(double));
  }

  // FNV-1a over the sorted ids, so the order they come in does not matter.
  inline uint64_t hashSortedIds(std::vector<uint64_t> ids) {
    std::sort(ids.begin(), ids.end());
    uint64_t h = 1469598103934665603ULL;
    for (const uint64_t id : ids) {
      for (int b=0; b<8; ++b) {
        h ^= (id >> (8*b)) & 0xffULL;
        h *= 1099511628211ULL;
      }
    }
    return h;
  }

  // Run step j gets each file step it overlaps, weighted by the overlap's share of step j. In units of
  // T/(file_steps*num_steps) every step boundary is an integer, so a run step inside one file step gets weight 1 exactly.
  inline std::vector<std::vector<std::pair<size_t,double> > > parameterStepWeights(const uint64_t file_steps,
                                                                                   const uint64_t num_steps) {
    std::vector<std::vector<std::pair<size_t,double> > > weights(num_steps);
    for (uint64_t j=0; j<num_steps; ++j) {
      const uint64_t lo = j*file_steps, hi = (j+1)*file_steps;
      for (uint64_t i=lo/num_steps; i*num_steps<hi; ++i) {
        const uint64_t overlap = std::min(hi, (i+1)*num_steps) - std::max(lo, i*num_steps);
        weights[j].push_back(std::make_pair(static_cast<size_t>(i),
                                            static_cast<double>(overlap)/static_cast<double>(file_steps)));
      }
    }
    return weights;
  }

  // out = sum of w*x over one run step's weights; the first product is assigned, so a weight of 1 copies x exactly.
  template<class T>
  void combineParameterSteps(const std::vector<std::pair<size_t,double> > & weights,
                             const std::map<size_t, std::vector<T> > & held, std::vector<T> & out) {
    const std::vector<T> & first = held.at(weights[0].first);
    out.resize(first.size());
    for (size_t r=0; r<out.size(); ++r) {
      out[r] = weights[0].second*first[r];
    }
    for (size_t k=1; k<weights.size(); ++k) {
      const std::vector<T> & x = held.at(weights[k].first);
      for (size_t r=0; r<out.size(); ++r) {
        out[r] += weights[k].second*x.at(r);
      }
    }
  }

  inline uint64_t newParameterDumpId() {
    std::random_device rd;
    const uint64_t clock = static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
    return ((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd())) ^ clock;
  }

  // pread and pwrite may move fewer bytes than asked; 1 GiB calls stay below the INT_MAX limit some systems impose
  inline void transferParameterBytes(const bool writing, const int fd, void * buf, const size_t bytes, const off_t base) {
    char * p = static_cast<char *>(buf);
    const size_t max_chunk = size_t(1) << 30;
    size_t done = 0;
    while (done < bytes) {
      const size_t chunk = std::min(bytes - done, max_chunk);
      const off_t offset = base + static_cast<off_t>(done);
      const ssize_t moved = writing ? ::pwrite(fd, p + done, chunk, offset)
                                    : ::pread(fd, p + done, chunk, offset);
      if (moved < 0 && errno == EINTR) {
        continue;
      }
      if (moved < 0) {
        throw std::runtime_error(std::strerror(errno));
      }
      if (moved == 0) {
        throw std::runtime_error("the file ends early");
      }
      done += static_cast<size_t>(moved);
    }
  }

  // Errors are thrown as the reason alone; the caller names the file.
  class ParameterFileWriter {

  public:

    ParameterFileWriter(const std::string & path, const ParameterFileHeader & header, const std::vector<int64_t> & ids)
      : local_rows_(header.local_rows) {
      fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
      if (fd_ < 0) {
        throw std::runtime_error(std::strerror(errno));
      }
      try {
        transferParameterBytes(true, fd_, const_cast<ParameterFileHeader *>(&header), sizeof(header), 0);
        transferParameterBytes(true, fd_, const_cast<int64_t *>(ids.data()), ids.size()*sizeof(int64_t), sizeof(header));
      }
      catch (...) {
        ::close(fd_);
        fd_ = -1;
        throw;
      }
    }

    ~ParameterFileWriter() {
      if (fd_ >= 0) {
        ::close(fd_);
      }
    }

    ParameterFileWriter(const ParameterFileWriter &) = delete;
    ParameterFileWriter & operator=(const ParameterFileWriter &) = delete;

    void writeStep(const size_t t, const double * x) {
      transferParameterBytes(true, fd_, const_cast<double *>(x), local_rows_*sizeof(double), parameterStepOffset(local_rows_, t));
    }

    // close(2) can report a write error that the writes did not
    void close() {
      const int fd = fd_;
      fd_ = -1;
      const int synced = ::fsync(fd);
      if (::close(fd) != 0 || synced != 0) {
        throw std::runtime_error(std::strerror(errno));
      }
    }

  private:

    uint64_t local_rows_;
    int fd_ = -1;
  };

  // Opening reads the header and checks it against the file's size.
  class ParameterFileReader {

  public:

    explicit ParameterFileReader(const std::string & path) {
      fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd_ < 0) {
        throw std::runtime_error(std::strerror(errno));
      }
      try {
        struct stat st;
        if (::fstat(fd_, &st) != 0) {
          throw std::runtime_error(std::strerror(errno));
        }
        const uint64_t bytes = static_cast<uint64_t>(st.st_size);
        if (bytes < sizeof(ParameterFileHeader)) {
          throw std::runtime_error("not a MrHyDE binary parameter file");
        }
        transferParameterBytes(false, fd_, &header_, sizeof(ParameterFileHeader), 0);
        const ParameterFileHeader expected;
        if (std::memcmp(header_.tag, expected.tag, sizeof(expected.tag)) != 0) {
          throw std::runtime_error("not a MrHyDE binary parameter file");
        }
        if (header_.version != expected.version) {
          throw std::runtime_error("unsupported format version " + std::to_string(header_.version));
        }
        // Divides instead of multiplying, so a corrupted header cannot overflow the size it describes.
        const uint64_t body = bytes - sizeof(ParameterFileHeader);
        const uint64_t block = header_.local_rows <= bytes/sizeof(double) ? header_.local_rows*sizeof(double) : 0;
        const bool sized = header_.local_rows == 0 ? body == 0
                         : block > 0 && body % block == 0 && body/block >= 1 && body/block - 1 == header_.num_steps;
        if (!sized) {
          throw std::runtime_error("the file holds " + std::to_string(bytes) + " bytes, but its header describes "
                                   + std::to_string(header_.local_rows) + " rows and "
                                   + std::to_string(header_.num_steps) + " time steps");
        }
      }
      catch (...) {
        ::close(fd_);
        fd_ = -1;
        throw;
      }
    }

    ~ParameterFileReader() {
      if (fd_ >= 0) {
        ::close(fd_);
      }
    }

    ParameterFileReader(const ParameterFileReader &) = delete;
    ParameterFileReader & operator=(const ParameterFileReader &) = delete;

    const ParameterFileHeader & header() const { return header_; }

    std::vector<int64_t> ids() const {
      std::vector<int64_t> ids(header_.local_rows);
      transferParameterBytes(false, fd_, ids.data(), ids.size()*sizeof(int64_t), sizeof(ParameterFileHeader));
      return ids;
    }

    void readStep(const size_t t, double * x) const {
      transferParameterBytes(false, fd_, x, header_.local_rows*sizeof(double), parameterStepOffset(header_.local_rows, t));
    }

  private:

    ParameterFileHeader header_;
    int fd_ = -1;
  };

}

#endif

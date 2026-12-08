/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
 ************************************************************************/

#include "exodusII.h"
#include <cctype>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

namespace MrHyDE {
namespace frequency_fields {

inline double number(Teuchos::ParameterList & input, const string & key, double fallback) {
  if (input.isType<int>(key)) return input.get<int>(key);
  if (input.isType<long long>(key)) return input.get<long long>(key);
  return input.get<double>(key, fallback);
}

inline vector<double> linspace(double first, double last, int count, const string & name) {
  TEUCHOS_TEST_FOR_EXCEPTION(count < 1 || !std::isfinite(first) || !std::isfinite(last) ||
                             last < first || (count > 1 && last == first),
                             std::runtime_error, "Invalid Frequency domain " << name << " range.");
  vector<double> values(count, first);
  if (count > 1) {
    for (int i = 1; i < count-1; ++i) {
      values[i] = first + (last-first)*(double(i)/(count-1));
    }
    values.back() = last;
  }
  return values;
}

inline vector<double> frequencies(Teuchos::ParameterList & input) {
  const string key = "frequency list";
  vector<double> values;
  if (input.isParameter(key)) {
    if (input.isType<Teuchos::Array<int>>(key)) {
      const auto & a = input.get<Teuchos::Array<int>>(key);
      values.assign(a.begin(), a.end());
    } else if (input.isType<Teuchos::Array<long long>>(key)) {
      const auto & a = input.get<Teuchos::Array<long long>>(key);
      values.assign(a.begin(), a.end());
    } else {
      const auto & a = input.get<Teuchos::Array<double>>(key);
      values.assign(a.begin(), a.end());
    }
  } else {
    TEUCHOS_TEST_FOR_EXCEPTION(!input.isParameter("min_frequency"), std::runtime_error,
                               "Frequency domain requires a frequency list or min_frequency.");
    double first = number(input, "min_frequency", 0.0);
    values = linspace(first, number(input, "max_frequency", first),
                      input.get<int>("nfrequency", 1), "frequency");
  }
  TEUCHOS_TEST_FOR_EXCEPTION(values.empty(), std::runtime_error, "Empty frequency list.");
  std::set<double> seen;
  for (double f : values) {
    TEUCHOS_TEST_FOR_EXCEPTION(!std::isfinite(f) || f < 0.0 || !seen.insert(f).second,
                               std::runtime_error, "Invalid or duplicate field frequency " << f);
  }
  return values;
}

inline vector<string> selection(Teuchos::ParameterList & input, const string & key) {
  if (!input.isParameter(key)) return {};
  if (input.isType<string>(key)) return {input.get<string>(key)};
  const auto & a = input.get<Teuchos::Array<string>>(key);
  return vector<string>(a.begin(), a.end());
}

// IOSS compares field names without case and assembles x/y/z components into vectors.
class OutputNames {
  std::map<std::pair<string,bool>, string> by_field;
  std::set<string> used;

public:
  const string & get(const string & name, bool vector_field) {
    auto entry = by_field.emplace(std::make_pair(name, vector_field), name);
    auto & output = entry.first->second;
    if (entry.second) {
      for (int i = 2; ; ++i) {
        string folded = output;
        std::transform(folded.begin(), folded.end(), folded.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (used.insert(folded).second) break;
        output = name + (vector_field ? "_vector" : "_scalar");
        if (i > 2) output += std::to_string(i);
      }
    }
    return output;
  }
};

// Every rank participates, including ranks with no points in this region.
inline vector<double> gather(const vector<double> & local, const vector<int> & counts,
                             const vector<int> & offsets, int rank, MPI_Comm comm) {
  vector<double> global;
  if (rank == 0) global.resize(offsets.back() + counts.back());
  MPI_Gatherv(local.data(), counts[rank], MPI_DOUBLE, global.data(), counts.data(),
              offsets.data(), MPI_DOUBLE, 0, comm);
  return global;
}

} // namespace frequency_fields

template<class Node>
void PostprocessManager<Node>::setupFrequencyFields() {
  auto & pp = settings->sublist("Postprocess");
  if (!pp.isSublist("Frequency domain")) return;
  auto & input = pp.sublist("Frequency domain");
  if (!input.get<bool>("save", false)) return;
  const string mode = input.get<string>("mode", "quadrature");
  if (mode == "structured") {
    if (Comm->getRank() == 0) {
      std::cout << "Frequency domain structured Exodus output is unavailable; "
                << "continuing with the configured postprocessing." << std::endl;
    }
    return;
  }
  TEUCHOS_TEST_FOR_EXCEPTION(mode != "quadrature", std::runtime_error,
                             "Unknown Frequency domain mode '" << mode << "'.");
  TEUCHOS_TEST_FOR_EXCEPTION(!isTD || mesh->getPhaseDimension() > 0, std::runtime_error,
                             "Frequency domain Exodus export requires a transient spatial mesh.");
  frequency_output = input.get<string>("output file", "results/FD");
  TEUCHOS_TEST_FOR_EXCEPTION(frequency_output.empty(), std::runtime_error, "Empty frequency-domain output file.");
  field_frequencies = frequency_fields::frequencies(input);
  field_dft_weights = decltype(field_dft_weights)("frequency field DFT weights", field_frequencies.size());
  field_phases.clear();
  if (input.isSublist("phase sweep")) {
    auto & sweep = input.sublist("phase sweep");
    if (sweep.get<bool>("save", false)) {
      field_phases = frequency_fields::linspace(frequency_fields::number(sweep, "min_phase", 0.0),
          frequency_fields::number(sweep, "max_phase", 350.0), sweep.get<int>("nphase", 36), "phase");
    }
  }

  // A side name in "blocks" is accepted for decks using a single selection list.
  std::set<string> volumes, sides;
  auto blocks = frequency_fields::selection(input, "blocks");
  auto boundaries = frequency_fields::selection(input, "sidesets");
  if (!input.isParameter("blocks") && !input.isParameter("sidesets")) blocks.push_back("ALL");
  for (const auto & name : blocks) {
    if (name == "ALL") volumes.insert(blocknames.begin(), blocknames.end());
    else if (std::find(blocknames.begin(), blocknames.end(), name) != blocknames.end()) volumes.insert(name);
    else boundaries.push_back(name);
  }
  for (const auto & name : boundaries) {
    if (name == "ALL") sides.insert(sideSets.begin(), sideSets.end());
    else {
      TEUCHOS_TEST_FOR_EXCEPTION(std::find(sideSets.begin(), sideSets.end(), name) == sideSets.end(),
                                 std::runtime_error, "Unknown Frequency domain block or sideset '" << name << "'.");
      sides.insert(name);
    }
  }

  const MPI_Comm comm = *Comm->getRawMpiComm();
  const int rank = Comm->getRank();
  frequency_regions.clear();
  field_sample_time = 0.0;
  std::set<string> found_sides;
  frequency_fields::OutputNames output_names;
  long long total_points = 0;
  for (size_t b = 0; b < blocknames.size(); ++b) {
    vector<string> locations(sides.begin(), sides.end());
    if (volumes.count(blocknames[b])) locations.insert(locations.begin(), "");
    for (const auto & side : locations) {
      FrequencyRegion region;
      region.block = b;
      region.side = side;
      region.name = side.empty() ? blocknames[b] : blocknames[b] + "/" + side;
      std::set<string> labels;
      for (size_t set = 0; set < varlist.size(); ++set) {
        for (size_t v = 0; v < varlist[set][b].size(); ++v) {
          const string & name = varlist[set][b][v];
          const string & type = physics->types[set][b][v];
          if (type.find("HFACE") == 0 && side.empty()) continue;
          bool vector_field = type.find("HDIV") == 0 || type.find("HCURL") == 0;
          const auto & output_name = output_names.get(name, vector_field);
          for (int d = 0; d < (vector_field ? dimension : 1); ++d) {
            string axis(1, "xyz"[d]);
            string label = vector_field ? name + "[" + axis + "]" : name;
            TEUCHOS_TEST_FOR_EXCEPTION(!labels.insert(label).second, std::runtime_error,
                                       "Ambiguous quadrature field '" << label << "' on " << region.name);
            region.fields.push_back({label, output_name, vector_field ? "_" + axis : ""});
          }
        }
      }

      const size_t ngroups = side.empty() ? assembler->groups[b].size() : assembler->boundary_groups[b].size();
      vector<vector<double>> local(dimension);
      for (size_t g = 0; g < ngroups; ++g) {
        if (!side.empty() && assembler->boundary_groups[b][g]->sidename != side) continue;
        auto ip = side.empty() ? assembler->groups[b][g]->getIntegrationPts() : assembler->boundary_groups[b][g]->ip;
        size_t nip = ip.at(0).extent(1);
        size_t nelem = side.empty() ? assembler->groups[b][g]->numElem : assembler->boundary_groups[b][g]->numElem;
        if (!nip || !nelem) continue;
        for (int d = 0; d < dimension; ++d) {
          auto coord = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ip[d]);
          for (size_t e = 0; e < nelem; ++e) {
            for (size_t q = 0; q < nip; ++q) local[d].push_back(coord(e,q));
          }
        }
        FrequencyGroup group;
        group.index = g;
        group.num_ip = nip;
        group.dft = decltype(group.dft)("quadrature field DFT", region.fields.size(), field_frequencies.size(), nelem*nip);
        region.groups.push_back(std::move(group));
      }

      long long count = local[0].size();
      vector<long long> rank_counts(Comm->getSize());
      MPI_Allgather(&count, 1, MPI_LONG_LONG_INT, rank_counts.data(), 1, MPI_LONG_LONG_INT, comm);
      long long sum = std::accumulate(rank_counts.begin(), rank_counts.end(), 0LL);
      if (!sum && !side.empty()) continue; // The side may belong to a different block.
      TEUCHOS_TEST_FOR_EXCEPTION(!sum || region.fields.empty(), std::runtime_error,
                                 "No quadrature points or supported fields on " << region.name);
      total_points += sum;
      TEUCHOS_TEST_FOR_EXCEPTION(total_points > std::numeric_limits<int>::max(), std::runtime_error,
                                 "Frequency domain output exceeds 32-bit Exodus connectivity.");
      region.num_points = static_cast<int>(sum);
      region.counts.assign(rank_counts.begin(), rank_counts.end());
      region.offsets.resize(rank_counts.size(), 0);
      std::partial_sum(region.counts.begin(), region.counts.end()-1, region.offsets.begin()+1);
      for (auto & axis : local) {
        region.coordinates.push_back(frequency_fields::gather(axis, region.counts, region.offsets, rank, comm));
      }
      frequency_regions.push_back(std::move(region));
      if (!side.empty()) found_sides.insert(side);
    }
  }
  for (const auto & side : sides) {
    TEUCHOS_TEST_FOR_EXCEPTION(!found_sides.count(side), std::runtime_error,
                               "No boundary quadrature points for sideset '" << side << "'.");
  }
  TEUCHOS_TEST_FOR_EXCEPTION(frequency_regions.empty(), std::runtime_error, "Empty Frequency domain mesh selection.");
}

// Use the assembly memory space for the finite-element gathers in all three DFT outputs.
template<class Node>
vector<View_Sc1> PostprocessManager<Node>::getDFTSolutionViews(vector<vector_RCP> & current_soln) {
  using LA_device = typename Node::device_type;
  vector<View_Sc1> views;
  for (const auto & sol : current_soln) {
    auto data = sol->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto column = Kokkos::subview(data, Kokkos::ALL(), 0);
    if constexpr (std::is_same<typename LA_device::memory_space, AssemblyDevice::memory_space>::value) {
      views.push_back(column);
    } else {
      View_Sc1 copy("DFT solution", column.extent(0));
      Kokkos::deep_copy(copy, column);
      views.push_back(copy);
    }
  }
  return views;
}

template<class Node>
void PostprocessManager<Node>::accumulateFrequencyFields(vector<vector_RCP> & current_soln,
                                                         const ScalarT & time, const ScalarT & dt) {
  auto views = this->getDFTSolutionViews(current_soln);
  auto weights = field_dft_weights;
  auto host = Kokkos::create_mirror_view(weights);
  for (size_t f = 0; f < field_frequencies.size(); ++f) {
    double angle = 2.0*PI*field_frequencies[f]*time;
    host(f) = Kokkos::complex<ScalarT>(dt*std::cos(angle), -dt*std::sin(angle));
  }
  Kokkos::deep_copy(weights, host);
  for (const auto & region : frequency_regions) {
    if (region.groups.empty()) continue;
    auto wk = assembler->wkset[region.block];
    const bool on_side = wk->isOnSide, on_point = wk->isOnPoint;
    const ScalarT saved_time = wk->time;
    const bool boundary = !region.side.empty();
    wk->isOnSide = boundary;
    wk->isOnPoint = false;
    wk->setTime(time);
    for (const auto & group : region.groups) {
      for (size_t s = 0; s < views.size(); ++s) {
        if (boundary) assembler->performBoundaryGather(s, region.block, group.index, views[s], 0, 0);
        else assembler->performGather(s, region.block, group.index, views[s], 0, 0);
      }
      if (boundary) assembler->updateWorksetBoundary(region.block, group.index, 0, 0, true);
      else assembler->updateWorkset(region.block, group.index, 0, 0, true);
      const auto dft = group.dft;
      const size_t nip = group.num_ip;
      for (size_t c = 0; c < region.fields.size(); ++c) {
        auto value = wk->getSolutionField(region.fields[c].label);
        parallel_for("quadrature field DFT", RangePolicy<AssemblyExec>(0, dft.extent(2)),
                     KOKKOS_LAMBDA(const size_type point) {
          const ScalarT sample = value(point/nip, point%nip);
          for (size_type f = 0; f < weights.extent(0); ++f) {
            dft(c,f,point) += sample*weights(f);
          }
        });
      }
    }
    wk->setTime(saved_time);
    wk->isOnSide = on_side;
    wk->isOnPoint = on_point;
  }
  field_sample_time += dt;
}

namespace frequency_fields {

struct Spectrum {
  vector<double> real, imag;
};

inline void checkExodus(int status, const char * operation) {
  if (status != 0) {
    const char * message = nullptr;
    const char * function = nullptr;
    int code = 0;
    ex_get_err(&message, &function, &code);
    throw std::runtime_error(string(operation) + ": " + (message ? message : "Exodus error"));
  }
}

// Each integration point is a one-node element. Element variables allow a
// different set of fields on each material block or boundary trace.
template<class Regions>
void writeExodus(const std::filesystem::path & file, const Regions & regions,
                 const vector<vector<Spectrum>> & data, double frequency,
                 const vector<double> & phases, double duration) {
  if (!file.parent_path().empty()) std::filesystem::create_directories(file.parent_path());
  const bool sweep = !phases.empty();
  std::map<string,int> variables;
  vector<vector<string>> names(regions.size());
  size_t name_length = 32;
  int points = 0;
  for (size_t b = 0; b < regions.size(); ++b) {
    points += regions[b].num_points;
    name_length = std::max(name_length, regions[b].name.size());
    std::set<string> block_names;
    for (const auto & field : regions[b].fields) {
      name_length = std::max(name_length, field.name.size()+5+field.suffix.size());
      for (int part = 0; part < (sweep ? 1 : 2); ++part) {
        string name = field.name;
        if (!sweep) name += part == 0 ? "_real" : "_imag";
        name += field.suffix;
        variables.emplace(name, 0);
        TEUCHOS_TEST_FOR_EXCEPTION(!block_names.insert(name).second, std::runtime_error,
                                   "Duplicate Exodus variable '" << name << "' on " << regions[b].name);
        names[b].push_back(name);
        name_length = std::max(name_length, name.size());
      }
    }
  }

  // Adjacent x/y/z entries let Exodus readers assemble vector arrays.
  int variable = 0;
  for (auto & entry : variables) entry.second = ++variable;

  // Publish a complete frequency file even if an older run used the same prefix.
  auto temporary = file;
  temporary += ".tmp." + std::to_string(std::random_device{}());
  int cpu_word = sizeof(double), io_word = sizeof(double);
  int id = ex_create(temporary.string().c_str(), EX_NOCLOBBER | EX_LARGE_MODEL, &cpu_word, &io_word);
  if (id < 0) throw std::runtime_error("Cannot create " + temporary.string());
  try {
    checkExodus(ex_set_max_name_length(id, name_length), "set name length");
    const int dim = regions.front().coordinates.size();
    checkExodus(ex_put_init(id, "MrHyDE frequency-domain quadrature fields", dim,
                            points, points, regions.size(), 0, 0), "initialize mesh");
    int first = 0;
    vector<int> truth(regions.size()*variables.size(), 0);
    for (size_t b = 0; b < regions.size(); ++b) {
      const auto & region = regions[b];
      const auto & xyz = region.coordinates;
      checkExodus(ex_put_partial_coord(id, first+1, region.num_points, xyz[0].data(),
          dim > 1 ? xyz[1].data() : nullptr, dim > 2 ? xyz[2].data() : nullptr), "write coordinates");
      const size_t num_attrs = sweep ? 2*region.fields.size() : 0;
      checkExodus(ex_put_block(id, EX_ELEM_BLOCK, b+1, "SPHERE", region.num_points, 1, 0, 0, num_attrs), "define point block");
      checkExodus(ex_put_name(id, EX_ELEM_BLOCK, b+1, region.name.c_str()), "name point block");
      vector<int> connectivity(region.num_points);
      std::iota(connectivity.begin(), connectivity.end(), static_cast<long long>(first)+1);
      checkExodus(ex_put_conn(id, EX_ELEM_BLOCK, b+1, connectivity.data(), nullptr, nullptr), "write connectivity");
      // Keep the complex spectrum once per point throughout a phase animation.
      if (sweep) {
        std::map<string, const vector<double> *> attributes;
        for (size_t c = 0; c < region.fields.size(); ++c) {
          const auto & field = region.fields[c];
          attributes.emplace(field.name + "_real" + field.suffix, &data[b][c].real);
          attributes.emplace(field.name + "_imag" + field.suffix, &data[b][c].imag);
        }
        vector<string> attribute_names;
        vector<char *> pointers;
        for (const auto & entry : attributes) {
          attribute_names.push_back(entry.first);
          checkExodus(ex_put_one_attr(id, EX_ELEM_BLOCK, b+1, attribute_names.size(), entry.second->data()),
                      "write spectrum attribute");
        }
        for (auto & name : attribute_names) pointers.push_back(name.data());
        checkExodus(ex_put_attr_names(id, EX_ELEM_BLOCK, b+1, pointers.data()), "name spectrum attributes");
      }
      first += region.num_points;
      for (const auto & name : names[b]) truth[b*variables.size()+variables.at(name)-1] = 1;
    }
    checkExodus(ex_put_variable_param(id, EX_ELEM_BLOCK, variables.size()), "define field variables");
    for (const auto & entry : variables) {
      checkExodus(ex_put_variable_name(id, EX_ELEM_BLOCK, entry.second, entry.first.c_str()), "name field variable");
    }
    checkExodus(ex_put_truth_table(id, EX_ELEM_BLOCK, regions.size(), variables.size(), truth.data()), "write field availability");
    checkExodus(ex_put_variable_param(id, EX_GLOBAL, 2), "define frequency metadata");
    checkExodus(ex_put_variable_name(id, EX_GLOBAL, 1, "frequency_hz"), "name frequency");
    checkExodus(ex_put_variable_name(id, EX_GLOBAL, 2, "sample_duration_s"), "name duration");
    double metadata[2] = {frequency, duration};
    const double amplitude_scale = (frequency == 0.0 ? 1.0 : 2.0)/duration;
    for (size_t p = 0; p < (sweep ? phases.size() : 1); ++p) {
      const double phase = sweep ? phases[p] : 0.0;
      checkExodus(ex_put_time(id, p+1, &phase), "write phase step");
      checkExodus(ex_put_var(id, p+1, EX_GLOBAL, 1, 0, 2, metadata), "write frequency metadata");
      const double angle = frequency == 0.0 ? 0.0 : phase*PI/180.0;
      const double cr = amplitude_scale*std::cos(angle), ci = -amplitude_scale*std::sin(angle);
      for (size_t b = 0; b < regions.size(); ++b) {
        size_t v = 0;
        for (const auto & field : data[b]) {
          auto put = [&](const vector<double> & values) {
            checkExodus(ex_put_var(id, p+1, EX_ELEM_BLOCK, variables.at(names[b][v++]), b+1,
                                    values.size(), values.data()), "write quadrature field");
          };
          if (sweep) {
            vector<double> values(field.real.size());
            for (size_t q = 0; q < values.size(); ++q) values[q] = cr*field.real[q] + ci*field.imag[q];
            put(values);
          } else {
            put(field.real);
            put(field.imag);
          }
        }
      }
    }
    int status = ex_close(id);
    id = -1;
    checkExodus(status, "close frequency file");
    std::filesystem::rename(temporary, file);
  } catch (...) {
    if (id >= 0) ex_close(id);
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}

} // namespace frequency_fields

template<class Node>
void PostprocessManager<Node>::writeFrequencyFields() {
  const int rank = Comm->getRank();
  const MPI_Comm comm = *Comm->getRawMpiComm();
  std::filesystem::path base(frequency_output);
  if (base.extension() == ".exo") base.replace_extension();
  for (size_t f = 0; f < field_frequencies.size(); ++f) {
    vector<vector<frequency_fields::Spectrum>> data(frequency_regions.size());
    for (size_t b = 0; b < frequency_regions.size(); ++b) {
      const auto & region = frequency_regions[b];
      for (size_t c = 0; c < region.fields.size(); ++c) {
        frequency_fields::Spectrum local;
        local.real.reserve(region.counts[rank]);
        local.imag.reserve(region.counts[rank]);
        for (const auto & group : region.groups) {
          auto slice = Kokkos::subview(group.dft, c, f, Kokkos::ALL());
          auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), slice);
          for (size_t q = 0; q < values.extent(0); ++q) {
            local.real.push_back(values(q).real());
            local.imag.push_back(values(q).imag());
          }
        }
        data[b].push_back({frequency_fields::gather(local.real, region.counts, region.offsets, rank, comm),
                           frequency_fields::gather(local.imag, region.counts, region.offsets, rank, comm)});
      }
    }
    string error;
    if (rank == 0) {
      std::ostringstream filename;
      filename << base.string() << "_" << std::setprecision(std::numeric_limits<double>::max_digits10)
               << field_frequencies[f] << "Hz.exo";
      try {
        frequency_fields::writeExodus(filename.str(), frequency_regions, data,
                                      field_frequencies[f], field_phases, field_sample_time);
      } catch (const std::exception & e) {
        error = filename.str() + ": " + e.what();
      }
    }
    int length = error.size();
    MPI_Bcast(&length, 1, MPI_INT, 0, comm);
    if (length) {
      error.resize(length);
      MPI_Bcast(&error[0], length, MPI_CHAR, 0, comm);
      throw std::runtime_error(error);
    }
  }
}

} // namespace MrHyDE

/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux, Hannah Schreiber
 *
 *    Copyright (C) 2023 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file scc_io.h
 * @author David Loiseaux, Hannah Schreiber
 * @brief Owner of the SCC file readers and writers of packed complexes and slicers. Reexported by
 * gudhi/slicer_helpers.h.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_SCC_IO_H_
#define GUDHI_MULTI_PERSISTENCE_SCC_IO_H_

#include <string>

#include <gudhi/Slicer.h>
#include <gudhi/Multi_persistence/filtration_value_conversions.h>

namespace Gudhi::multi_persistence {
Multi_parameter_filtered_complex build_complex_from_scc_file(const std::string& path, Grade_scalar scalar,
                                                             Lifetime_storage storage, bool rivet = false,
                                                             bool reverse = false, int shift_dimensions = 0);
template <class Fil>
Multi_parameter_filtered_complex build_complex_from_scc_file(const std::string& path, bool rivet = false,
                                                             bool reverse = false, int shift_dimensions = 0) {
  return build_complex_from_scc_file(
      path, detail::grade_scalar<typename Fil::value_type>(),
      Fil::ensures_1_criticality() ? Lifetime_storage::OneCritical : Lifetime_storage::MultiCritical, rivet, reverse,
      shift_dimensions);
}
void write_complex_to_scc_file(const std::string& path, const Multi_parameter_filtered_complex& source, int degree = -1,
                               bool rivet = false, bool ignore_last = false, bool strip_comments = false,
                               bool reverse = false);
void write_slicer_to_scc_file(const std::string& path, const Slicer& source, int degree = -1,
                              bool rivet_compatible = false, bool ignore_last_generators = false,
                              bool strip_comments = false, bool reverse = false);
}  // namespace Gudhi::multi_persistence

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#ifdef __APPLE__
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <xlocale.h>  // after <cstdlib>: declares strtof_l/strtod_l
#endif

#include <gudhi/Debug_utils.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>

namespace Gudhi::multi_persistence {
namespace detail::scc_io {
template <class Integer>
Integer parse_count(const std::string& token) {
  Integer result{};
  const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), result);
  if (error != std::errc{} || end != token.data() + token.size())
    throw std::invalid_argument("Invalid or out-of-range SCC count: " + token);
  return result;
}
template <class Scalar>
Scalar parse_scalar(const std::string& token) {
  if (token == "inf" || token == "+inf") return multi_filtration::detail::MF_T_inf<Scalar>;
  if (token == "-inf") return multi_filtration::detail::MF_T_m_inf<Scalar>;
  Scalar result{};
#ifdef __APPLE__
  // Floating std::from_chars is unavailable for older macOS deployment targets. strto*_l in the C locale also accepts
  // leading spaces, '+', hexadecimal and NaN, which from_chars' general format or SCC publication rejects.
  if constexpr (std::is_floating_point_v<Scalar>) {
    const char* digits = token.c_str() + (token[0] == '-');
    char* end = nullptr;
    errno = 0;
    if (!token.empty() && !std::isspace(static_cast<unsigned char>(token[0])) && token[0] != '+' &&
        !(digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X'))) {
      if constexpr (std::is_same_v<Scalar, float>)
        result = ::strtof_l(token.c_str(), &end, LC_C_LOCALE);
      else
        result = ::strtod_l(token.c_str(), &end, LC_C_LOCALE);
    }
    if (end != token.c_str() + token.size() || std::isnan(result) ||
        (errno == ERANGE && (result == 0 || std::isinf(result))))
      throw std::invalid_argument("Invalid or out-of-range SCC scalar: " + token);
    return result;
  } else
#endif
  {
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), result);
    if (error != std::errc{} || end != token.data() + token.size())
      throw std::invalid_argument("Invalid or out-of-range SCC scalar: " + token);
    return result;
  }
}
template <class Scalar, bool OneCritical = false>
using Numeric_filtration =
    multi_filtration::Multi_parameter_filtration_value<multi_filtration::Flat_array_filtration<Scalar>, false,
                                                       OneCritical>;
template <class MultiFiltrationValue>
Multi_parameter_filtered_complex read_scc(const std::string& inFilePath, bool isRivetCompatible, bool isReversed,
                                          int shiftDimensions) {
  using Fil = MultiFiltrationValue;
  using Complex = Multi_parameter_filtered_complex;
  using Index = typename Complex::Index;

  std::string line;
  std::ifstream file(inFilePath);
  unsigned int numberOfParameters;

  if (!file.is_open()) {
    throw std::runtime_error("Unable to open input file: " + inFilePath);
  }

  auto error = [&file](const std::string& msg) {
    file.close();
    throw std::invalid_argument(msg);
  };
  auto is_comment_or_empty_line = [](const std::string& line) -> bool {
    size_t current = line.find_first_not_of(' ', 0);
    if (current == std::string::npos) return true;  // is empty line
    if (line[current] == '#') return true;          // is comment
    return false;
  };

  while (getline(file, line, '\n') && is_comment_or_empty_line(line));
  if (!file) error("Empty file!");

  if (isRivetCompatible && line != "firep") error("Wrong file format. Should start with 'firep'.");
  if (!isRivetCompatible && line != "scc2020") error("Wrong file format. Should start with 'scc2020'.");

  while (getline(file, line, '\n') && is_comment_or_empty_line(line));
  if (!file) error("Premature ending of the file. Stops before numbers of parameters.");

  if (isRivetCompatible) {
    numberOfParameters = 2;
    getline(file, line, '\n');  // second rivet label
  } else {
    std::size_t current = line.find_first_not_of(' ', 0);
    std::size_t next = line.find_first_of(' ', current);
    numberOfParameters = parse_count<unsigned int>(line.substr(current, next - current));
  }

  while (getline(file, line, '\n') && is_comment_or_empty_line(line));
  if (!file) error("Premature ending of the file. Not a single cell was specified.");

  std::vector<unsigned int> counts;
  Index numberOfCells = 0;
  counts.reserve(line.size());
  std::size_t current = line.find_first_not_of(' ', 0);
  if (shiftDimensions != 0 && isReversed && current != std::string::npos) {
    if (shiftDimensions > 0) {
      counts.resize(shiftDimensions, 0);
    } else {
      for (int i = shiftDimensions; i < 0 && current != std::string::npos; ++i) {
        std::size_t next = line.find_first_of(' ', current);
        current = line.find_first_not_of(' ', next);
      }
    }
  }
  while (current != std::string::npos) {
    std::size_t next = line.find_first_of(' ', current);
    counts.push_back(parse_count<unsigned int>(line.substr(current, next - current)));
    if (counts.back() > std::numeric_limits<Index>::max() - numberOfCells) error("SCC cell count exceeds uint32.");
    numberOfCells += counts.back();
    current = line.find_first_not_of(' ', next);
  }
  if (shiftDimensions != 0 && !isReversed) {
    const auto shiftedSize = static_cast<std::int64_t>(counts.size()) + shiftDimensions;
    if (shiftedSize < 0) error("Dimension shift removes more blocks than the file contains.");
    counts.resize(static_cast<std::size_t>(shiftedSize), 0);
    numberOfCells = std::accumulate(counts.begin(), counts.end(), Index{0});
  }

  std::size_t dimIt = 0;
  while (dimIt < counts.size() && counts[dimIt] == 0) ++dimIt;

  if (dimIt == counts.size()) return Complex();

  std::size_t shift = isReversed ? 0 : counts[dimIt];
  unsigned int nextShift = isReversed ? 0 : (counts.size() - dimIt) == 1 ? 0 : counts[dimIt + 1];
  unsigned int tmpNextShift = counts[dimIt];

  auto get_boundary = [&isReversed, &numberOfCells](const std::string& line, std::size_t start,
                                                    std::size_t shift) -> std::vector<Index> {
    std::vector<Index> res;
    res.reserve(line.size() - start);
    std::size_t current = line.find_first_not_of(' ', start);
    while (current != std::string::npos) {
      std::size_t next = line.find_first_of(' ', current);
      const auto local = parse_count<std::uint64_t>(line.substr(current, next - current));
      if (local > std::numeric_limits<Index>::max() - shift)
        throw std::overflow_error("SCC boundary ID exceeds uint32.");
      const auto idx = static_cast<Index>(local + shift);
      if (idx >= numberOfCells) throw std::invalid_argument("SCC boundary ID is outside the stored basis.");
      res.push_back(isReversed ? idx : numberOfCells - 1 - idx);
      current = line.find_first_not_of(' ', next);
    }
    std::sort(res.begin(), res.end());
    return res;
  };
  auto get_filtration_value = [numberOfParameters, &error](const std::string& line, std::size_t end) -> Fil {
    std::vector<typename Fil::value_type> res;
    res.reserve(end);
    bool isPlusInf = true;
    bool isMinusInf = true;
    std::size_t current = line.find_first_not_of(' ', 0);
    while (current < end) {
      std::size_t next = line.find_first_of(' ', current);
      res.push_back(parse_scalar<typename Fil::value_type>(line.substr(current, std::min(next, end) - current)));
      if (isPlusInf && res.back() != Fil::T_inf) isPlusInf = false;
      if (isMinusInf && res.back() != Fil::T_m_inf) isMinusInf = false;
      current = line.find_first_not_of(' ', next);
    }
    if (res.empty()) return Fil(res.begin(), res.end(), numberOfParameters);
    if (isPlusInf) return Fil::inf(numberOfParameters);
    if (isMinusInf) return Fil::minus_inf(numberOfParameters);
    if (numberOfParameters == 0 ? !res.empty() : res.size() % numberOfParameters != 0)
      error("Wrong format. The number of parameters does not match.");
    return Fil(res.begin(), res.end(), numberOfParameters);
  };

  std::vector<std::vector<Cell_id>> boundaries(numberOfCells);
  std::vector<Chain_dimension> dimensions(numberOfCells);
  std::vector<Fil> filtrationValues(numberOfCells);
  std::size_t i = 0;
  // because of possible negative dimension shifts, the document should not always be read to the end
  // therefore `dimIt < counts.size()` is also a stop condition
  while (getline(file, line, '\n') && dimIt < counts.size()) {
    if (!is_comment_or_empty_line(line)) {
      std::size_t sep = line.find_first_of(';', 0);
      if (sep == std::string::npos) error("SCC cell payload has no boundary separator.");
      filtrationValues[i] = get_filtration_value(line, sep);
      boundaries[i] = get_boundary(line, sep + 1, shift);
      dimensions[i] = isReversed ? dimIt : counts.size() - 1 - dimIt;

      --counts[dimIt];
      while (dimIt < counts.size() && counts[dimIt] == 0) {
        ++dimIt;
        if (dimIt != counts.size()) {
          shift += nextShift;
          nextShift = isReversed ? tmpNextShift : dimIt < counts.size() - 1 ? counts[dimIt + 1] : 0;
          tmpNextShift = counts[dimIt];
        }
      }
      ++i;
    }
  }

  if (!isReversed) {  // to order by dimension
    std::reverse(dimensions.begin(), dimensions.end());
    std::reverse(boundaries.begin(), boundaries.end());
    std::reverse(filtrationValues.begin(), filtrationValues.end());
  }

  file.close();

  if (i != numberOfCells) error("Premature ending of cell payload.");
  return complex_from_filtration_values(boundaries, dimensions, filtrationValues);
}

template <class MultiFiltrationValue>
void write_scc(const std::string& outFilePath, const Multi_parameter_filtered_complex& complex, int degree = -1,
               bool rivetCompatible = false, bool ignoreLastGenerators = false, bool stripComments = false,
               bool reverse = false) {
  if (!complex.is_ordered_by_dimension()) {
    // other solution would be to call build_permuted_complex ourself, but this is a good way to make the
    // user aware of it.
    throw std::invalid_argument(
        "The given complex has to be ordered by dimension. If it is not the case, call this method with "
        "`build_permuted_complex(complex).first` or `build_permuted_complex(complex, permutation_by_dim)` instead.");
    return;
  }

  unsigned int numberOfParameters = complex.get_number_of_parameters();

  std::ofstream file(outFilePath);
  if (!file) throw std::runtime_error("Unable to open output file: " + outFilePath);

  if (rivetCompatible)
    file << "firep\n";
  else
    file << "scc2020\n";

  // TODO: change line for gudhi
  if (!stripComments && !rivetCompatible)
    file << "# This file was generated by multipers (https://github.com/DavidLapous/multipers).\n";

  if (!stripComments && !rivetCompatible) file << "# Number of parameters\n";

  if (rivetCompatible) {
    if (numberOfParameters != 2) throw std::invalid_argument("Rivet only handles bifiltrations.");
    file << "Filtration 1\n";
    file << "Filtration 2\n";
  } else {
    file << std::to_string(numberOfParameters) << "\n";
  }

  if (!stripComments) file << "# Sizes of generating sets\n";

  using Fil = MultiFiltrationValue;

  int maxDim = complex.get_max_dimension();
  if (maxDim == std::numeric_limits<int>::max())
    throw std::overflow_error("SCC maximum degree exceeds the format's native block range.");
  if (!complex.get_dimensions().empty() && complex.get_dimensions().front() < 0)
    throw std::invalid_argument("SCC export requires nonnegative cell dimensions.");
  int minDim = maxDim;
  const auto& dimensions = complex.get_dimensions();

  std::vector<std::vector<std::size_t>> indicesByDim(maxDim + 1);
  std::vector<std::size_t> shiftedIndices(complex.get_number_of_cycle_generators());
  for (std::size_t i = 0; i < complex.get_number_of_cycle_generators(); ++i) {
    auto dim = dimensions[i];
    minDim = dim < minDim ? dim : minDim;
    auto& atDim = indicesByDim[reverse ? dim : maxDim - dim];
    shiftedIndices[i] = atDim.size();
    atDim.push_back(i);
  }
  if (degree < 0) degree = minDim;
  int minIndex = reverse ? degree - 1 : 0;
  int maxIndex = reverse ? maxDim : maxDim - degree + 1;
  maxIndex = std::max(maxIndex, -1);
  if (ignoreLastGenerators) maxIndex--;
  if (rivetCompatible) minIndex = maxIndex - 2;

#ifdef DEBUG_TRACES
  std::cout << "minDim = " << minDim << " maxDim = " << maxDim << " minIndex = " << minIndex
            << " maxIndex = " << maxIndex << " degree = " << degree << std::endl;
#endif

  auto print_fil_values = [&](const Fil& fil) {
    GUDHI_CHECK(fil.num_parameters() == numberOfParameters, "Filtration value has wrong number of parameters.");
    for (unsigned int g = 0; g < fil.num_generators(); ++g) {
      for (unsigned int p = 0; p < fil.num_parameters(); ++p) {
        file << fil(g, p) << " ";
      }
    }
  };

  for (int i = std::min(0, minIndex); i < std::max(0, minIndex); ++i) file << 0 << " ";
  for (int i = std::max(minIndex, 0); i <= std::min(maxDim, maxIndex); ++i) {
    file << indicesByDim[i].size() << " ";
  }
  if (!rivetCompatible)
    for (int i = maxIndex + 1; i <= maxDim; ++i) file << 0 << " ";
  if (maxIndex > maxDim) file << 0;
  file << "\n";

  // Only 0s where written on the line before
  if (maxIndex < 0) return;

  file << std::setprecision(std::numeric_limits<typename Fil::value_type>::max_digits10);

  std::size_t startIndex = reverse ? minIndex + 1 : minIndex;
  std::size_t endIndex = reverse ? maxIndex + 1 : maxIndex;
  const auto filtValues = physical_filtration_values<Fil>(complex);
  const detail::filtration_conversions::Boundary_rows boundaries{complex.topology_view()};
  int currDim;
  if (reverse)
    currDim = minIndex == -1 ? 0 : minIndex;
  else
    currDim = maxIndex == maxDim + 1 ? maxDim + 1 : maxDim;

  if (reverse) {
    if (!stripComments) file << "# Block of dimension " << currDim++ << "\n";
    if (minIndex >= 0) {
      for (auto index : indicesByDim[minIndex]) {
        print_fil_values(filtValues[index]);
        file << ";\n";
      }
    }
  }
  for (std::size_t i = startIndex; i < endIndex; ++i) {
    if (!stripComments) {
      file << "# Block of dimension " << currDim << "\n";
      if (reverse)
        ++currDim;
      else
        --currDim;
    }
    for (auto index : indicesByDim[i]) {
      print_fil_values(filtValues[index]);
      file << "; ";
      for (auto b : boundaries[index]) file << shiftedIndices[b] << " ";
      file << "\n";
    }
  }
  if (!reverse) {
    if (!stripComments) file << "# Block of dimension " << currDim << "\n";
    if (maxIndex <= maxDim) {
      for (auto index : indicesByDim[maxIndex]) {
        print_fil_values(filtValues[index]);
        file << ";\n";
      }
    }
  }
}

}  // namespace detail::scc_io

inline Multi_parameter_filtered_complex build_complex_from_scc_file(const std::string& path, Grade_scalar scalar,
                                                                    Lifetime_storage storage, bool rivet, bool reverse,
                                                                    int shift) {
  if (storage == Lifetime_storage::DegreeRips)
    throw std::invalid_argument("SCC has no implicit DegreeRips representation.");
  auto read = [&]<class Scalar>() {
    if (storage == Lifetime_storage::OneCritical)
      return detail::scc_io::read_scc<detail::scc_io::Numeric_filtration<Scalar, true>>(path, rivet, reverse, shift);
    return detail::scc_io::read_scc<detail::scc_io::Numeric_filtration<Scalar>>(path, rivet, reverse, shift);
  };
  switch (scalar) {
    case Grade_scalar::Int32:
      return read.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return read.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return read.template operator()<float>();
    case Grade_scalar::Float64:
      return read.template operator()<double>();
  }
  throw std::invalid_argument("Invalid SCC scalar type.");
}
inline void write_complex_to_scc_file(const std::string& path,
                                                              const Multi_parameter_filtered_complex& source,
                                                              int degree, bool rivet, bool ignore_last,
                                                              bool strip_comments, bool reverse) {
  auto write = [&]<class Scalar>() {
    detail::scc_io::write_scc<detail::scc_io::Numeric_filtration<Scalar>>(path, source, degree, rivet, ignore_last,
                                                                          strip_comments, reverse);
  };
  switch (source.grades().scalar) {
    case Grade_scalar::Int32:
      return write.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return write.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return write.template operator()<float>();
    case Grade_scalar::Float64:
      return write.template operator()<double>();
  }
  throw std::invalid_argument("Invalid SCC scalar type.");
}
inline void write_slicer_to_scc_file(const std::string& path, const Slicer& source, int degree,
                                                             bool rivet, bool ignore_last, bool strip_comments,
                                                             bool reverse) {
  write_complex_to_scc_file(path, source.get_filtered_complex(), degree, rivet, ignore_last, strip_comments, reverse);
}
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_SCC_IO_H_

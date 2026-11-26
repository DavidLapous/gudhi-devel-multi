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
 * @file slicer_helpers.cpp
 * @author David Loiseaux, Hannah Schreiber
 * @brief Implementation of Slicer conversions and batch operations.
 */

#include <gudhi/slicer_helpers.h>
#include <gudhi/Projective_cover_kernel.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_filtration/Nested_array_filtration.h>
#include <gudhi/Multi_filtration/Degree_bifiltration.h>
#include <gudhi/Bitmap_cubical_complex.h>

#include <charconv>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace Gudhi::multi_persistence {
namespace detail {
template <class To, class From>
To convert_grade(From value) {
  if (value == multi_filtration::detail::MF_T_inf<From>) return multi_filtration::detail::MF_T_inf<To>;
  if (value == multi_filtration::detail::MF_T_m_inf<From>) return multi_filtration::detail::MF_T_m_inf<To>;
  if constexpr (!std::is_same_v<To, From>) {
    const long double wide = static_cast<long double>(value);
    if (!std::isfinite(wide) || wide > static_cast<long double>(std::numeric_limits<To>::max()) ||
        wide < static_cast<long double>(std::numeric_limits<To>::lowest()))
      throw std::overflow_error("Grade conversion is outside the target scalar range.");
  }
  return static_cast<To>(value);
}

#define GUDHI_INSTANTIATE_GRADE_CONVERSIONS(To)              \
  template To convert_grade<To, std::int32_t>(std::int32_t); \
  template To convert_grade<To, std::int64_t>(std::int64_t); \
  template To convert_grade<To, float>(float);               \
  template To convert_grade<To, double>(double);

GUDHI_INSTANTIATE_GRADE_CONVERSIONS(std::int32_t)
GUDHI_INSTANTIATE_GRADE_CONVERSIONS(std::int64_t)
GUDHI_INSTANTIATE_GRADE_CONVERSIONS(float)
GUDHI_INSTANTIATE_GRADE_CONVERSIONS(double)
#undef GUDHI_INSTANTIATE_GRADE_CONVERSIONS
}  // namespace detail
namespace {
struct Boundary_rows {
  Topology_view topology;
  std::size_t size() const { return topology.size(); }
  auto operator[](std::size_t cell) const { return topology.boundary(cell); }
};

template <class Fil, class Boundaries, class Dimensions>
Multi_parameter_filtered_complex pack_filtration_values(const Boundaries& boundaries, const Dimensions& dimensions,
                                                        const std::vector<Fil>& values) {
  using Scalar = typename Fil::value_type;
  if constexpr (Fil::ensures_1_criticality()) {
    std::vector<std::vector<Scalar>> rows;
    rows.reserve(values.size());
    for (const auto& value : values) {
      if (value.num_generators() != 1) throw std::invalid_argument("Expected one-critical filtration values.");
      auto& row = rows.emplace_back();
      row.reserve(value.num_parameters());
      for (std::size_t p = 0; p < value.num_parameters(); ++p) row.push_back(value(0, p));
    }
    if constexpr (std::is_same_v<Boundaries, Topology_view>)
      return Multi_parameter_filtered_complex(boundaries, rows);
    else
      return Multi_parameter_filtered_complex(boundaries, dimensions, rows);
  } else {
    std::vector<std::vector<std::vector<Scalar>>> rows;
    rows.reserve(values.size());
    for (const auto& value : values) {
      auto& corners = rows.emplace_back();
      corners.reserve(value.num_generators());
      for (std::size_t c = 0; c < value.num_generators(); ++c) {
        auto& row = corners.emplace_back();
        row.reserve(value.num_parameters());
        for (std::size_t p = 0; p < value.num_parameters(); ++p) row.push_back(value(c, p));
      }
    }
    if constexpr (std::is_same_v<Boundaries, Topology_view>)
      return Multi_parameter_filtered_complex(boundaries, rows, values.empty() ? 0 : values.front().num_parameters());
    else
      return Multi_parameter_filtered_complex(boundaries, dimensions, rows,
                                              values.empty() ? 0 : values.front().num_parameters());
  }
}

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
  const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), result);
  if (error != std::errc{} || end != token.data() + token.size())
    throw std::invalid_argument("Invalid or out-of-range SCC scalar: " + token);
  return result;
}
template <class Scalar, bool OneCritical = false>
using Numeric_filtration =
    multi_filtration::Multi_parameter_filtration_value<multi_filtration::Flat_array_filtration<Scalar>, false,
                                                       OneCritical>;
template <class MultiFiltrationValue>
Multi_parameter_filtered_complex read_scc(const std::string& inFilePath, bool isRivetCompatible = false,
                                          bool isReversed = false, int shiftDimensions = 0) {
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
  const Boundary_rows boundaries{complex.topology_view()};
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

}  // namespace
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(std::span<const std::vector<Cell_id>> boundaries,
                                                                std::span<const Chain_dimension> dimensions,
                                                                const std::vector<Fil>& values) {
  return pack_filtration_values(boundaries, dimensions, values);
}
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(Topology_view topology,
                                                                const std::vector<Fil>& values) {
  return pack_filtration_values(topology, topology.dimensions, values);
}
template <class Fil>
std::vector<Fil> physical_filtration_values(const Multi_parameter_filtered_complex& source) {
  using Scalar = typename Fil::value_type;
  const auto complex = source.storage_kind() == Lifetime_storage::DegreeRips ? source.materialize_corners() : source;
  const auto& grades = complex.grades();
  std::vector<Fil> result;
  result.reserve(complex.num_cells());
  auto read = [&](auto const& payload, Chain_offset index) -> Scalar {
    if (grades.encoding == Grade_encoding::Indexed) {
      const auto code = grades.grade_indices.at(index);
      if (code == -1) return Fil::T_m_inf;
      if (code == -2) return Fil::T_inf;
      const auto value = static_cast<Scalar>(code);
      if constexpr (std::is_same_v<Scalar, std::int32_t>) {
        if (value == Fil::T_inf)
          throw std::overflow_error("Finite indexed grade collides with the target infinity sentinel.");
      } else if constexpr (std::numeric_limits<Scalar>::digits < std::numeric_limits<Grade_index>::digits) {
        if (static_cast<std::int64_t>(value) != code)
          throw std::overflow_error("Finite indexed grade cannot be represented exactly by the target scalar.");
      }
      return value;
    }
    return detail::convert_grade<Scalar>(payload.at(index));
  };
  std::visit(
      [&](const auto& payload) {
        for (Cell_id cell = 0; cell < complex.num_cells(); ++cell) {
          const auto [first, last] = complex.corner_range(cell);
          std::vector<Scalar> coordinates;
          coordinates.reserve((last - first) * grades.num_parameters);
          for (auto corner = first; corner < last; ++corner)
            for (std::size_t p = 0; p < grades.num_parameters; ++p)
              coordinates.push_back(read(payload, corner * grades.num_parameters + p));
          result.emplace_back(coordinates.begin(), coordinates.end(), grades.num_parameters);
        }
      },
      grades.physical_values);
  return result;
}

#define GUDHI_INSTANTIATE_FILTRATION_CONVERSIONS(Scalar, Storage, OneCritical)                                       \
  template Multi_parameter_filtered_complex complex_from_filtration_values(                                          \
      std::span<const std::vector<Cell_id>>, std::span<const Chain_dimension>,                                       \
      const std::vector<multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, \
                                                                           OneCritical>>&);                          \
  template Multi_parameter_filtered_complex complex_from_filtration_values(                                          \
      Topology_view,                                                                                                 \
      const std::vector<multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, \
                                                                           OneCritical>>&);                          \
  template std::vector<                                                                                              \
      multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, OneCritical>>     \
  physical_filtration_values<                                                                                        \
      multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, OneCritical>>(    \
      const Multi_parameter_filtered_complex&);

#define GUDHI_INSTANTIATE_SCALAR_FILTRATION_CONVERSIONS(Scalar)                    \
  GUDHI_INSTANTIATE_FILTRATION_CONVERSIONS(Scalar, Flat_array_filtration, true)    \
  GUDHI_INSTANTIATE_FILTRATION_CONVERSIONS(Scalar, Flat_array_filtration, false)   \
  GUDHI_INSTANTIATE_FILTRATION_CONVERSIONS(Scalar, Nested_array_filtration, false) \
  GUDHI_INSTANTIATE_FILTRATION_CONVERSIONS(Scalar, Degree_bifiltration, false)

GUDHI_INSTANTIATE_SCALAR_FILTRATION_CONVERSIONS(std::int32_t)
GUDHI_INSTANTIATE_SCALAR_FILTRATION_CONVERSIONS(std::int64_t)
GUDHI_INSTANTIATE_SCALAR_FILTRATION_CONVERSIONS(float)
GUDHI_INSTANTIATE_SCALAR_FILTRATION_CONVERSIONS(double)
#undef GUDHI_INSTANTIATE_SCALAR_FILTRATION_CONVERSIONS
#undef GUDHI_INSTANTIATE_FILTRATION_CONVERSIONS

Multi_parameter_filtered_complex build_complex_from_scc_file(const std::string& path, Grade_scalar scalar,
                                                             Lifetime_storage storage, bool rivet, bool reverse,
                                                             int shift) {
  if (storage == Lifetime_storage::DegreeRips)
    throw std::invalid_argument("SCC has no implicit DegreeRips representation.");
  auto read = [&]<class Scalar>() {
    if (storage == Lifetime_storage::OneCritical)
      return read_scc<Numeric_filtration<Scalar, true>>(path, rivet, reverse, shift);
    return read_scc<Numeric_filtration<Scalar>>(path, rivet, reverse, shift);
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
void write_complex_to_scc_file(const std::string& path, const Multi_parameter_filtered_complex& source, int degree,
                               bool rivet, bool ignore_last, bool strip_comments, bool reverse) {
  auto write = [&]<class Scalar>() {
    write_scc<Numeric_filtration<Scalar>>(path, source, degree, rivet, ignore_last, strip_comments, reverse);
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
Slicer build_permuted_slicer(const Slicer& source, const std::vector<Cell_id>& order) {
  return Slicer(source.get_filtered_complex().permute(order).complex, source.backend_options(),
                source.backend_factory());
}
std::pair<Slicer, std::vector<Cell_id>> build_permuted_slicer(const Slicer& source) {
  auto [complex, order] = build_permuted_complex(source.get_filtered_complex());
  return {Slicer(std::move(complex), source.backend_options(), source.backend_factory()), std::move(order)};
}
Slicer build_slicer_coarsen_on_grid(const Slicer& source, const std::vector<std::vector<double>>& grid) {
  return Slicer(source.get_filtered_complex().coarsen(grid), source.backend_options(), source.backend_factory());
}
Slicer build_slicer_from_projective_cover_kernel(const Slicer& source, Chain_dimension degree) {
  const auto sorted = source.get_filtered_complex().colex().complex;
  return Slicer(Projective_cover_kernel(sorted, degree).create_complex(), source.backend_options(),
                source.backend_factory());
}
void write_slicer_to_scc_file(const std::string& path, const Slicer& source, int degree, bool rivet, bool ignore_last,
                              bool strip_comments, bool reverse) {
  write_complex_to_scc_file(path, source.get_filtered_complex(), degree, rivet, ignore_last, strip_comments, reverse);
}
namespace {
// Raw-buffer interchange follows the existing caller-provided-capacity convention.
// Payloads are copied byte-for-byte: int64 ranks and integer infinity sentinels
// never pass through double; deserialization validates before publishing.
struct Buffer_writer {
  char* current;
  template <class T>
  void scalar(const T& value) {
    std::memcpy(current, &value, sizeof(T));
    current += sizeof(T);
  }
  template <class T>
  void vector(const std::vector<T>& values) {
    scalar(static_cast<std::uint64_t>(values.size()));
    if (!values.empty()) std::memcpy(current, values.data(), values.size() * sizeof(T));
    current += values.size() * sizeof(T);
  }
};
struct Buffer_reader {
  const char* current;
  const char* end = nullptr;
  bool bounded = false;
  void require(std::size_t count) const {
    if (bounded && count > static_cast<std::size_t>(end - current))
      throw std::invalid_argument("Truncated packed chain serialization payload.");
  }
  template <class T>
  T scalar() {
    require(sizeof(T));
    T value;
    std::memcpy(&value, current, sizeof(T));
    current += sizeof(T);
    return value;
  }
  template <class T>
  std::vector<T> vector() {
    const auto count = scalar<std::uint64_t>();
    std::vector<T> values;
    if (count > values.max_size()) throw std::overflow_error("Serialized vector exceeds native capacity.");
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("Serialized vector byte size overflows size_t.");
    require(static_cast<std::size_t>(count) * sizeof(T));
    values.resize(count);
    if (count) std::memcpy(values.data(), current, count * sizeof(T));
    current += count * sizeof(T);
    return values;
  }
};
struct Buffer_sizer {
  std::size_t size = 0;
  void add(std::size_t amount) {
    if (amount > std::numeric_limits<std::size_t>::max() - size)
      throw std::overflow_error("Serialized chain size overflows size_t.");
    size += amount;
  }
  template <class T>
  void scalar(const T&) {
    add(sizeof(T));
  }
  template <class T>
  void vector(const std::vector<T>& values) {
    add(sizeof(std::uint64_t));
    add(values.size() * sizeof(T));
  }
};
template <class Buffer>
void encode_complex(Buffer& buffer, const Multi_parameter_filtered_complex& source) {
  constexpr std::uint32_t version = 1;
  buffer.scalar(version);
  const auto& topology = source.topology();
  const auto& grades = source.grades();
  buffer.scalar(static_cast<std::int32_t>(source.coefficient_field()));
  buffer.vector(topology.boundary_offsets);
  buffer.vector(topology.boundary_indices);
  buffer.vector(topology.dimensions);
  buffer.scalar(static_cast<std::uint32_t>(grades.scalar));
  buffer.scalar(static_cast<std::uint32_t>(grades.encoding));
  buffer.scalar(static_cast<std::uint32_t>(grades.storage));
  buffer.scalar(static_cast<std::uint64_t>(grades.num_parameters));
  buffer.scalar(static_cast<std::uint64_t>(grades.cell_count));
  buffer.scalar(static_cast<std::uint8_t>(grades.is_kcritical));
  std::visit([&](const auto& values) { buffer.vector(values); }, grades.physical_values);
  std::visit([&](const auto& values) { buffer.vector(values); }, grades.physical_second_starts);
  std::visit([&](const auto& values) { buffer.vector(values); }, grades.physical_second_steps);
  buffer.vector(grades.grade_indices);
  buffer.vector(grades.cell_corner_offsets);
  buffer.vector(grades.axis_lengths);
  buffer.vector(grades.degree_first_indices);
  buffer.vector(grades.degree_second_starts);
  buffer.vector(grades.degree_second_steps);
}
Multi_parameter_filtered_complex decode_complex(Buffer_reader& buffer) {
  if (buffer.scalar<std::uint32_t>() != 1)
    throw std::invalid_argument("Unsupported packed chain serialization version.");
  const auto field = buffer.scalar<std::int32_t>();
  Packed_topology topology;
  topology.boundary_offsets = buffer.vector<Chain_offset>();
  topology.boundary_indices = buffer.vector<Cell_id>();
  topology.dimensions = buffer.vector<Chain_dimension>();
  Packed_grades grades;
  grades.scalar = static_cast<Grade_scalar>(buffer.scalar<std::uint32_t>());
  grades.encoding = static_cast<Grade_encoding>(buffer.scalar<std::uint32_t>());
  grades.storage = static_cast<Lifetime_storage>(buffer.scalar<std::uint32_t>());
  grades.num_parameters = buffer.scalar<std::uint64_t>();
  grades.cell_count = buffer.scalar<std::uint64_t>();
  grades.is_kcritical = buffer.scalar<std::uint8_t>();
  auto read_payloads = [&]<class Scalar>() {
    grades.physical_values = buffer.vector<Scalar>();
    grades.physical_second_starts = buffer.vector<Scalar>();
    grades.physical_second_steps = buffer.vector<Scalar>();
  };
  switch (grades.scalar) {
    case Grade_scalar::Int32:
      read_payloads.template operator()<std::int32_t>();
      break;
    case Grade_scalar::Int64:
      read_payloads.template operator()<std::int64_t>();
      break;
    case Grade_scalar::Float32:
      read_payloads.template operator()<float>();
      break;
    case Grade_scalar::Float64:
      read_payloads.template operator()<double>();
      break;
    default:
      throw std::invalid_argument("Invalid serialized scalar type.");
  }
  grades.grade_indices = buffer.vector<Grade_index>();
  grades.cell_corner_offsets = buffer.vector<Chain_offset>();
  grades.axis_lengths = buffer.vector<Chain_offset>();
  grades.degree_first_indices = buffer.vector<Grade_index>();
  grades.degree_second_starts = buffer.vector<Grade_index>();
  grades.degree_second_steps = buffer.vector<Grade_index>();
  return Multi_parameter_filtered_complex::from_owned(std::move(topology), std::move(grades), field);
}
}  // namespace
char* serialize_value_to_char_buffer(const Multi_parameter_filtered_complex& source, char* start) {
  Buffer_writer buffer{start};
  encode_complex(buffer, source);
  return buffer.current;
}
const char* deserialize_value_from_char_buffer(Multi_parameter_filtered_complex& destination, const char* start) {
  Buffer_reader buffer{start};
  auto replacement = decode_complex(buffer);
  destination = std::move(replacement);
  return buffer.current;
}
std::size_t get_serialization_size_of(const Multi_parameter_filtered_complex& source) {
  Buffer_sizer buffer;
  encode_complex(buffer, source);
  return buffer.size;
}
char* serialize_value_to_char_buffer(const Slicer& source, char* start) {
  Buffer_writer buffer{start};
  encode_complex(buffer, source.get_filtered_complex());
  buffer.vector(source.get_slice());
  return buffer.current;
}
const char* deserialize_value_from_char_buffer(Slicer& destination, const char* start) {
  Buffer_reader buffer{start};
  auto complex = decode_complex(buffer);
  auto slice = buffer.vector<double>();
  Slicer replacement(std::move(complex), destination.backend_options(), destination.backend_factory());
  replacement.set_slice(slice);
  destination = std::move(replacement);
  return buffer.current;
}
std::size_t get_serialization_size_of(const Slicer& source) {
  Buffer_sizer buffer;
  encode_complex(buffer, source.get_filtered_complex());
  buffer.vector(source.get_slice());
  return buffer.size;
}
}  // namespace Gudhi::multi_persistence
namespace Gudhi::multi_persistence {
const char* deserialize_value_from_char_buffer(Multi_parameter_filtered_complex& destination,
                                               std::span<const char> bytes) {
  if (bytes.empty()) throw std::invalid_argument("Empty packed chain serialization payload.");
  Buffer_reader buffer{bytes.data(), bytes.data() + bytes.size(), true};
  auto replacement = decode_complex(buffer);
  if (buffer.current != buffer.end) throw std::invalid_argument("Trailing packed chain serialization payload.");
  destination = std::move(replacement);
  return buffer.current;
}
const char* deserialize_value_from_char_buffer(Slicer& destination, std::span<const char> bytes) {
  if (bytes.empty()) throw std::invalid_argument("Empty slicer serialization payload.");
  Buffer_reader buffer{bytes.data(), bytes.data() + bytes.size(), true};
  auto complex = decode_complex(buffer);
  auto slice = buffer.vector<double>();
  if (buffer.current != buffer.end) throw std::invalid_argument("Trailing slicer serialization payload.");
  Slicer replacement(std::move(complex), destination.backend_options(), destination.backend_factory());
  replacement.set_slice(slice);
  destination = std::move(replacement);
  return buffer.current;
}
}  // namespace Gudhi::multi_persistence
namespace Gudhi::multi_persistence {
Multi_parameter_filtered_complex build_complex_from_bitmap(Grade_view input, const std::vector<unsigned int>& shape) {
  if (shape.empty() || input.cell_count == 0) return {};
  if (input.encoding != Grade_encoding::Physical || input.storage != Lifetime_storage::OneCritical)
    throw std::invalid_argument("Bitmap requires physical one-critical vertex values.");
  std::size_t vertex_count = 1;
  std::size_t total_cells = 1;
  for (auto width : shape) {
    if (width == 0 || vertex_count > std::numeric_limits<std::size_t>::max() / width)
      throw std::invalid_argument("Bitmap shape has zero or overflowing extent.");
    vertex_count *= width;
    const auto extent = std::uint64_t{2} * width - 1;
    if (extent > std::numeric_limits<Cell_id>::max() || total_cells > std::numeric_limits<Cell_id>::max() / extent)
      throw std::overflow_error("Bitmap cell count exceeds uint32.");
    total_cells *= extent;
  }
  if (vertex_count != input.cell_count ||
      (input.num_parameters && input.cell_count > std::numeric_limits<std::size_t>::max() / input.num_parameters) ||
      input.value_count != input.cell_count * input.num_parameters || (input.value_count && !input.values))
    throw std::invalid_argument("Bitmap shape and physical vertex payload disagree.");
  auto build = [&]<class Scalar>() {
    using Base = Gudhi::cubical_complex::Bitmap_cubical_complex_base<char>;
    using Bitmap = Gudhi::cubical_complex::Bitmap_cubical_complex<Base>;
    Bitmap cub(shape, std::vector<char>(input.cell_count), false);
    std::vector<Chain_dimension> dimensions(cub.num_simplices());
    std::vector<std::vector<Cell_id>> boundaries(cub.num_simplices());
    Cell_id cell = 0;
    for (std::size_t degree = 0; degree <= shape.size(); ++degree)
      for (auto simplex : cub.skeleton_simplex_range(degree)) {
        cub.assign_key(simplex, cell);
        dimensions[cell] = degree;
        for (auto face : cub.boundary_simplex_range(simplex)) boundaries[cell].push_back(cub.key(face));
        std::sort(boundaries[cell].begin(), boundaries[cell].end());
        ++cell;
      }
    const auto vertices = get_vertices_from_ordered_boundaries<Cell_id>(boundaries, dimensions);
    const auto* source = static_cast<const Scalar*>(input.values);
    std::vector<std::vector<Scalar>> values(
        cub.num_simplices(), std::vector<Scalar>(input.num_parameters, multi_filtration::detail::MF_T_m_inf<Scalar>));
    for (Cell_id i = 0; i < values.size(); ++i)
      for (auto vertex : vertices[i])
        for (std::size_t p = 0; p < input.num_parameters; ++p)
          values[i][p] = std::max(values[i][p], source[vertex * input.num_parameters + p]);
    return Multi_parameter_filtered_complex(boundaries, dimensions, values);
  };
  switch (input.scalar) {
    case Grade_scalar::Int32:
      return build.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return build.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return build.template operator()<float>();
    case Grade_scalar::Float64:
      return build.template operator()<double>();
  }
  throw std::invalid_argument("Invalid bitmap scalar type.");
}
}  // namespace Gudhi::multi_persistence

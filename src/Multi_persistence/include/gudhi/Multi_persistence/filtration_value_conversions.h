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
 * @file filtration_value_conversions.h
 * @author David Loiseaux, Hannah Schreiber
 * @brief Owner of the conversions between filtration values and the packed grades of a
 * @ref Gudhi::multi_persistence::Multi_parameter_filtered_complex. Reexported by gudhi/slicer_helpers.h.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_FILTRATION_VALUE_CONVERSIONS_H_
#define GUDHI_MULTI_PERSISTENCE_FILTRATION_VALUE_CONVERSIONS_H_

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_filtration/multi_filtration_utils.h>

namespace Gudhi::multi_persistence {
namespace detail {
template <class T>
constexpr Grade_scalar grade_scalar() {
  if constexpr (std::is_same_v<T, std::int32_t>)
    return Grade_scalar::Int32;
  else if constexpr (std::is_same_v<T, std::int64_t>)
    return Grade_scalar::Int64;
  else if constexpr (std::is_same_v<T, float>)
    return Grade_scalar::Float32;
  else {
    static_assert(std::is_same_v<T, double>, "Unsupported grade scalar.");
    return Grade_scalar::Float64;
  }
}
template <class To, class From>
To convert_grade(From value);
}  // namespace detail

// Adapters materialize numeric values only at interchange boundaries; the chain itself
// is the single immutable packed owner, never a filtration/backend template product.
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(std::span<const std::vector<Cell_id>> boundaries,
                                                                std::span<const Chain_dimension> dimensions,
                                                                const std::vector<Fil>& values);
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(Topology_view topology, const std::vector<Fil>& values);
template <class Fil>
std::vector<Fil> physical_filtration_values(const Multi_parameter_filtered_complex& source);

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

}  // namespace detail

namespace detail::filtration_conversions {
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
      return packed_storage::build_physical_ranges(packed_storage::Boundary_rows{boundaries}, boundaries.dimensions,
                                                   rows, std::nullopt);
    else
      return packed_storage::build_physical_ranges(boundaries, dimensions, rows, std::nullopt);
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
    const std::size_t width = values.empty() ? 0 : values.front().num_parameters();
    if constexpr (std::is_same_v<Boundaries, Topology_view>)
      return packed_storage::build_physical_ranges(packed_storage::Boundary_rows{boundaries}, boundaries.dimensions,
                                                   rows, width);
    else
      return packed_storage::build_physical_ranges(boundaries, dimensions, rows, width);
  }
}
}  // namespace detail::filtration_conversions

template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(std::span<const std::vector<Cell_id>> boundaries,
                                                                std::span<const Chain_dimension> dimensions,
                                                                const std::vector<Fil>& values) {
  return detail::filtration_conversions::pack_filtration_values(boundaries, dimensions, values);
}
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(Topology_view topology,
                                                                const std::vector<Fil>& values) {
  return detail::filtration_conversions::pack_filtration_values(topology, topology.dimensions, values);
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

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_FILTRATION_VALUE_CONVERSIONS_H_

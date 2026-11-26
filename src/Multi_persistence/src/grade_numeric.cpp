/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Copyright (C) 2023 Inria
 *
 *    Modification(s):
 *      - 2025/04 Hannah Schreiber: Reorganization + documentation.
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file grade_numeric.cpp
 * @author David Loiseaux
 * @brief Numeric operations on packed filtration grades.
 */

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_filtration/multi_filtration_utils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "grade_access.h"

namespace Gudhi::multi_persistence {
namespace detail {
template <class T>
T affine_grade(Grade_view view, std::size_t cell, Chain_offset corner) {
  const auto ordinal = corner - view.cell_corner_offsets[cell];
  const auto start = static_cast<const T*>(view.second_axis_starts)[cell];
  const auto step = static_cast<const T*>(view.second_axis_steps)[cell];
  if constexpr (std::is_integral_v<T>) {
    const Wide_integer value = static_cast<Wide_integer>(start) + static_cast<Wide_integer>(ordinal) * step;
    if (value <= std::numeric_limits<T>::lowest() || value >= std::numeric_limits<T>::max())
      throw std::overflow_error("Implicit affine physical coordinate exceeds its finite scalar range.");
    return static_cast<T>(value);
  } else {
    const T value = start + static_cast<T>(ordinal) * step;
    if (!std::isfinite(value)) throw std::overflow_error("Implicit affine physical coordinate is nonfinite.");
    return value;
  }
}
template std::int32_t affine_grade<std::int32_t>(Grade_view, std::size_t, Chain_offset);
template std::int64_t affine_grade<std::int64_t>(Grade_view, std::size_t, Chain_offset);
template float affine_grade<float>(Grade_view, std::size_t, Chain_offset);
template double affine_grade<double>(Grade_view, std::size_t, Chain_offset);
}  // namespace detail

namespace {
template <class T>
double exact_double(T value) {
  constexpr auto neg = Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
  constexpr auto pos = Gudhi::multi_filtration::detail::MF_T_inf<T>;
  if (value == pos) return std::numeric_limits<double>::infinity();
  if (value == neg) return -std::numeric_limits<double>::infinity();
  const double result = static_cast<double>(value);
  if constexpr (std::is_same_v<T, std::int64_t>) {
    // Inspect significant bits without an out-of-range cast-back at the int64 extrema.
    if (!detail::exactly_representable_as_float<double>(value))
      throw std::overflow_error(
          "A finite int64 numerical result is not exactly representable in the double query boundary.");
  }
  return result;
}
template <class T>
T checked_line_scalar(double value) {
  if constexpr (std::is_integral_v<T>) {
    const double bound = std::ldexp(1.0, std::numeric_limits<T>::digits);
    if (!std::isfinite(value) || value < -bound || value >= bound)
      throw std::overflow_error("Line coordinate cannot be represented in the physical grade scalar.");
  }
  const T result = static_cast<T>(value);
  if constexpr (std::is_floating_point_v<T>)
    if (!std::isfinite(result)) throw std::overflow_error("Finite line coordinate overflows physical grade precision.");
  return result;
}
template <class T, std::size_t P, bool MultiCritical, bool Implicit = false>
void project(const Multi_parameter_filtered_complex& complex, std::span<const double> base,
             std::span<const double> direction, std::span<double> output) {
  constexpr auto neg = Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
  constexpr auto pos = Gudhi::multi_filtration::detail::MF_T_inf<T>;
  const auto view = complex.grade_view();
  const auto width = P ? P : view.num_parameters;
  const auto values = static_cast<const T*>(view.values);
  // Convert the line once, retaining the legacy scalar arithmetic/rounding policy.
  using Line_buffer = std::conditional_t<P == 0, std::vector<T>, std::array<T, P>>;
  Line_buffer b{}, d{};
  if constexpr (P == 0) {
    b.resize(width);
    d.resize(width);
  }
  for (std::size_t p = 0; p < width; ++p) {
    b[p] = checked_line_scalar<T>(base[p]);
    const double component = direction.empty() ? 1.0 : direction[p];
    d[p] = checked_line_scalar<T>(component);
    if (component != 0 && d[p] == 0)
      throw std::invalid_argument("Direction rounds to zero in physical grade precision.");
  }
  for (std::size_t cell = 0; cell < complex.num_cells(); ++cell) {
    const Chain_offset first = MultiCritical ? view.cell_corner_offsets[cell] : cell;
    const Chain_offset last = MultiCritical ? view.cell_corner_offsets[cell + 1] : cell + 1;
    T best = pos;
    for (auto corner = first; corner < last; ++corner) {
      T arrival = neg;
      for (std::size_t p = 0; p < width; ++p) {
        T value;
        if constexpr (Implicit)
          value = p == 0 ? values[corner] : detail::affine_grade<T>(view, cell, corner);
        else
          value = values[corner * width + p];
        if (!d[p]) {
          if (value > b[p]) arrival = pos;
          continue;
        }
        if (value == pos) {
          arrival = pos;
          continue;
        }
        if (value == neg) continue;
        T candidate;
        if constexpr (std::is_integral_v<T>) {
          // Widen subtraction before division to avoid signed overflow, then truncate as legacy U arithmetic.
          const detail::Wide_integer quotient = (static_cast<detail::Wide_integer>(value) - b[p]) / d[p];
          if (quotient >= pos)
            candidate = pos;
          else if (quotient <= neg)
            candidate = neg;
          else
            candidate = static_cast<T>(quotient);
        } else
          candidate = static_cast<T>((value - b[p]) / d[p]);
        arrival = std::max(arrival, candidate);
      }
      best = std::min(best, arrival);
    }
    output[cell] = exact_double(best);
  }
}
template <class T, bool MultiCritical>
void dispatch_extent(const Multi_parameter_filtered_complex& c, std::span<const double> b, std::span<const double> d,
                     std::span<double> out) {
  switch (c.num_parameters()) {
    case 2:
      project<T, 2, MultiCritical>(c, b, d, out);
      break;
    case 3:
      project<T, 3, MultiCritical>(c, b, d, out);
      break;
    case 4:
      project<T, 4, MultiCritical>(c, b, d, out);
      break;
    default:
      project<T, 0, MultiCritical>(c, b, d, out);
      break;
  }
}
template <class T>
void dispatch_projection(const Multi_parameter_filtered_complex& c, std::span<const double> b,
                         std::span<const double> d, std::span<double> out) {
  if (c.storage_kind() == Lifetime_storage::DegreeRips) {
    project<T, 2, true, true>(c, b, d, out);
    return;
  }
  if (c.storage_kind() == Lifetime_storage::OneCritical)
    dispatch_extent<T, false>(c, b, d, out);
  else
    dispatch_extent<T, true>(c, b, d, out);
}
template <class T, std::size_t P>
void bounds(const Multi_parameter_filtered_complex& c, std::span<double> lower, std::span<double> upper, bool ignore) {
  constexpr auto neg = Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
  constexpr auto pos = Gudhi::multi_filtration::detail::MF_T_inf<T>;
  const auto view = c.grade_view();
  const auto width = P ? P : view.num_parameters;
  const auto values = static_cast<const T*>(view.values);
  if (c.storage_kind() == Lifetime_storage::DegreeRips) {
    for (std::size_t p = 0; p < width; ++p) {
      T minimum = pos, maximum = neg;
      for (std::size_t cell = 0; cell < c.num_cells(); ++cell) {
        auto [first, last] = c.corner_range(static_cast<Cell_id>(cell));
        for (auto corner = first; corner < last; ++corner) {
          const T value = p == 0 ? values[corner] : detail::affine_grade<T>(view, cell, corner);
          if (ignore && (value == neg || value == pos)) continue;
          minimum = std::min(minimum, value);
          maximum = std::max(maximum, value);
        }
      }
      lower[p] = exact_double(minimum);
      upper[p] = exact_double(maximum);
    }
    return;
  }
  for (std::size_t p = 0; p < width; ++p) {
    T minimum = pos, maximum = neg;
    for (std::size_t j = p; j < view.value_count; j += width) {
      const auto value = values[j];
      if (ignore && (value == neg || value == pos)) continue;
      minimum = std::min(minimum, value);
      maximum = std::max(maximum, value);
    }
    lower[p] = exact_double(minimum);
    upper[p] = exact_double(maximum);
  }
}
template <class T>
void dispatch_bounds(const Multi_parameter_filtered_complex& c, std::span<double> lo, std::span<double> hi,
                     bool ignore) {
  switch (c.num_parameters()) {
    case 2:
      bounds<T, 2>(c, lo, hi, ignore);
      break;
    case 3:
      bounds<T, 3>(c, lo, hi, ignore);
      break;
    case 4:
      bounds<T, 4>(c, lo, hi, ignore);
      break;
    default:
      bounds<T, 0>(c, lo, hi, ignore);
      break;
  }
}
}  // namespace
void project_to_line(const Multi_parameter_filtered_complex& c, std::span<const double> base,
                     std::span<const double> direction, std::span<double> output) {
  if (c.grade_view().encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed projection requires the caller-owned physical coordinate grid.");
  if (base.size() != c.num_parameters() || (!direction.empty() && direction.size() != c.num_parameters()) ||
      output.size() != c.num_cells())
    throw std::invalid_argument("Projection line/output extent does not match the snapshot.");
  bool positive = false;
  for (std::size_t p = 0; p < base.size(); ++p) {
    const double component = direction.empty() ? 1.0 : direction[p];
    if (!std::isfinite(base[p]) || !std::isfinite(component) || component < 0)
      throw std::invalid_argument("Line base/direction must be finite and direction nonnegative.");
    positive |= component > 0;
  }
  if (c.num_parameters() && !positive) throw std::invalid_argument("Line direction must have a positive component.");
  if (!c.num_cells()) return;
  switch (c.grade_view().scalar) {
    case Grade_scalar::Int32:
      dispatch_projection<std::int32_t>(c, base, direction, output);
      break;
    case Grade_scalar::Int64:
      dispatch_projection<std::int64_t>(c, base, direction, output);
      break;
    case Grade_scalar::Float32:
      dispatch_projection<float>(c, base, direction, output);
      break;
    case Grade_scalar::Float64:
      dispatch_projection<double>(c, base, direction, output);
      break;
  }
}
void bounding_box(const Multi_parameter_filtered_complex& c, std::span<double> lower, std::span<double> upper,
                  bool ignore_infinite) {
  if (c.grade_view().encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed bounding boxes require the caller-owned physical coordinate grid.");
  if (lower.size() != c.num_parameters() || upper.size() != c.num_parameters())
    throw std::invalid_argument("Bounding box extent does not match snapshot.");
  switch (c.grade_view().scalar) {
    case Grade_scalar::Int32:
      dispatch_bounds<std::int32_t>(c, lower, upper, ignore_infinite);
      break;
    case Grade_scalar::Int64:
      dispatch_bounds<std::int64_t>(c, lower, upper, ignore_infinite);
      break;
    case Grade_scalar::Float32:
      dispatch_bounds<float>(c, lower, upper, ignore_infinite);
      break;
    case Grade_scalar::Float64:
      dispatch_bounds<double>(c, lower, upper, ignore_infinite);
      break;
  }
}
}  // namespace Gudhi::multi_persistence

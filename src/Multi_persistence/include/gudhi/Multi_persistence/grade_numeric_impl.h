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
 * @file grade_numeric_impl.h
 * @author David Loiseaux
 * @brief Owner of the line projection and bounding-box kernels declared in gudhi/Multi_parameter_filtered_complex.h.
 * Included by that header.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_GRADE_NUMERIC_IMPL_H_
#define GUDHI_MULTI_PERSISTENCE_GRADE_NUMERIC_IMPL_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_filtration/multi_filtration_utils.h>
#include <gudhi/Multi_persistence/grade_access.h>

namespace Gudhi::multi_persistence {

namespace detail::grade_numeric {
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
// The default projection load: the stored physical grade.
struct Stored_grade {};
// Squeezed codes, read in their stored scalar Code, decoded through borrowed axes of the physical scalar T. Indexed
// codes reserve -1 and -2 for -inf and +inf and lie within their declared axis. Physical coordinate codes are compared
// before indexing: -inf below zero, +inf at or past the axis end.
template <class T, class Code, bool Indexed>
struct Grid_grade {
  const Code* codes;
  std::vector<std::span<const T>> axes;
  T operator()(Chain_offset position, std::size_t p) const {
    const Code code = codes[position];
    const auto axis = axes[p];
    if constexpr (Indexed) {
      if (code == -1) return Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
      if (code == -2) return Gudhi::multi_filtration::detail::MF_T_inf<T>;
    } else {
      if (code < 0) return Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
      if constexpr (std::is_integral_v<Code>) {
        if (static_cast<std::uint64_t>(code) >= axis.size()) return Gudhi::multi_filtration::detail::MF_T_inf<T>;
      } else if (!(static_cast<double>(code) < static_cast<double>(axis.size())))
        return Gudhi::multi_filtration::detail::MF_T_inf<T>;
    }
    return axis[static_cast<std::size_t>(code)];
  }
};
template <class T, std::size_t P, bool MultiCritical, bool Implicit = false, class Decode = Stored_grade>
void project(const Multi_parameter_filtered_complex& complex, std::span<const double> base,
             std::span<const double> direction, std::span<double> output, const Decode& decode = {}) {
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
        else if constexpr (std::is_same_v<Decode, Stored_grade>)
          value = values[corner * width + p];
        else
          value = decode(corner * width + p, p);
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
template <class T, bool MultiCritical, class Decode = Stored_grade>
void dispatch_extent(const Multi_parameter_filtered_complex& c, std::span<const double> b, std::span<const double> d,
                     std::span<double> out, const Decode& decode = {}) {
  switch (c.num_parameters()) {
    case 2:
      project<T, 2, MultiCritical, false>(c, b, d, out, decode);
      break;
    case 3:
      project<T, 3, MultiCritical, false>(c, b, d, out, decode);
      break;
    case 4:
      project<T, 4, MultiCritical, false>(c, b, d, out, decode);
      break;
    default:
      project<T, 0, MultiCritical, false>(c, b, d, out, decode);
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
template <class T, class Code, bool Indexed>
void project_codes(const Multi_parameter_filtered_complex& c, std::span<const Numeric_axis_view> grid,
                   std::span<const double> b, std::span<const double> d, std::span<double> out) {
  Grid_grade<T, Code, Indexed> decode{static_cast<const Code*>(c.grade_view().values), {}};
  decode.axes.reserve(grid.size());
  for (const auto& axis : grid) decode.axes.emplace_back(static_cast<const T*>(axis.values), axis.size);
  if constexpr (!Indexed) {
    if (c.storage_kind() == Lifetime_storage::MultiCritical) return dispatch_extent<T, true>(c, b, d, out, decode);
  }
  dispatch_extent<T, false>(c, b, d, out, decode);
}
template <class F>
void visit_scalar(Grade_scalar scalar, F&& f) {
  switch (scalar) {
    case Grade_scalar::Int32:
      return f(std::int32_t{});
    case Grade_scalar::Int64:
      return f(std::int64_t{});
    case Grade_scalar::Float32:
      return f(float{});
    case Grade_scalar::Float64:
      return f(double{});
  }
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
inline void check_line(const Multi_parameter_filtered_complex& c, std::span<const double> base,
                       std::span<const double> direction, std::span<double> output) {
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
}
}  // namespace detail::grade_numeric
inline void project_to_line(const Multi_parameter_filtered_complex& c, std::span<const double> base,
                            std::span<const double> direction, std::span<double> output) {
  if (c.grade_view().encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed projection requires the caller-owned physical coordinate grid.");
  detail::grade_numeric::check_line(c, base, direction, output);
  if (!c.num_cells()) return;
  switch (c.grade_view().scalar) {
    case Grade_scalar::Int32:
      detail::grade_numeric::dispatch_projection<std::int32_t>(c, base, direction, output);
      break;
    case Grade_scalar::Int64:
      detail::grade_numeric::dispatch_projection<std::int64_t>(c, base, direction, output);
      break;
    case Grade_scalar::Float32:
      detail::grade_numeric::dispatch_projection<float>(c, base, direction, output);
      break;
    case Grade_scalar::Float64:
      detail::grade_numeric::dispatch_projection<double>(c, base, direction, output);
      break;
  }
}
inline void project_to_line(const Multi_parameter_filtered_complex& c, std::span<const Numeric_axis_view> grid,
                            std::span<const double> base, std::span<const double> direction,
                            std::span<double> output) {
  const auto view = c.grade_view();
  const bool indexed = view.encoding == Grade_encoding::Indexed;
  if (indexed ? view.storage != Lifetime_storage::OneCritical : view.storage == Lifetime_storage::DegreeRips)
    throw std::invalid_argument("Grid projection decodes one-critical indexed or explicit physical coordinate codes.");
  if (grid.size() != c.num_parameters()) throw std::invalid_argument("Projection grid needs one axis per parameter.");
  for (std::size_t p = 0; p < grid.size(); ++p) {
    if (grid[p].scalar != grid[0].scalar) throw std::invalid_argument("Grid axes must share one scalar tag.");
    if (grid[p].size && !grid[p].values) throw std::invalid_argument("Projection grid axis has a null payload.");
    if (indexed && grid[p].size != view.axis_lengths[p])
      throw std::invalid_argument("Indexed projection grid axes must have their declared lengths.");
  }
  if (grid.empty()) return project_to_line(c, base, direction, output);
  detail::grade_numeric::check_line(c, base, direction, output);
  if (!c.num_cells()) return;
  detail::grade_numeric::visit_scalar(grid[0].scalar, [&](auto axis) {
    using T = decltype(axis);
    if (indexed)
      detail::grade_numeric::project_codes<T, Grade_index, true>(c, grid, base, direction, output);
    else
      detail::grade_numeric::visit_scalar(view.scalar, [&](auto code) {
        detail::grade_numeric::project_codes<T, decltype(code), false>(c, grid, base, direction, output);
      });
  });
}
inline void bounding_box(const Multi_parameter_filtered_complex& c, std::span<double> lower, std::span<double> upper,
                         bool ignore_infinite) {
  if (c.grade_view().encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed bounding boxes require the caller-owned physical coordinate grid.");
  if (lower.size() != c.num_parameters() || upper.size() != c.num_parameters())
    throw std::invalid_argument("Bounding box extent does not match snapshot.");
  switch (c.grade_view().scalar) {
    case Grade_scalar::Int32:
      detail::grade_numeric::dispatch_bounds<std::int32_t>(c, lower, upper, ignore_infinite);
      break;
    case Grade_scalar::Int64:
      detail::grade_numeric::dispatch_bounds<std::int64_t>(c, lower, upper, ignore_infinite);
      break;
    case Grade_scalar::Float32:
      detail::grade_numeric::dispatch_bounds<float>(c, lower, upper, ignore_infinite);
      break;
    case Grade_scalar::Float64:
      detail::grade_numeric::dispatch_bounds<double>(c, lower, upper, ignore_infinite);
      break;
  }
}
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_GRADE_NUMERIC_IMPL_H_

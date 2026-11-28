/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file grade_access.h
 * @author David Loiseaux
 * @brief Internal access and arithmetic for packed grades, used by the implementation headers only.
 */

#ifndef GUDHI_PACKED_GRADE_ACCESS_H_
#define GUDHI_PACKED_GRADE_ACCESS_H_

#include <gudhi/Multi_persistence/Chain_views.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <boost/multiprecision/cpp_int.hpp>

namespace Gudhi::multi_persistence::detail {
// Fixed inline limbs and allocator=void: portable widened arithmetic without heap allocation.
using Wide_integer = boost::multiprecision::int128_t;
template <class Float, class Integer>
bool exactly_representable_as_float(Integer value) {
  static_assert(std::is_floating_point_v<Float> && std::is_integral_v<Integer>);
  const std::uint64_t magnitude =
      value < 0 ? static_cast<std::uint64_t>(-(value + 1)) + 1 : static_cast<std::uint64_t>(value);
  const unsigned width = std::bit_width(magnitude);
  constexpr unsigned precision = std::numeric_limits<Float>::digits;
  if (width <= precision) return true;
  const unsigned discarded = width - precision;
  return (magnitude & ((std::uint64_t{1} << discarded) - 1)) == 0;
}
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
}  // namespace Gudhi::multi_persistence::detail

#endif  // GUDHI_PACKED_GRADE_ACCESS_H_

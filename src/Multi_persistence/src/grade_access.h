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
 * @brief Internal access and arithmetic for packed grades.
 */

#ifndef GUDHI_PACKED_GRADE_ACCESS_H_
#define GUDHI_PACKED_GRADE_ACCESS_H_

#include <gudhi/Multi_persistence/Chain_views.h>

#include <cmath>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include <bit>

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
T affine_grade(Grade_view view, std::size_t cell, Chain_offset corner);
extern template std::int32_t affine_grade<std::int32_t>(Grade_view, std::size_t, Chain_offset);
extern template std::int64_t affine_grade<std::int64_t>(Grade_view, std::size_t, Chain_offset);
extern template float affine_grade<float>(Grade_view, std::size_t, Chain_offset);
extern template double affine_grade<double>(Grade_view, std::size_t, Chain_offset);
}  // namespace Gudhi::multi_persistence::detail

#endif  // GUDHI_PACKED_GRADE_ACCESS_H_

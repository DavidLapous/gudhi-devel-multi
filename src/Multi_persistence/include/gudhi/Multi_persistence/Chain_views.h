/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Chain_views.h
 * @author David Loiseaux
 * @brief Non-owning views of packed chains and grades.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_CHAIN_VIEWS_H_
#define GUDHI_MULTI_PERSISTENCE_CHAIN_VIEWS_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace Gudhi::multi_persistence {

using Cell_id = std::uint32_t;
using Slice_rank = std::uint32_t;
using Chain_offset = std::uint64_t;
using Chain_dimension = std::int32_t;

enum class Grade_scalar { Int32, Int64, Float32, Float64 };
enum class Grade_encoding { Physical, Indexed };
enum class Lifetime_storage { OneCritical, MultiCritical, DegreeRips };

// Borrowed numerical grid axis; its scalar is selected once per bulk transform.
struct Numeric_axis_view {
  Grade_scalar scalar;
  const void* values;
  std::size_t size;
};

// Non-owning views are valid only while their published complex snapshot is retained.
// Source-cell rows are compressed columns of the mathematical boundary differential.
struct Topology_view {
  std::span<const Chain_offset> boundary_offsets;
  std::span<const Cell_id> boundary_cell_ids;
  std::span<const Chain_dimension> dimensions;

  std::size_t size() const noexcept { return dimensions.size(); }
  std::span<const Cell_id> boundary(Cell_id cell) const {
    if (cell >= dimensions.size()) throw std::out_of_range("Cell ID is outside the stored basis.");
    const auto first = static_cast<std::size_t>(boundary_offsets[cell]);
    const auto count = static_cast<std::size_t>(boundary_offsets[cell + 1] - boundary_offsets[cell]);
    return boundary_cell_ids.subspan(first, count);
  }
};

// Numeric payloads keep their exact scalar type. Select a typed kernel once per bulk operation.
// OC row offsets are implicit. MC offsets delimit packed corners; DegreeRips stores only
// first-axis values and per-cell second-axis starts/steps, never an expanded corner table.
struct Grade_view {
  Grade_scalar scalar;
  Grade_encoding encoding;
  Lifetime_storage storage;
  const void* values;
  std::size_t value_count;
  std::size_t cell_count;
  std::size_t num_parameters;
  std::span<const Chain_offset> cell_corner_offsets;
  const void* second_axis_starts = nullptr;
  const void* second_axis_steps = nullptr;
  std::span<const Chain_offset> axis_lengths;
};

struct Prepared_order_view {
  std::span<const Cell_id> cell_ids;
  std::span<const Slice_rank> equality_groups;
};

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_CHAIN_VIEWS_H_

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

/**
 * @ingroup multi_persistence
 *
 * @brief Non-owning view of the boundaries and dimensions of the cells of a packed chain complex.
 *
 * Source-cell rows are compressed columns of the mathematical boundary differential: `boundary_offsets` has
 * `size() + 1` entries, which are positions in `boundary_cell_ids` and not cell IDs, and the boundary of cell
 * \f$ c \f$, returned by `boundary(c)`, consists of the cell IDs stored from position `boundary_offsets[c]` to
 * position `boundary_offsets[c + 1]` excluded.
 *
 * Copying a view does not extend its lifetime. A view returned by a complex, a @ref Thread_safe_slicer or a
 * @ref Slicer is valid as long as the topology storage has an owner (a complex that shares the topology or a
 * `topology_owner()` handle). The complex constructor copies its input views before returning.
 */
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

/**
 * @ingroup multi_persistence
 *
 * @brief Non-owning view of the grades of the cells of a packed chain complex.
 *
 * Numeric payloads keep their exact scalar type. Select a typed kernel once per bulk operation.
 * OC row offsets are implicit. MC offsets delimit packed corners; DegreeRips stores only
 * first-axis values and per-cell second-axis starts/steps, never an expanded corner table.
 *
 * Offsets are in corner units, not scalar positions: cell \f$ c \f$ has the single corner \f$ c \f$ for OC and the
 * corners `cell_corner_offsets[c]` to `cell_corner_offsets[c + 1]` excluded otherwise. The coordinates of corner
 * \f$ k \f$ start at scalar position `k * num_parameters` of `values`, except for DegreeRips, where `values[k]` is
 * only its first-axis value. All pointers have the element type selected by `scalar`, and `value_count` counts such
 * elements.
 *
 * Borrowing and lifetime are as for @ref Topology_view, but with the grade storage of the snapshot (see
 * `grade_owner()`), which complexes sharing a topology do not necessarily share.
 */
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
  std::span<const Chain_offset> axis_lengths = {};
};

struct Prepared_order_view {
  std::span<const Cell_id> cell_ids;
  std::span<const Slice_rank> equality_groups;
};

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_CHAIN_VIEWS_H_

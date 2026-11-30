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
 * @file Multi_parameter_filtered_complex.h
 * @author David Loiseaux
 * @brief Contains the @ref Gudhi::multi_persistence::Multi_parameter_filtered_complex class.
 */

#ifndef GUDHI_MP_FILTERED_COMPLEX_H_INCLUDED
#define GUDHI_MP_FILTERED_COMPLEX_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gudhi/Multi_persistence/Chain_views.h>
#include <gudhi/Multi_persistence/runtime_profile.h>

namespace Gudhi::multi_persistence {
using Grade_index = std::int32_t;
struct Packed_topology {
  std::vector<Chain_offset> boundary_offsets;
  std::vector<Cell_id> boundary_indices;
  std::vector<Chain_dimension> dimensions;
  std::vector<Chain_dimension> degree_values;
  std::vector<Chain_offset> degree_offsets;
  std::vector<Cell_id> degree_cell_ids;
  std::uint64_t identity = 0;
  std::span<const Cell_id> cells_of_degree(Chain_dimension degree) const;
};
struct Packed_grades {
  Grade_scalar scalar = Grade_scalar::Float64;
  Grade_encoding encoding = Grade_encoding::Physical;
  Lifetime_storage storage = Lifetime_storage::OneCritical;
  std::size_t num_parameters = 0;
  std::size_t cell_count = 0;
  bool is_kcritical = false;
  std::uint64_t identity = 0;
  std::variant<std::vector<std::int32_t>, std::vector<std::int64_t>, std::vector<float>, std::vector<double>>
      physical_values = std::vector<double>{};
  decltype(physical_values) physical_second_starts = std::vector<double>{};
  decltype(physical_values) physical_second_steps = std::vector<double>{};
  std::vector<Grade_index> grade_indices;
  std::vector<Chain_offset> cell_corner_offsets;
  std::vector<Chain_offset> axis_lengths;
  std::vector<Grade_index> degree_first_indices;
  std::vector<Grade_index> degree_second_starts;
  std::vector<Grade_index> degree_second_steps;
  // Derived once at publication: empty means every cell has a nonempty lifetime.
  std::vector<std::uint8_t> present_cells;
};
struct Chain_edit_result;

/** Immutable packed chain snapshot. Copies share only read-only published owners. */
class Multi_parameter_filtered_complex {
 public:
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  static constexpr Dimension nullDimension = -1;
  Multi_parameter_filtered_complex();
  // Borrowed payloads are copied before publication; callers may subsequently mutate them.
  Multi_parameter_filtered_complex(Topology_view topology, Grade_view grades, int coefficient_field = 2);
  Multi_parameter_filtered_complex(std::span<const Chain_offset> offsets, std::span<const Cell_id> indices,
                                   std::span<const Chain_dimension> dimensions, std::span<const Grade_index> codes,
                                   std::size_t rows, std::span<const Chain_offset> axes,
                                   std::optional<std::span<const Chain_offset>> corners = std::nullopt,
                                   int coefficient_field = 2);
  // Alias-free transfer: no writable pointers/references/views/owners into any transferred
  // buffer may survive publication. std::move alone does not establish this precondition.
  static Multi_parameter_filtered_complex from_owned(Packed_topology topology, Packed_grades grades,
                                                     int coefficient_field = 2);
  static Multi_parameter_filtered_complex from_owned(std::vector<Chain_offset> offsets, std::vector<Cell_id> indices,
                                                     std::vector<Chain_dimension> dimensions,
                                                     std::vector<Grade_index> codes, std::vector<Chain_offset> axes,
                                                     int coefficient_field = 2);
  static Multi_parameter_filtered_complex from_degree_rips(
      std::span<const Chain_offset> offsets, std::span<const Cell_id> indices,
      std::span<const Chain_dimension> dimensions, std::span<const Grade_index> first,
      std::span<const Chain_offset> corners, std::span<const Grade_index> starts, std::span<const Grade_index> steps,
      std::span<const Chain_offset> axes, int coefficient_field = 2);

  template <class Scalar>
  Multi_parameter_filtered_complex(std::span<const std::vector<Cell_id>> boundaries,
                                   std::span<const Chain_dimension> dimensions,
                                   const std::vector<std::vector<Scalar>>& lifetimes,
                                   std::optional<std::size_t> width = std::nullopt);
  template <class Scalar>
  Multi_parameter_filtered_complex(std::span<const std::vector<Cell_id>> boundaries,
                                   std::span<const Chain_dimension> dimensions,
                                   const std::vector<std::vector<std::vector<Scalar>>>& lifetimes,
                                   std::optional<std::size_t> width = std::nullopt);
  template <class Scalar>
  Multi_parameter_filtered_complex(Topology_view topology, const std::vector<std::vector<Scalar>>& lifetimes,
                                   std::optional<std::size_t> width = std::nullopt);
  template <class Scalar>
  Multi_parameter_filtered_complex(Topology_view topology,
                                   const std::vector<std::vector<std::vector<Scalar>>>& lifetimes,
                                   std::optional<std::size_t> width = std::nullopt);

  const Packed_topology& topology() const;
  const Packed_grades& grades() const;
  Topology_view topology_view() const;
  Grade_view grade_view() const;
  std::shared_ptr<const Packed_topology> topology_owner() const;
  std::shared_ptr<const Packed_grades> grade_owner() const;
  std::shared_ptr<const Multi_parameter_filtered_complex> snapshot_owner() const;
  std::size_t num_cells() const;
  std::size_t num_parameters() const;
  std::size_t get_number_of_cycle_generators() const;
  std::size_t get_number_of_parameters() const;
  Chain_dimension get_max_dimension() const;
  bool is_ordered_by_dimension() const;
  std::span<const Chain_dimension> get_dimensions() const;
  int coefficient_field() const;
  bool is_kcritical() const;
  Lifetime_storage storage_kind() const;
  std::span<const std::uint8_t> present_cells() const;
  std::uint64_t topology_token() const;
  std::uint64_t grade_token() const;
  std::pair<Chain_offset, Chain_offset> corner_range(Cell_id cell) const;
  Grade_index grade(Chain_offset corner, std::size_t parameter) const;
  bool has_empty_lifetime(Cell_id cell) const;
  bool shares_topology(const Multi_parameter_filtered_complex& other) const;
  Multi_parameter_filtered_complex with_grades(Grade_view replacement) const;
  Multi_parameter_filtered_complex with_grades(
      std::span<const Grade_index> codes, std::size_t rows,
      std::optional<std::span<const Chain_offset>> corners = std::nullopt) const;
  Multi_parameter_filtered_complex remap(const std::vector<std::span<const Grade_index>>& maps,
                                         std::span<const Chain_offset> axes) const;
  Multi_parameter_filtered_complex materialize_corners() const;
  std::int64_t euler_at(std::span<const Grade_index> query) const;
  std::vector<std::int64_t> euler_grid(const std::vector<std::span<const Grade_index>>& axes) const;
  Multi_parameter_filtered_complex coarsen(const std::vector<std::vector<double>>& grid, bool coordinate = true) const;
  Multi_parameter_filtered_complex coarsen(std::span<const Numeric_axis_view> grid, bool coordinate = true) const;
  // `coarsen(axes)` on the exact grid, returned with it: per parameter, the sorted distinct coordinates in the
  // physical scalar, and the int32 rank of every coordinate, without per-coordinate searches.
  std::pair<Multi_parameter_filtered_complex, std::vector<decltype(Packed_grades::physical_values)>> coarsen_exact()
      const;
  Multi_parameter_filtered_complex nondecreasing() const;
  Multi_parameter_filtered_complex normalize(std::span<const double> translation, std::span<const double> scale) const;
  Multi_parameter_filtered_complex astype(Grade_scalar scalar) const;
  Chain_edit_result permute(std::span<const Cell_id> new_to_old) const;
  Chain_edit_result prune(Chain_dimension max_dimension) const;
  Chain_edit_result colex() const;
  friend bool operator==(const Multi_parameter_filtered_complex& a, const Multi_parameter_filtered_complex& b);

 private:
  std::vector<Cell_id> colex_order() const;
  Multi_parameter_filtered_complex(std::shared_ptr<const Packed_topology>, std::shared_ptr<const Packed_grades>);
  std::shared_ptr<const Packed_topology> topology_;
  std::shared_ptr<const Packed_grades> grades_;
};

#ifdef GUDHI_MULTI_PERSISTENCE_COMPILED_RUNTIME
// Compiled profile: physical range construction is instantiated once, by the runtime owner.
#define GUDHI_DECLARE_PHYSICAL_RANGE_CONSTRUCTORS(Scalar)                                  \
  extern template Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(      \
      std::span<const std::vector<Cell_id>>, std::span<const Chain_dimension>,             \
      const std::vector<std::vector<Scalar>>&, std::optional<std::size_t>);                \
  extern template Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(      \
      std::span<const std::vector<Cell_id>>, std::span<const Chain_dimension>,             \
      const std::vector<std::vector<std::vector<Scalar>>>&, std::optional<std::size_t>);   \
  extern template Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(      \
      Topology_view, const std::vector<std::vector<Scalar>>&, std::optional<std::size_t>); \
  extern template Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(      \
      Topology_view, const std::vector<std::vector<std::vector<Scalar>>>&, std::optional<std::size_t>);

GUDHI_DECLARE_PHYSICAL_RANGE_CONSTRUCTORS(std::int32_t)
GUDHI_DECLARE_PHYSICAL_RANGE_CONSTRUCTORS(std::int64_t)
GUDHI_DECLARE_PHYSICAL_RANGE_CONSTRUCTORS(float)
GUDHI_DECLARE_PHYSICAL_RANGE_CONSTRUCTORS(double)
#undef GUDHI_DECLARE_PHYSICAL_RANGE_CONSTRUCTORS
#endif  // GUDHI_MULTI_PERSISTENCE_COMPILED_RUNTIME
struct Chain_edit_result {
  Multi_parameter_filtered_complex complex;
  std::vector<Cell_id> old_to_new;  // Removed cells use UINT32_MAX.
  std::vector<Cell_id> new_to_old;
};
void project_to_line(const Multi_parameter_filtered_complex&, std::span<const double> base,
                     std::span<const double> direction, std::span<double> output);
void bounding_box(const Multi_parameter_filtered_complex&, std::span<double> lower, std::span<double> upper,
                  bool ignore_infinite = true);
}  // namespace Gudhi::multi_persistence

#if GUDHI_MULTI_PERSISTENCE_DEFINITIONS
#include <gudhi/Multi_persistence/packed_complex_impl.h>
#include <gudhi/Multi_persistence/grade_numeric_impl.h>
#endif

#endif  // GUDHI_MP_FILTERED_COMPLEX_H_INCLUDED

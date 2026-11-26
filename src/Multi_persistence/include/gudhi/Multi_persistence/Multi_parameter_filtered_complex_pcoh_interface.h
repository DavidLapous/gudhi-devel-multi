/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Hannah Schreiber
 *
 *    Copyright (C) 2025 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Multi_parameter_filtered_complex_pcoh_interface.h
 * @author Hannah Schreiber
 * @brief Contains the @ref Gudhi::multi_persistence::Multi_parameter_filtered_complex_pcoh_interface class.
 */

#ifndef GUDHI_MP_COMPLEX_PCOH_INTERFACE_H_INCLUDED
#define GUDHI_MP_COMPLEX_PCOH_INTERFACE_H_INCLUDED

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include <gudhi/Multi_persistence/Chain_views.h>

namespace Gudhi::multi_persistence {

// FilteredComplex adapter for the unoptimized F2 cohomology algorithm. It borrows
// topology and the backend's order, never a grade container or a facade.
class Multi_parameter_filtered_complex_pcoh_interface {
 public:
  using Simplex_key = Cell_id;
  using Simplex_handle = Cell_id;
  using Filtration_value = Cell_id;
  using Dimension = Chain_dimension;
  using Map = std::vector<Cell_id>;
  using Filtration_simplex_range = Map;
  using Boundary_simplex_range = std::span<const Cell_id>;

  Multi_parameter_filtered_complex_pcoh_interface() = default;
  Multi_parameter_filtered_complex_pcoh_interface(Topology_view topology, const Map& order,
                                                  std::span<const Chain_dimension> degrees)
      : topology_(topology),
        order_(&order),
        keys_(topology.size(), null_key()),
        ranks_(topology.size(), null_key()),
        compact_dimensions_(topology.size()),
        max_dimension_(degrees.empty() ? -1 : static_cast<Dimension>(degrees.size() - 1)) {
    for (std::size_t cell = 0; cell < topology.size(); ++cell)
      compact_dimensions_[cell] = static_cast<Dimension>(
          std::lower_bound(degrees.begin(), degrees.end(), topology.dimensions[cell]) - degrees.begin());
    for (std::size_t rank = 0; rank < order.size(); ++rank) ranks_[order[rank]] = static_cast<Cell_id>(rank);
  }

  // Copying a raw order pointer is never a valid backend copy. Every transfer
  // receives the destination's order explicitly, including assignment.
  Multi_parameter_filtered_complex_pcoh_interface(const Multi_parameter_filtered_complex_pcoh_interface&) = delete;
  Multi_parameter_filtered_complex_pcoh_interface(Multi_parameter_filtered_complex_pcoh_interface&&) = delete;
  Multi_parameter_filtered_complex_pcoh_interface& operator=(const Multi_parameter_filtered_complex_pcoh_interface&) =
      delete;
  Multi_parameter_filtered_complex_pcoh_interface& operator=(Multi_parameter_filtered_complex_pcoh_interface&&) =
      delete;

  Multi_parameter_filtered_complex_pcoh_interface(const Multi_parameter_filtered_complex_pcoh_interface& other,
                                                  const Map& order) {
    copy_from(other, order);
  }
  Multi_parameter_filtered_complex_pcoh_interface(Multi_parameter_filtered_complex_pcoh_interface&& other,
                                                  const Map& order) noexcept {
    move_from(std::move(other), order);
  }
  void copy_from(const Multi_parameter_filtered_complex_pcoh_interface& other, const Map& order) {
    if (this == &other) {
      if (order_) order_ = &order;
      return;
    }
    topology_ = other.topology_;
    order_ = other.order_ ? &order : nullptr;
    keys_ = other.keys_;
    ranks_ = other.ranks_;
    compact_dimensions_ = other.compact_dimensions_;
    max_dimension_ = other.max_dimension_;
  }
  void move_from(Multi_parameter_filtered_complex_pcoh_interface&& other, const Map& order) noexcept {
    if (this == &other) {
      if (order_) order_ = &order;
      return;
    }
    topology_ = std::exchange(other.topology_, {});
    order_ = std::exchange(other.order_, nullptr) ? &order : nullptr;
    keys_ = std::move(other.keys_);
    ranks_ = std::move(other.ranks_);
    compact_dimensions_ = std::move(other.compact_dimensions_);
    max_dimension_ = std::exchange(other.max_dimension_, -1);
  }
  void initialize(Topology_view topology, const Map& order, std::span<const Chain_dimension> degrees) {
    Multi_parameter_filtered_complex_pcoh_interface replacement(topology, order, degrees);
    move_from(std::move(replacement), order);
  }

  bool is_initialized() const noexcept { return order_ != nullptr; }
  std::size_t num_simplices() const { return order_->size(); }
  Filtration_value filtration(Simplex_handle cell) const { return cell == null_simplex() ? null_key() : ranks_[cell]; }
  Dimension dimension() const { return max_dimension_; }
  Dimension dimension(Simplex_handle cell) const { return cell == null_simplex() ? -1 : compact_dimensions_[cell]; }
  void assign_key(Simplex_handle cell, Simplex_key key) {
    if (cell != null_simplex()) keys_[cell] = key;
  }
  Simplex_key key(Simplex_handle cell) const { return cell == null_simplex() ? null_key() : keys_[cell]; }
  static constexpr Simplex_key null_key() { return std::numeric_limits<Simplex_key>::max(); }
  Simplex_handle simplex(Simplex_key key) const { return key == null_key() ? null_simplex() : (*order_)[key]; }
  static constexpr Simplex_handle null_simplex() { return null_key(); }
  const Filtration_simplex_range& filtration_simplex_range() const { return *order_; }
  Boundary_simplex_range boundary_simplex_range(Simplex_handle cell) const { return topology_.boundary(cell); }
  std::pair<Simplex_handle, Simplex_handle> endpoints(Simplex_handle cell) const {
    const auto boundary = topology_.boundary(cell);
    if (boundary.size() != 2) throw std::logic_error("Endpoints are available only for a two-face boundary.");
    return {boundary[0], boundary[1]};
  }

 private:
  Topology_view topology_{};
  const Map* order_ = nullptr;
  Map keys_;
  Map ranks_;
  std::vector<Chain_dimension> compact_dimensions_;
  Dimension max_dimension_ = -1;
};

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_COMPLEX_PCOH_INTERFACE_H_INCLUDED

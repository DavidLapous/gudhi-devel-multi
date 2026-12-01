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
 * @file Persistence_interface_homology.h
 * @author Hannah Schreiber
 * @brief Contains the @ref Gudhi::multi_persistence::Persistence_interface_homology class.
 */

#ifndef GUDHI_MP_PERSISTENCE_INTERFACE_HOMOLOGY_H_INCLUDED
#define GUDHI_MP_PERSISTENCE_INTERFACE_HOMOLOGY_H_INCLUDED

#include <gudhi/Matrix.h>
#include <gudhi/Multi_persistence/Persistence_backend_detail.h>

namespace Gudhi::multi_persistence {

namespace detail {
// The native R algorithm with flat clearing buckets: the provider's nested
// buckets reserve the whole cell count for every degree. Compact dimensions and
// prefix offsets keep scratch linear in cells plus distinct degrees.
template <class Options>
class Clearing_matrix : public Gudhi::persistence_matrix::Matrix<Options> {
  using Base = Gudhi::persistence_matrix::Matrix<Options>;

 public:
  using Base::Base;
  const typename Base::Barcode& get_current_barcode() {
    if (reduced_) return barcode_;
    const auto count = this->get_number_of_columns();
    std::vector<std::size_t> offsets(static_cast<std::size_t>(this->get_max_dimension() + 2), 0);
    for (Cell_id i = 0; i < count; ++i) ++offsets[this->get_column_dimension(i) + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto next = offsets;
    std::vector<Cell_id> columns(count);
    for (Cell_id i = 0; i < count; ++i) columns[next[this->get_column_dimension(i)]++] = i;
    std::vector<Cell_id> killers(count, missing_cell);
    barcode_.reserve(count);
    for (std::size_t degree = offsets.size() - 1; degree > 0; --degree) {
      const auto dimension = static_cast<typename Base::Dimension>(degree - 1);
      for (auto position = offsets[degree - 1]; position < offsets[degree]; ++position) {
        Cell_id i = columns[position];
        auto& column = this->get_column(i);
        if (column.is_empty()) {
          if (killers[i] == missing_cell) barcode_.emplace_back(i, missing_cell, dimension);
          continue;
        }
        auto pivot = column.get_pivot();
        while (pivot != missing_cell && killers[pivot] != missing_cell) {
          column += this->get_column(killers[pivot]);
          pivot = column.get_pivot();
        }
        if (pivot != missing_cell) {
          killers[pivot] = i;
          this->get_column(pivot).clear();
          barcode_.emplace_back(pivot, i, dimension - 1);
        } else {
          column.clear();
          barcode_.emplace_back(i, missing_cell, dimension);
        }
      }
    }
    reduced_ = true;
    return barcode_;
  }

 private:
  typename Base::Barcode barcode_;
  bool reduced_ = false;
};
}  // namespace detail

// Options vary only the persistence algorithm. No grade storage participates in
// this implementation; a typed factory instantiates exactly one specialization.
template <class PosIdxPersistenceMatrixOptions>
class Persistence_interface_homology final : public detail::Backend_state {
 public:
  using Options = PosIdxPersistenceMatrixOptions;
  using Matrix = std::conditional_t<Options::is_of_boundary_type && !Options::can_retrieve_representative_cycles,
                                    detail::Clearing_matrix<Options>, Gudhi::persistence_matrix::Matrix<Options>>;

  Persistence_interface_homology() = default;
  Persistence_interface_homology(const Persistence_interface_homology& other)
      : Backend_state(other),
        matrix_(other.matrix_ ? std::make_unique<Matrix>(*other.matrix_) : nullptr),
        boundary_scratch_(other.boundary_scratch_),
        barcode_slots_(other.barcode_slots_) {}
  Persistence_interface_homology(Persistence_interface_homology&&) noexcept = default;
  Persistence_interface_homology& operator=(const Persistence_interface_homology& other) {
    if (this == &other) return *this;
    Persistence_interface_homology copy(other);
    return *this = std::move(copy);
  }
  Persistence_interface_homology& operator=(Persistence_interface_homology&& other) noexcept {
    if (this == &other) return *this;
    Backend_state::operator=(std::move(other));
    matrix_ = std::move(other.matrix_);
    boundary_scratch_ = std::move(other.boundary_scratch_);
    barcode_slots_ = std::move(other.barcode_slots_);
    return *this;
  }

  std::unique_ptr<Persistence_backend> clone() const override {
    return std::make_unique<Persistence_interface_homology>(*this);
  }
  bool has_representatives() const noexcept override { return Options::can_retrieve_representative_cycles; }
  bool is_vineyard() const noexcept override { return false; }

  void initialize(Topology_view topology, std::span<const double> arrivals, bool ignore_infinite,
                  std::span<const std::uint8_t> present = {}) override {
    if (!initialized_ || !same_topology(topology_, topology)) validate_topology(topology);
    validate_arrivals(topology, arrivals, ignore_infinite, present);
    set_topology(topology);
    scalar_order(arrivals, ignore_infinite, present);
    build_matrix();
  }
  void update(std::span<const double> arrivals, bool ignore_infinite,
              std::span<const std::uint8_t> present = {}) override {
    require_initialized();
    validate_arrivals(topology_, arrivals, ignore_infinite, present);
    scalar_order(arrivals, ignore_infinite, present);
    build_matrix();
  }
  void reduce(Topology_view topology, Prepared_order_view prepared) override {
    if (!initialized_ || !same_topology(topology_, topology)) validate_topology(topology);
    validate_prepared(topology, prepared);
    set_topology(topology);
    order_.assign(prepared.cell_ids.begin(), prepared.cell_ids.end());
    build_matrix();
  }

  void reduce_values(Topology_view topology, std::span<const double> arrivals) override {
    initialize(topology, arrivals, true);
  }

  const std::vector<Endpoint_pair>& pairs() override {
    require_initialized();
    if (pairs_valid_) return pair_cache_;
    const auto& barcode = matrix_->get_current_barcode();
    // Clearing emits degree-major bars. Public ordinary slots remain ascending
    // birth position, including representative queries on the same exact slots.
    barcode_slots_.assign(order_.size(), detail::missing_cell);
    for (std::size_t slot = 0; slot < barcode.size(); ++slot) {
      const auto& bar = barcode[slot];
      if (bar.birth >= order_.size()) throw std::logic_error("GUDHI returned a birth outside the active basis.");
      barcode_slots_[bar.birth] = static_cast<Cell_id>(slot);
    }
    std::size_t count = 0;
    for (Cell_id slot : barcode_slots_) {
      if (slot == detail::missing_cell) continue;
      const auto& bar = barcode[slot];
      const bool essential = bar.death == Matrix::Bar::inf;
      if (!essential && bar.death >= order_.size())
        throw std::logic_error("GUDHI returned a death outside the active basis.");
      const Cell_id birth = order_[bar.birth];
      pair_cache_.push_back(
          {birth, essential ? detail::missing_cell : order_[bar.death], essential, topology_.dimensions[birth], count});
      barcode_slots_[count++] = slot;
    }
    barcode_slots_.resize(count);
    pairs_valid_ = true;
    return pair_cache_;
  }

  std::vector<Cell_id> representative_cycle(std::uint64_t bar_id, bool update) override {
    require_initialized();
    if constexpr (!Options::can_retrieve_representative_cycles) {
      throw std::logic_error("The R matrix does not retain representative cycles; select RU or Chain.");
    } else {
      pairs();
      if (bar_id >= pair_cache_.size()) throw std::out_of_range("Barcode slot is outside the current barcode.");
      require_representative(static_cast<std::size_t>(bar_id), update);
      const auto& bar = matrix_->get_current_barcode()[barcode_slots_[bar_id]];
      if (update) matrix_->update_representative_cycle(bar);
      const auto& cycle = matrix_->get_representative_cycle(bar);
      std::vector<Cell_id> result;
      result.reserve(cycle.size());
      for (auto rank : cycle) result.push_back(order_.at(rank));
      if (update) cache_representative(static_cast<std::size_t>(bar_id));
      return result;
    }
  }

 private:
  std::unique_ptr<Matrix> matrix_;
  std::vector<Cell_id> boundary_scratch_;
  std::vector<Cell_id> barcode_slots_;

  void build_matrix() {
    auto matrix = std::make_unique<Matrix>(static_cast<unsigned int>(order_.size()));
    for (std::size_t rank = 0; rank < order_.size(); ++rank) {
      Cell_id cell = order_[rank];
      const auto boundary = topology_.boundary(cell);
      boundary_scratch_.resize(boundary.size());
      for (std::size_t i = 0; i < boundary.size(); ++i) boundary_scratch_[i] = inverse_[boundary[i]];
      std::sort(boundary_scratch_.begin(), boundary_scratch_.end());
      matrix->insert_boundary(static_cast<Cell_id>(rank), boundary_scratch_, compact_dimension(cell));
    }
    matrix_ = std::move(matrix);
    initialized_ = true;
    invalidate_results();
  }
};

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_PERSISTENCE_INTERFACE_HOMOLOGY_H_INCLUDED

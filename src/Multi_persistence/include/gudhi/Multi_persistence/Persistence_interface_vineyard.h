/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Hannah Schreiber
 *
 *    Copyright (C) 2026 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Persistence_interface_vineyard.h
 * @author Hannah Schreiber
 * @brief Contains the @ref Gudhi::multi_persistence::Persistence_interface_vineyard class.
 */

#ifndef GUDHI_MP_PERSISTENCE_INTERFACE_VINEYARD_H_INCLUDED
#define GUDHI_MP_PERSISTENCE_INTERFACE_VINEYARD_H_INCLUDED

#include <gudhi/vineyard_base.h>
#include <gudhi/Multi_persistence/Persistence_backend_detail.h>

namespace Gudhi::multi_persistence {

template <class VineyardOptions = Gudhi::vineyard::Default_vineyard_options>
class Persistence_interface_vineyard final : public detail::Backend_state {
 public:
  using Vineyard = Gudhi::vineyard::Vineyard_base<VineyardOptions>;

  Persistence_interface_vineyard() = default;
  Persistence_interface_vineyard(const Persistence_interface_vineyard& other)
      : Backend_state(other),
        active_(other.active_),
        active_inverse_(other.active_inverse_),
        compact_dimensions_(other.compact_dimensions_),
        local_ranks_(other.local_ranks_),
        vine_(other.vine_ ? std::make_unique<Vineyard>(*other.vine_) : nullptr) {}
  Persistence_interface_vineyard(Persistence_interface_vineyard&&) noexcept = default;
  Persistence_interface_vineyard& operator=(const Persistence_interface_vineyard& other) {
    if (this == &other) return *this;
    Persistence_interface_vineyard copy(other);
    return *this = std::move(copy);
  }
  Persistence_interface_vineyard& operator=(Persistence_interface_vineyard&& other) noexcept {
    if (this == &other) return *this;
    Backend_state::operator=(std::move(other));
    active_ = std::move(other.active_);
    active_inverse_ = std::move(other.active_inverse_);
    compact_dimensions_ = std::move(other.compact_dimensions_);
    local_ranks_ = std::move(other.local_ranks_);
    vine_ = std::move(other.vine_);
    return *this;
  }

  std::unique_ptr<Persistence_backend> clone() const override {
    return std::make_unique<Persistence_interface_vineyard>(*this);
  }
  bool has_representatives() const noexcept override { return true; }
  bool is_vineyard() const noexcept override { return true; }

  // Legacy scalar vineyard ignores ignore_infinite, but not empty lifetimes.
  // Its fixed present basis includes ordinary +infinity arrivals; membership
  // changes require a fresh, explicitly selected lifecycle.
  void initialize(Topology_view topology, std::span<const double> arrivals, [[maybe_unused]] bool ignore_infinite,
                  std::span<const std::uint8_t> present = {}) override {
    if (!initialized_ || !same_topology(topology_, topology)) validate_topology(topology);
    validate_arrivals(topology, arrivals, false, present);
    std::size_t count = 0;
    for (std::size_t cell = 0; cell < topology.size(); ++cell) count += cell_present(present, cell);
    check_size(count);
    set_topology(topology);
    active_.clear();
    active_.reserve(count);
    for (std::size_t cell = 0; cell < topology.size(); ++cell)
      if (cell_present(present, cell)) active_.push_back(static_cast<Cell_id>(cell));
    prepare_active();
    if (active_.empty())
      vine_.reset();
    else
      vine_ = std::make_unique<Vineyard>(Boundaries{topology_, &active_, &active_inverse_}, compact_dimensions_,
                                         Initial_arrivals{arrivals, &active_});
    initialized_ = true;
    finish_update();
  }

  void update(std::span<const double> arrivals, [[maybe_unused]] bool ignore_infinite,
              std::span<const std::uint8_t> present = {}) override {
    require_initialized();
    validate_arrivals(topology_, arrivals, false, present);
    for (std::size_t cell = 0; cell < topology_.size(); ++cell)
      if (cell_present(present, cell) != (active_inverse_[cell] != detail::missing_cell))
        throw std::invalid_argument(
            "Scalar vineyard updates require the initialized present basis; initialize a new lifecycle.");
    if (vine_) vine_->update(Raw_arrivals{arrivals, &active_});
    finish_update();
  }

  void reduce(Topology_view topology, Prepared_order_view prepared) override {
    if (!initialized_ || !same_topology(topology_, topology)) validate_topology(topology);
    validate_prepared(topology, prepared);
    check_size(prepared.cell_ids.size());
    if (initialized_) {
      if (!same_topology(topology_, topology) || prepared.cell_ids.size() != active_.size())
        throw std::invalid_argument(
            "Vineyard updates require the same snapshot and active basis; initialize a new lifecycle.");
      for (Cell_id cell : active_)
        if (inverse_[cell] == detail::missing_cell)
          throw std::invalid_argument("Vineyard updates require the same active basis; initialize a new lifecycle.");
      local_ranks_.resize(active_.size());
      for (std::size_t i = 0; i < active_.size(); ++i) local_ranks_[i] = inverse_[active_[i]];
      if (vine_) vine_->update(local_ranks_);
    } else {
      set_topology(topology);
      active_.assign(prepared.cell_ids.begin(), prepared.cell_ids.end());
      std::sort(active_.begin(), active_.end());
      prepare_active();
      local_ranks_.resize(active_.size());
      for (std::size_t i = 0; i < active_.size(); ++i) local_ranks_[i] = inverse_[active_[i]];
      if (!active_.empty())
        vine_ = std::make_unique<Vineyard>(Boundaries{topology_, &active_, &active_inverse_}, compact_dimensions_,
                                           local_ranks_);
      initialized_ = true;
    }
    finish_update();
  }

  void reduce_values(Topology_view topology, std::span<const double> arrivals) override {
    if (initialized_ && !same_topology(topology_, topology))
      throw std::invalid_argument("Vineyard updates require the same snapshot; initialize a new lifecycle.");
    if (!initialized_) validate_topology(topology);
    validate_arrivals(topology, arrivals, true);
    const double infinity = std::numeric_limits<double>::infinity();
    std::size_t count = 0;
    for (std::size_t cell = 0; cell < topology.size(); ++cell) {
      const bool present = arrivals[cell] != infinity;
      if (initialized_ && present != (active_inverse_[cell] != detail::missing_cell))
        throw std::invalid_argument("Vineyard updates require the same active basis; initialize a new lifecycle.");
      count += present;
    }
    check_size(count);
    if (!initialized_) {
      set_topology(topology);
      active_.clear();
      active_.reserve(count);
      for (std::size_t cell = 0; cell < topology.size(); ++cell)
        if (arrivals[cell] != infinity) active_.push_back(static_cast<Cell_id>(cell));
      prepare_active();
      if (!active_.empty())
        vine_ = std::make_unique<Vineyard>(Boundaries{topology_, &active_, &active_inverse_}, compact_dimensions_,
                                           Initial_arrivals{arrivals, &active_});
      initialized_ = true;
    } else if (vine_) {
      // No canonical order is prepared per line: the retained vineyard compares
      // actual scalar arrivals strictly, preserving ties and native bar slots.
      vine_->update(Raw_arrivals{arrivals, &active_});
    }
    finish_update();
  }

  const std::vector<Endpoint_pair>& pairs() override {
    require_initialized();
    if (pairs_valid_) return pair_cache_;
    if (vine_) {
      std::uint64_t slot = 0;
      for (const auto& bar : vine_->get_current_barcode()) {
        const Cell_id birth = active_.at(bar.birth);
        const bool essential = bar.death == Vineyard::Bar::inf;
        pair_cache_.push_back({birth, essential ? detail::missing_cell : active_.at(bar.death), essential,
                               topology_.dimensions[birth], slot++});
      }
    }
    pairs_valid_ = true;
    return pair_cache_;
  }

  std::vector<Cell_id> representative_cycle(std::uint64_t bar_id, bool update) override {
    require_initialized();
    pairs();
    if (bar_id >= pair_cache_.size()) throw std::out_of_range("Barcode slot is outside the current barcode.");
    require_representative(static_cast<std::size_t>(bar_id), update);
    std::vector<Cell_id> result;
    // Vineyard returns local active IDs, already correcting Chain pivot positions.
    for (auto cell : vine_->get_current_representative_cycle(static_cast<Cell_id>(bar_id), update))
      result.push_back(active_.at(cell));
    if (update) cache_representative(static_cast<std::size_t>(bar_id));
    return result;
  }

 private:
  struct Boundary_row {
    std::span<const Cell_id> cells;
    const std::vector<Cell_id>* inverse;
    std::size_t size() const { return cells.size(); }
    Cell_id operator[](std::size_t i) const { return (*inverse)[cells[i]]; }
  };
  struct Boundaries {
    Topology_view topology;
    const std::vector<Cell_id>* active;
    const std::vector<Cell_id>* inverse;
    std::size_t size() const { return active->size(); }
    Boundary_row operator[](std::size_t i) const { return {topology.boundary((*active)[i]), inverse}; }
  };
  struct Initial_arrivals {
    std::span<const double> values;
    const std::vector<Cell_id>* active;
    std::size_t size() const { return active->size(); }
    std::pair<double, Cell_id> operator[](std::size_t i) const {
      Cell_id cell = (*active)[i];
      return {values[cell], cell};
    }
  };
  struct Raw_arrivals {
    std::span<const double> values;
    const std::vector<Cell_id>* active;
    std::size_t size() const { return active->size(); }
    double operator[](std::size_t i) const { return values[(*active)[i]]; }
  };

  std::vector<Cell_id> active_;
  std::vector<Cell_id> active_inverse_;
  std::vector<Chain_dimension> compact_dimensions_;
  std::vector<Cell_id> local_ranks_;
  std::unique_ptr<Vineyard> vine_;

  static void check_size(std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("GUDHI vineyard requires an active cell count that fits signed int swap positions.");
  }
  void prepare_active() {
    active_inverse_.assign(topology_.size(), detail::missing_cell);
    compact_dimensions_.resize(active_.size());
    for (std::size_t i = 0; i < active_.size(); ++i) {
      active_inverse_[active_[i]] = static_cast<Cell_id>(i);
      compact_dimensions_[i] = compact_dimension(active_[i]);
    }
  }
  void finish_update() {
    order_.clear();
    order_.reserve(active_.size());
    if (vine_)
      for (Cell_id local : vine_->get_current_order()) order_.push_back(active_[local]);
    invalidate_results();
  }
};

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_PERSISTENCE_INTERFACE_VINEYARD_H_INCLUDED

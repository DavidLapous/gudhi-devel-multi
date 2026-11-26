/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Persistence_backend_detail.h
 * @author David Loiseaux
 * @brief Shared internal state for native persistence backends.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_DETAIL_H_
#define GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_DETAIL_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <gudhi/Multi_persistence/Persistence_backend.h>

namespace Gudhi::multi_persistence::detail {

inline constexpr Cell_id missing_cell = std::numeric_limits<Cell_id>::max();

// Mutable scratch belongs to the algorithm, while spans borrow the worker's snapshot.
// This implementation header is not part of the worker/binding declaration layer.
class Backend_state : public Persistence_backend {
 public:
  Backend_state() = default;
  Backend_state(const Backend_state&) = default;
  Backend_state& operator=(const Backend_state&) = default;
  Backend_state(Backend_state&& other) noexcept
      : topology_(std::exchange(other.topology_, {})),
        initialized_(std::exchange(other.initialized_, false)),
        order_(std::move(other.order_)),
        inverse_(std::move(other.inverse_)),
        degrees_(std::move(other.degrees_)),
        pair_cache_(std::move(other.pair_cache_)),
        representative_valid_(std::move(other.representative_valid_)),
        pairs_valid_(std::exchange(other.pairs_valid_, false)) {}
  Backend_state& operator=(Backend_state&& other) noexcept {
    if (this == &other) return *this;
    topology_ = std::exchange(other.topology_, {});
    initialized_ = std::exchange(other.initialized_, false);
    order_ = std::move(other.order_);
    inverse_ = std::move(other.inverse_);
    degrees_ = std::move(other.degrees_);
    pair_cache_ = std::move(other.pair_cache_);
    representative_valid_ = std::move(other.representative_valid_);
    pairs_valid_ = std::exchange(other.pairs_valid_, false);
    return *this;
  }

  bool initialized() const noexcept override { return initialized_; }
  const std::vector<Cell_id>& current_order() const override { return order_; }

  std::vector<std::vector<Cell_id>> representative_cycles(
      bool update, std::optional<Chain_dimension> dimension = std::nullopt) override;

 protected:
  Topology_view topology_{};
  bool initialized_ = false;
  std::vector<Cell_id> order_;
  std::vector<Cell_id> inverse_;
  std::vector<Chain_dimension> degrees_;
  std::vector<Endpoint_pair> pair_cache_;
  std::vector<std::uint8_t> representative_valid_;
  bool pairs_valid_ = false;

  void require_initialized() const;
  void require_representative(std::size_t slot, bool update) const;
  void invalidate_results();
  void cache_representative(std::size_t slot);

  static void validate_topology(Topology_view topology);

  void set_topology(Topology_view topology);

  Chain_dimension compact_dimension(Cell_id cell) const {
    return static_cast<Chain_dimension>(std::lower_bound(degrees_.begin(), degrees_.end(), topology_.dimensions[cell]) -
                                        degrees_.begin());
  }

  void validate_prepared(Topology_view topology, Prepared_order_view prepared);

  static void validate_presence(std::size_t cells, std::span<const std::uint8_t> present);

  static bool cell_present(std::span<const std::uint8_t> present, std::size_t cell) {
    return present.empty() || present[cell] != 0;
  }

  static void validate_arrivals(Topology_view topology, std::span<const double> arrivals, bool ignore_infinite,
                                std::span<const std::uint8_t> present = {});

  void scalar_order(std::span<const double> arrivals, bool ignore_infinite, std::span<const std::uint8_t> present = {});

  static bool same_topology(Topology_view a, Topology_view b) noexcept {
    return a.dimensions.data() == b.dimensions.data() && a.dimensions.size() == b.dimensions.size() &&
           a.boundary_offsets.data() == b.boundary_offsets.data() &&
           a.boundary_offsets.size() == b.boundary_offsets.size() &&
           a.boundary_cell_ids.data() == b.boundary_cell_ids.data() &&
           a.boundary_cell_ids.size() == b.boundary_cell_ids.size();
  }
};

}  // namespace Gudhi::multi_persistence::detail

#endif  // GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_DETAIL_H_

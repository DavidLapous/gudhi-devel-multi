/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file persistence_backend.cpp
 * @author David Loiseaux
 * @brief Shared implementation and selection of native persistence backends.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gudhi/Multi_persistence/Persistence_backend.h>
#include <gudhi/Multi_persistence/Persistence_backend_detail.h>
#include <gudhi/Multi_persistence/Persistence_interface_cohomology.h>

namespace Gudhi::multi_persistence {
namespace detail {
std::unique_ptr<Persistence_backend> make_unordered_set_backend(const Backend_options&);
std::unique_ptr<Persistence_backend> make_vector_backend(const Backend_options&);
std::unique_ptr<Persistence_backend> make_intrusive_set_backend(const Backend_options&);
}  // namespace detail

void detail::Backend_state::validate_topology(Topology_view topology) {
  if (topology.size() > detail::missing_cell)
    throw std::overflow_error("Stored cell count exceeds the uint32 index range.");
  if (topology.boundary_offsets.size() != topology.size() + 1 || topology.boundary_offsets.front() != 0 ||
      topology.boundary_offsets.back() != topology.boundary_cell_ids.size())
    throw std::invalid_argument("Topology offsets must delimit every stored boundary column.");
  for (std::size_t cell = 0; cell < topology.size(); ++cell) {
    if (topology.dimensions[cell] < 0) throw std::invalid_argument("Chain dimensions must be nonnegative.");
    if (topology.boundary_offsets[cell] > topology.boundary_offsets[cell + 1] ||
        topology.boundary_offsets[cell + 1] > topology.boundary_cell_ids.size())
      throw std::invalid_argument("Topology offsets must be nondecreasing and within the boundary payload.");
    for (Cell_id face : topology.boundary(static_cast<Cell_id>(cell))) {
      if (face >= topology.size()) throw std::invalid_argument("Boundary cell ID is outside the stored basis.");
      if (topology.dimensions[cell] == 0 || topology.dimensions[face] != topology.dimensions[cell] - 1)
        throw std::invalid_argument("Every boundary incidence must lower chain dimension by one.");
    }
  }
  // Providers cache admission for the retained immutable topology. Allocate the
  // sparse parity workspace only if an adjacent composition has any incidences.
  std::vector<std::uint8_t> parity;
  std::vector<Cell_id> touched;
  for (std::size_t cell = 0; cell < topology.size(); ++cell) {
    for (Cell_id face : topology.boundary(static_cast<Cell_id>(cell))) {
      for (Cell_id entry : topology.boundary(face)) {
        if (parity.empty()) {
          parity.resize(topology.size(), 0);
          touched.reserve(std::min(topology.size(), topology.boundary_cell_ids.size()));
        }
        if (!(parity[entry] & 2)) {
          parity[entry] = 2;
          touched.push_back(entry);
        }
        parity[entry] ^= 1;
      }
    }
    for (Cell_id entry : touched) {
      if (parity[entry] & 1) throw std::invalid_argument("Boundary differentials do not satisfy d^2 = 0 over F2.");
      parity[entry] = 0;
    }
    touched.clear();
  }
}

std::vector<std::vector<Cell_id>> detail::Backend_state::representative_cycles(
    bool update, std::optional<Chain_dimension> dimension) {
  require_initialized();
  if (!has_representatives())
    throw std::logic_error("This persistence backend does not provide representative cycles.");
  if (dimension && *dimension < 0) throw std::invalid_argument("Representative-cycle dimension must be nonnegative.");
  const auto& barcode = pairs();
  std::vector<std::vector<Cell_id>> result;
  if (!dimension) result.reserve(barcode.size());
  // Both cache-only and refreshed queries use explicit bar slots, never GUDHI's
  // unspecified bulk cycle enumeration (which can retain obsolete vine births).
  for (const auto& pair : barcode)
    if (!dimension || pair.dimension == *dimension) result.push_back(representative_cycle(pair.bar_id, update));
  return result;
}

void detail::Backend_state::require_initialized() const {
  if (!initialized_) throw std::logic_error("Persistence must be initialized before this operation.");
}

void detail::Backend_state::require_representative(std::size_t slot, bool update) const {
  if (slot >= pair_cache_.size()) throw std::out_of_range("Barcode slot is outside the current barcode.");
  if (!update && (slot >= representative_valid_.size() || !representative_valid_[slot]))
    throw std::logic_error("Representative cycle is not cached for this query; request update=true first.");
  if (order_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error("GUDHI representative cycles require an active cell count that fits signed int.");
}

void detail::Backend_state::invalidate_results() {
  pair_cache_.clear();
  representative_valid_.clear();
  pairs_valid_ = false;
}

void detail::Backend_state::cache_representative(std::size_t slot) {
  representative_valid_.resize(pair_cache_.size(), 0);
  representative_valid_[slot] = 1;
}

void detail::Backend_state::set_topology(Topology_view topology) {
  if (initialized_ && same_topology(topology_, topology)) return;
  topology_ = topology;
  // Compact labels prevent provider degree buckets from growing through a huge
  // sparse dimension label. Public pair degrees are always read from cell IDs.
  degrees_.assign(topology.dimensions.begin(), topology.dimensions.end());
  std::sort(degrees_.begin(), degrees_.end());
  degrees_.erase(std::unique(degrees_.begin(), degrees_.end()), degrees_.end());
  if (degrees_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error("GUDHI compact dimension range exceeds signed int.");
}

void detail::Backend_state::validate_prepared(Topology_view topology, Prepared_order_view prepared) {
  if (prepared.cell_ids.size() != prepared.equality_groups.size())
    throw std::invalid_argument("Equality groups must have one entry per active ordered cell.");
  if (prepared.cell_ids.size() > missing_cell) throw std::overflow_error("Active order exceeds the uint32 rank range.");
  inverse_.assign(topology.size(), missing_cell);
  for (std::size_t rank = 0; rank < prepared.cell_ids.size(); ++rank) {
    const Cell_id cell = prepared.cell_ids[rank];
    if (cell >= topology.size()) throw std::invalid_argument("Prepared cell ID is outside the stored basis.");
    if (inverse_[cell] != missing_cell)
      throw std::invalid_argument("Prepared active order contains duplicate cell IDs.");
    if (rank) {
      if (prepared.equality_groups[rank] < prepared.equality_groups[rank - 1])
        throw std::invalid_argument("Equality groups must be nondecreasing.");
      const Cell_id previous = prepared.cell_ids[rank - 1];
      if (prepared.equality_groups[rank] == prepared.equality_groups[rank - 1] &&
          std::pair(topology.dimensions[cell], cell) < std::pair(topology.dimensions[previous], previous))
        throw std::invalid_argument("Equal-time cells must be ordered by dimension and then stable cell ID.");
    }
    for (Cell_id face : topology.boundary(cell))
      if (inverse_[face] == missing_cell)
        throw std::invalid_argument("Every active boundary cell must be active and earlier in the prepared order.");
    inverse_[cell] = static_cast<Cell_id>(rank);
  }
}

void detail::Backend_state::validate_presence(std::size_t cells, std::span<const std::uint8_t> present) {
  if (!present.empty() && present.size() != cells)
    throw std::invalid_argument("The present-cell mask must have one entry per stored cell.");
  for (std::uint8_t value : present)
    if (value > 1) throw std::invalid_argument("The present-cell mask must contain only zero or one.");
}

void detail::Backend_state::validate_arrivals(Topology_view topology, std::span<const double> arrivals,
                                              bool ignore_infinite, std::span<const std::uint8_t> present) {
  if (arrivals.size() != topology.size())
    throw std::invalid_argument("Persistence arrivals must contain one value per stable cell ID.");
  validate_presence(topology.size(), present);
  for (double value : arrivals)
    if (std::isnan(value)) throw std::invalid_argument("Persistence arrivals must not contain NaNs.");
  for (std::size_t cell = 0; cell < topology.size(); ++cell) {
    if (!cell_present(present, cell) || (ignore_infinite && arrivals[cell] == std::numeric_limits<double>::infinity()))
      continue;
    for (Cell_id face : topology.boundary(static_cast<Cell_id>(cell)))
      if (!cell_present(present, face) ||
          (ignore_infinite && arrivals[face] == std::numeric_limits<double>::infinity()) ||
          arrivals[face] > arrivals[cell])
        throw std::invalid_argument("Every active boundary cell must be active and arrive no later than its coface.");
  }
}

void detail::Backend_state::scalar_order(std::span<const double> arrivals, bool ignore_infinite,
                                         std::span<const std::uint8_t> present) {
  order_.clear();
  order_.reserve(topology_.size());
  for (std::size_t cell = 0; cell < topology_.size(); ++cell)
    if (cell_present(present, cell) && (!ignore_infinite || arrivals[cell] != std::numeric_limits<double>::infinity()))
      order_.push_back(static_cast<Cell_id>(cell));
  // Legacy scalar providers reduce dimension-major; ID refinement is only for
  // initialization/rebuild. Vineyard updates compare raw arrivals strictly.
  std::sort(order_.begin(), order_.end(), [&](Cell_id a, Cell_id b) {
    if (topology_.dimensions[a] != topology_.dimensions[b]) return topology_.dimensions[a] < topology_.dimensions[b];
    if (arrivals[a] != arrivals[b]) return arrivals[a] < arrivals[b];
    return a < b;
  });
  inverse_.assign(topology_.size(), missing_cell);
  for (std::size_t rank = 0; rank < order_.size(); ++rank) inverse_[order_[rank]] = static_cast<Cell_id>(rank);
}

std::unique_ptr<Persistence_backend> make_persistence_backend(const Backend_options& options) {
  switch (options.kind) {
    case Backend_kind::Graph:
      throw std::invalid_argument("Graph is a downstream provider; supply its backend factory to the native worker.");
    case Backend_kind::Cohomology:
      if (options.vineyard) throw std::invalid_argument("The cohomology backend does not support vineyard updates.");
      return std::make_unique<Persistence_interface_cohomology>();
    case Backend_kind::Matrix:
      if (options.vineyard && options.matrix == Matrix_form::R)
        throw std::invalid_argument("The R matrix does not support vineyard updates; select RU or Chain.");
      switch (options.column) {
        case Column_policy::UnorderedSet:
          return detail::make_unordered_set_backend(options);
        case Column_policy::Vector:
          return detail::make_vector_backend(options);
        case Column_policy::IntrusiveSet:
          return detail::make_intrusive_set_backend(options);
      }
      throw std::invalid_argument("Unknown persistence column policy.");
  }
  throw std::invalid_argument("Unknown persistence backend kind.");
}
}  // namespace Gudhi::multi_persistence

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
 * @file Persistence_interface_cohomology.h
 * @author Hannah Schreiber
 * @brief Contains the @ref Gudhi::multi_persistence::Persistence_interface_cohomology class and its typed factory.
 */

#ifndef GUDHI_MP_PERSISTENCE_INTERFACE_COHOMOLOGY_H_INCLUDED
#define GUDHI_MP_PERSISTENCE_INTERFACE_COHOMOLOGY_H_INCLUDED

#include <memory>
#include <stdexcept>

#include <gudhi/Multi_persistence/Multi_parameter_filtered_complex_pcoh_interface.h>
#include <gudhi/Multi_persistence/Persistence_backend_detail.h>
#include <gudhi/Multi_persistence/runtime_profile.h>

namespace Gudhi::multi_persistence {

// The F2 cohomology provider is independent of grade codecs, matrix policies and numerical
// preparation. Its adapter always binds this instance's order. This header owns its definitions.
class Persistence_interface_cohomology final : public detail::Backend_state {
 public:
  Persistence_interface_cohomology() = default;
  Persistence_interface_cohomology(const Persistence_interface_cohomology& other);
  Persistence_interface_cohomology(Persistence_interface_cohomology&& other) noexcept;
  Persistence_interface_cohomology& operator=(const Persistence_interface_cohomology& other);
  Persistence_interface_cohomology& operator=(Persistence_interface_cohomology&& other) noexcept;

  std::unique_ptr<Persistence_backend> clone() const override;
  bool has_representatives() const noexcept override { return false; }
  void initialize(Topology_view topology, std::span<const double> arrivals, bool ignore_infinite,
                  std::span<const std::uint8_t> present = {}) override;
  void update(std::span<const double> arrivals, bool ignore_infinite,
              std::span<const std::uint8_t> present = {}) override;
  void reduce(Topology_view topology, Prepared_order_view order) override;
  void reduce_values(Topology_view topology, std::span<const double> arrivals) override;
  const std::vector<Endpoint_pair>& pairs() override;
  std::vector<Cell_id> representative_cycle(std::uint64_t bar_id, bool update) override;

 private:
  Multi_parameter_filtered_complex_pcoh_interface interface_;
  void compute();
};

/**
 * @ingroup multi_persistence
 *
 * @brief Typed @ref Backend_factory of the F2 cohomology backend. The options passed to it must select
 * `Backend_kind::Cohomology` without vineyard updates; their matrix form and column policy are ignored. Otherwise
 * `std::invalid_argument` is thrown.
 */
std::unique_ptr<Persistence_backend> make_cohomology_persistence_backend(const Backend_options& options);

}  // namespace Gudhi::multi_persistence

#if GUDHI_MULTI_PERSISTENCE_DEFINITIONS
#include <gudhi/Persistent_cohomology.h>

namespace Gudhi::multi_persistence {

GUDHI_MULTI_PERSISTENCE_INLINE Persistence_interface_cohomology::Persistence_interface_cohomology(
    const Persistence_interface_cohomology& other)
    : Backend_state(other), interface_(other.interface_, order_) {}

GUDHI_MULTI_PERSISTENCE_INLINE Persistence_interface_cohomology::Persistence_interface_cohomology(
    Persistence_interface_cohomology&& other) noexcept
    : Backend_state(std::move(other)), interface_(std::move(other.interface_), order_) {}

GUDHI_MULTI_PERSISTENCE_INLINE Persistence_interface_cohomology& Persistence_interface_cohomology::operator=(
    const Persistence_interface_cohomology& other) {
  if (this == &other) return *this;
  Persistence_interface_cohomology copy(other);
  return *this = std::move(copy);
}

GUDHI_MULTI_PERSISTENCE_INLINE Persistence_interface_cohomology& Persistence_interface_cohomology::operator=(
    Persistence_interface_cohomology&& other) noexcept {
  if (this == &other) return *this;
  Backend_state::operator=(std::move(other));
  interface_.move_from(std::move(other.interface_), order_);
  return *this;
}

GUDHI_MULTI_PERSISTENCE_INLINE std::unique_ptr<Persistence_backend> Persistence_interface_cohomology::clone() const {
  return std::make_unique<Persistence_interface_cohomology>(*this);
}

GUDHI_MULTI_PERSISTENCE_INLINE void Persistence_interface_cohomology::initialize(
    Topology_view topology, std::span<const double> arrivals, bool ignore_infinite,
    std::span<const std::uint8_t> present) {
  if (!initialized_ || !same_topology(topology_, topology)) validate_topology(topology);
  validate_arrivals(topology, arrivals, ignore_infinite, present);
  set_topology(topology);
  scalar_order(arrivals, ignore_infinite, present);
  compute();
}

GUDHI_MULTI_PERSISTENCE_INLINE void Persistence_interface_cohomology::update(std::span<const double> arrivals,
                                                                             bool ignore_infinite,
                                                                             std::span<const std::uint8_t> present) {
  require_initialized();
  validate_arrivals(topology_, arrivals, ignore_infinite, present);
  scalar_order(arrivals, ignore_infinite, present);
  compute();
}

GUDHI_MULTI_PERSISTENCE_INLINE void Persistence_interface_cohomology::reduce(Topology_view topology,
                                                                             Prepared_order_view prepared) {
  if (!initialized_ || !same_topology(topology_, topology)) validate_topology(topology);
  validate_prepared(topology, prepared);
  set_topology(topology);
  order_.assign(prepared.cell_ids.begin(), prepared.cell_ids.end());
  compute();
}

GUDHI_MULTI_PERSISTENCE_INLINE void Persistence_interface_cohomology::reduce_values(Topology_view topology,
                                                                                    std::span<const double> arrivals) {
  initialize(topology, arrivals, true);
}

GUDHI_MULTI_PERSISTENCE_INLINE void Persistence_interface_cohomology::compute() {
  interface_.initialize(topology_, order_, degrees_);
  using Cohomology =
      Gudhi::persistent_cohomology::Persistent_cohomology<Multi_parameter_filtered_complex_pcoh_interface,
                                                          Gudhi::persistent_cohomology::Field_Zp>;
  Cohomology cohomology(interface_, true);
  cohomology.init_coefficients(2);
  cohomology.compute_persistent_cohomology_without_optimizations(0);
  invalidate_results();
  for (const auto& native_pair : cohomology.get_persistent_pairs()) {
    const Cell_id birth = std::get<0>(native_pair);
    const Cell_id death = std::get<1>(native_pair);
    const bool essential = death == Multi_parameter_filtered_complex_pcoh_interface::null_simplex();
    if (birth >= topology_.size() || (!essential && death >= topology_.size()))
      throw std::logic_error("GUDHI cohomology returned an endpoint outside the stored basis.");
    pair_cache_.push_back({birth, essential ? detail::missing_cell : death, essential, topology_.dimensions[birth], 0});
  }
  std::sort(pair_cache_.begin(), pair_cache_.end(),
            [&](const Endpoint_pair& a, const Endpoint_pair& b) { return inverse_[a.birth] < inverse_[b.birth]; });
  for (std::size_t slot = 0; slot < pair_cache_.size(); ++slot) pair_cache_[slot].bar_id = slot;
  initialized_ = true;
  pairs_valid_ = true;
}

GUDHI_MULTI_PERSISTENCE_INLINE const std::vector<Endpoint_pair>& Persistence_interface_cohomology::pairs() {
  require_initialized();
  return pair_cache_;
}

GUDHI_MULTI_PERSISTENCE_INLINE std::vector<Cell_id> Persistence_interface_cohomology::representative_cycle(
    std::uint64_t, bool) {
  require_initialized();
  throw std::logic_error("The cohomology backend does not provide representative cycles.");
}

GUDHI_MULTI_PERSISTENCE_INLINE std::unique_ptr<Persistence_backend> make_cohomology_persistence_backend(
    const Backend_options& options) {
  // The matrix form and column policy do not describe this provider and are ignored.
  if (options.kind != Backend_kind::Cohomology)
    throw std::invalid_argument("The cohomology persistence backend factory requires Cohomology backend options.");
  if (options.vineyard) throw std::invalid_argument("The cohomology backend does not support vineyard updates.");
  return std::make_unique<Persistence_interface_cohomology>();
}

}  // namespace Gudhi::multi_persistence
#endif  // GUDHI_MULTI_PERSISTENCE_DEFINITIONS

#endif  // GUDHI_MP_PERSISTENCE_INTERFACE_COHOMOLOGY_H_INCLUDED

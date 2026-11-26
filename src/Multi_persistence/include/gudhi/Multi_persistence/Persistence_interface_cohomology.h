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
 * @brief Contains the @ref Gudhi::multi_persistence::Persistence_interface_cohomology class.
 */

#ifndef GUDHI_MP_PERSISTENCE_INTERFACE_COHOMOLOGY_H_INCLUDED
#define GUDHI_MP_PERSISTENCE_INTERFACE_COHOMOLOGY_H_INCLUDED

#include <gudhi/Multi_persistence/Multi_parameter_filtered_complex_pcoh_interface.h>
#include <gudhi/Multi_persistence/Persistence_backend_detail.h>

namespace Gudhi::multi_persistence {

// The F2 cohomology provider is compiled independently of grade codecs, matrix
// policies and numerical preparation. Its adapter always binds this instance's order.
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

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_PERSISTENCE_INTERFACE_COHOMOLOGY_H_INCLUDED

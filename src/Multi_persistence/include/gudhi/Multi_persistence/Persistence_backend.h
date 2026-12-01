/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Persistence_backend.h
 * @author David Loiseaux
 * @brief Interface and factory type of native persistence backends.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_H_
#define GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <gudhi/Multi_persistence/Chain_views.h>

namespace Gudhi::multi_persistence {

struct Endpoint_pair {
  Cell_id birth;
  Cell_id death;
  bool essential;
  Chain_dimension dimension;
  std::uint64_t bar_id;
};

// Algorithms own all mutable state. Topology spans refer to the immutable complex
// retained by their query worker and outlive algorithm teardown. No grade type or
// numerical grid participates in the algorithm's instantiation. Admitted topology
// must satisfy d^2 = 0 over F2: a precondition, never traversed by a backend.
class Persistence_backend {
 public:
  virtual ~Persistence_backend() = default;
  virtual std::unique_ptr<Persistence_backend> clone() const = 0;
  virtual bool initialized() const noexcept = 0;
  virtual bool has_representatives() const noexcept = 0;
  // A vineyard backend keeps its barcode slots across updates of a fixed active
  // basis; its owning worker starts a new lifecycle when that basis changes. The
  // mode is a property of the algorithm: every backend a factory creates reports
  // the same mode. A vineyard backend's scalar initialize and update ignore
  // ignore_infinite and keep +infinity arrivals in that basis (only empty
  // lifetimes leave it), which the worker relies on to compare bases.
  virtual bool is_vineyard() const noexcept = 0;
  // An empty mask means every cell has a nonempty lifetime. A zero entry always
  // excludes that cell, independently of the provider's legacy infinity policy.
  virtual void initialize(Topology_view topology, std::span<const double> arrivals, bool ignore_infinite,
                          std::span<const std::uint8_t> present = {}) = 0;
  virtual void update(std::span<const double> arrivals, bool ignore_infinite,
                      std::span<const std::uint8_t> present = {}) = 0;
  virtual void reduce(Topology_view topology, Prepared_order_view order) = 0;
  // Scalar-arrival query with +infinity inactive. A fixed active basis retains
  // incremental vineyard state; the owning worker starts changed lifecycles.
  virtual void reduce_values(Topology_view topology, std::span<const double> arrivals) = 0;
  virtual const std::vector<Cell_id>& current_order() const = 0;
  virtual const std::vector<Endpoint_pair>& pairs() = 0;
  virtual std::vector<Cell_id> representative_cycle(std::uint64_t bar_id, bool update) = 0;
  virtual std::vector<std::vector<Cell_id>> representative_cycles(
      bool update, std::optional<Chain_dimension> dimension = std::nullopt) = 0;
};

/**
 * @brief Creates the persistence backend of a query worker. A worker keeps its factory and calls it at construction and
 * at each fresh persistence lifecycle, never per incidence. The factory alone identifies the algorithm: the worker
 * stores no other selection and reads the vineyard mode from the backend it creates (see
 * @ref Persistence_backend::is_vineyard).
 *
 * GUDHI ships typed factories, each compiling exactly one backend variant:
 * `make_matrix_persistence_backend<Column, Form>` (gudhi/Multi_persistence/Persistence_backend_matrix.h),
 * `make_vineyard_persistence_backend<Column, Form>` (gudhi/Multi_persistence/Persistence_backend_vineyard.h) and
 * `make_cohomology_persistence_backend` (gudhi/Multi_persistence/Persistence_interface_cohomology.h). A downstream
 * provider (e.g. a graph backend) supplies the same function contract; there is no global registration, dynamic lookup
 * or plugin ABI. Selecting a factory from runtime choices is the caller's responsibility.
 */
using Backend_factory = std::unique_ptr<Persistence_backend> (*)();

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_H_

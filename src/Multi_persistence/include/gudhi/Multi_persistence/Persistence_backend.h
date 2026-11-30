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
 * @brief Interface and options for native persistence backends.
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

enum class Backend_kind { Matrix, Cohomology, Graph };
enum class Matrix_form { R, RU, Chain };
enum class Column_policy { UnorderedSet, Vector, IntrusiveSet };

struct Backend_options {
  Backend_kind kind = Backend_kind::Matrix;
  Matrix_form matrix = Matrix_form::RU;
  Column_policy column = Column_policy::UnorderedSet;
  bool vineyard = false;
};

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
 * @brief Creates the persistence backend of a query worker. A worker keeps its options and its factory together and
 * calls the factory at construction and at each fresh persistence lifecycle, never per incidence.
 *
 * GUDHI ships typed factories, each compiling exactly one backend variant and rejecting options that do not describe
 * it: `make_matrix_persistence_backend<Column, Form>` (gudhi/Multi_persistence/Persistence_backend_matrix.h),
 * `make_vineyard_persistence_backend<Column, Form>` (gudhi/Multi_persistence/Persistence_backend_vineyard.h) and
 * `make_cohomology_persistence_backend` (gudhi/Multi_persistence/Persistence_interface_cohomology.h). A downstream
 * provider (e.g. a graph backend) supplies the same function contract; there is no global registration, dynamic lookup
 * or plugin ABI. Selecting a factory from runtime options is the caller's responsibility.
 */
using Backend_factory = std::unique_ptr<Persistence_backend> (*)(const Backend_options&);

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_PERSISTENCE_BACKEND_H_

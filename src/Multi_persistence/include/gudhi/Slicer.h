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
 * @file Slicer.h
 * @author David Loiseaux
 * @brief Contains the @ref Gudhi::multi_persistence::Slicer class.
 */

#ifndef GUDHI_MP_SLICER_H_INCLUDED
#define GUDHI_MP_SLICER_H_INCLUDED

#include <initializer_list>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gudhi/Thread_safe_slicer.h>

namespace Gudhi::multi_persistence {
/**
 * @class Slicer Slicer.h gudhi/Slicer.h
 * @ingroup multi_persistence
 *
 * @brief Chain facade with one default native query worker, a @ref Thread_safe_slicer to which the slice and
 * persistence methods forward. Ordinary copies share the immutable chain and copy scalar arrivals, but start with
 * fresh persistence.
 *
 * Like its default worker, a slicer is stateful and cannot serve simultaneous queries: for parallel queries, give
 * each thread its own worker, from @ref fresh_worker or from `clone()`, which clones the default worker (see
 * @ref Thread_safe_slicer::clone). Such workers keep the current snapshot alive and are unaffected by later changes
 * of the slicer.
 *
 * `Slicer(complex)` and default construction use `make_matrix_persistence_backend<Column_policy::UnorderedSet,
 * Matrix_form::RU>` with the default @ref Backend_options. Other backends are selected with
 * `Slicer(complex, options, factory)`; see @ref Thread_safe_slicer for the typed factories and the migration from
 * the former `Slicer(complex, options)` form. The SCC and serialization entry points of a slicer are declared by
 * their owner headers gudhi/Multi_persistence/scc_io.h and gudhi/Multi_persistence/slicer_serialization.h, both
 * reexported by gudhi/slicer_helpers.h; @ref build_slicer_from_projective_cover_kernel is declared by
 * gudhi/Projective_cover_kernel.h.
 */
class Slicer {
 public:
  using value_type = double;
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  using Complex = Multi_parameter_filtered_complex;
  using Cycle = Thread_safe_slicer::Cycle;
  using Thread_safe = Thread_safe_slicer;
  template <typename Value = double>
  using Bar = Thread_safe::Bar<Value>;
  template <typename Value = double>
  using Barcode = Thread_safe::Barcode<Value>;
  template <typename Value = double>
  using Flat_barcode = Thread_safe::Flat_barcode<Value>;
  template <typename Value = double>
  using Multi_dimensional_barcode = Thread_safe::Multi_dimensional_barcode<Value>;
  template <typename Value = double>
  using Multi_dimensional_flat_barcode = Thread_safe::Multi_dimensional_flat_barcode<Value>;

  explicit Slicer(Complex complex = {});
  explicit Slicer(Complex complex, Backend_options options, Backend_factory factory);
  Slicer(const Slicer& other);
  Slicer(Slicer&& other) noexcept;
  Slicer& operator=(const Slicer& other);
  Slicer& operator=(Slicer&& other) noexcept;
  ~Slicer();
  void swap(Slicer& other) noexcept;
  Thread_safe clone() const { return worker_.clone(); }
  /**
   * @brief Returns a new worker with a copy of the current slice but uninitialized persistence, see
   * @ref Thread_safe_slicer::fresh.
   */
  Thread_safe fresh_worker() const { return worker_.fresh(); }
  Thread_safe& default_worker() noexcept { return worker_; }
  const Thread_safe& default_worker() const noexcept { return worker_; }

  const Complex& get_filtered_complex() const noexcept { return worker_.get_filtered_complex(); }
  std::size_t get_number_of_cycle_generators() const { return worker_.get_number_of_cycle_generators(); }
  std::size_t get_number_of_parameters() const { return worker_.get_number_of_parameters(); }
  Dimension get_max_dimension() const { return worker_.get_max_dimension(); }
  Dimension get_dimension(Index cell) const { return worker_.get_dimension(cell); }
  std::span<const Dimension> get_dimensions() const { return worker_.get_dimensions(); }
  std::span<const Index> get_boundary(Index cell) const { return worker_.get_boundary(cell); }
  Topology_view topology_view() const { return worker_.topology_view(); }
  Grade_view grade_view() const { return worker_.grade_view(); }
  const Backend_options& backend_options() const noexcept { return worker_.backend_options(); }
  Backend_factory backend_factory() const noexcept { return worker_.backend_factory(); }
  const std::vector<Index>& get_current_order() const { return worker_.get_current_order(); }
  const std::vector<double>& get_slice() const noexcept { return worker_.get_slice(); }
  std::vector<double>& get_slice() noexcept { return worker_.get_slice(); }
  const Persistence_backend& get_persistence_algorithm() const { return worker_.get_persistence_algorithm(); }
  Box<double> get_bounding_box() const { return worker_.get_bounding_box(); }
  bool persistence_computation_is_initialized() const noexcept {
    return worker_.persistence_computation_is_initialized();
  }
  template <class Array = std::initializer_list<double>>
  void set_slice(const Array& values) {
    worker_.set_slice(values);
  }
  template <class Line_like = std::initializer_list<double>>
  void push_to(const Line_like& line) {
    worker_.push_to(line);
  }
  void push_to(std::span<const double> base, std::span<const double> direction = {}) {
    worker_.push_to(base, direction);
  }
  void initialize_persistence_computation(bool ignore_infinite = false) {
    worker_.initialize_persistence_computation(ignore_infinite);
  }
  void update_persistence_computation(bool ignore_infinite = false) {
    worker_.update_persistence_computation(ignore_infinite);
  }
  template <bool by_dimension = true, typename Value = double, bool indices = false>
  auto get_barcode(int max_dimension = -1) {
    return worker_.get_barcode<by_dimension, Value, indices>(max_dimension);
  }
  template <bool by_dimension = false, typename Value = double, bool indices = false>
  auto get_flat_barcode(int max_dimension = -1) {
    return worker_.get_flat_barcode<by_dimension, Value, indices>(max_dimension);
  }
  std::vector<std::vector<Cycle>> get_representative_cycles(bool update = true) {
    return worker_.get_representative_cycles(update);
  }
  std::vector<Cycle> get_representative_cycles_in_dim(Dimension degree, bool update = true) {
    return worker_.get_representative_cycles_in_dim(degree, update);
  }
  Cycle get_most_persistent_cycle(Dimension degree = 1, bool update = true) {
    return worker_.get_most_persistent_cycle(degree, update);
  }
  std::vector<Cycle> get_n_most_persistent_cycles(Dimension degree = 1, Index count = 1, bool update = true) {
    return worker_.get_n_most_persistent_cycles(degree, count, update);
  }

  /**
   * @brief Replaces the chain by @p replacement, with a new default worker that keeps the backend options and factory
   * but neither the slice (reset to zeros) nor the persistence state. Replacement is transactional: if it throws, the
   * slicer is unchanged. The edit methods below go through it.
   *
   * Workers created before the call retain the old snapshot. Existing topology and grade views remain valid only
   * while some owner retains the corresponding storage (e.g., a worker on the old snapshot or the replacement when
   * it shares that storage).
   */
  void replace_complex(Complex replacement);
  Chain_edit_result prune_above_dimension(Dimension max_dimension);
  void coarsen_on_grid(const std::vector<std::vector<double>>& grid, bool coordinate = true);
  void coarsen_on_grid(std::span<const Numeric_axis_view> grid, bool coordinate = true);
  void make_filtration_non_decreasing();
  void normalize_filtration_values(const Box<double>& box = {});
  friend bool operator==(const Slicer& a, const Slicer& b) {
    return a.get_filtered_complex() == b.get_filtered_complex();
  }
  friend std::ostream& operator<<(std::ostream&, const Slicer&);

 private:
  Thread_safe worker_;
};

Slicer build_permuted_slicer(const Slicer& source, const std::vector<Cell_id>& new_to_old);
std::pair<Slicer, std::vector<Cell_id>> build_permuted_slicer(const Slicer& source);
Slicer build_slicer_coarsen_on_grid(const Slicer& source, const std::vector<std::vector<double>>& grid);
}  // namespace Gudhi::multi_persistence

#if GUDHI_MULTI_PERSISTENCE_DEFINITIONS
#include <gudhi/Multi_persistence/query_worker_impl.h>
#endif

#endif  // GUDHI_MP_SLICER_H_INCLUDED

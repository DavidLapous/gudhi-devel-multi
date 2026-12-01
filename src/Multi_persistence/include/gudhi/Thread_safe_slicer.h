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
 * @file Thread_safe_slicer.h
 * @author David Loiseaux
 * @brief Contains the @ref Gudhi::multi_persistence::Thread_safe_slicer class.
 */

#ifndef GUDHI_MP_THREAD_SAFE_SLICER_H_INCLUDED
#define GUDHI_MP_THREAD_SAFE_SLICER_H_INCLUDED

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_persistence/Box.h>
#include <gudhi/Multi_persistence/Line.h>
#include <gudhi/Multi_persistence/Persistence_backend.h>
#include <gudhi/persistence_interval.h>

namespace Gudhi::multi_persistence {
class Slicer;

struct Persistence_pairs {
  std::vector<Cell_id> birth_cell_ids;
  std::vector<Cell_id> death_cell_ids;
  std::vector<std::uint8_t> essential_death_mask;
  std::vector<Chain_dimension> homological_degrees;
  std::vector<std::uint64_t> bar_ids;
};

/**
 * @class Thread_safe_slicer Thread_safe_slicer.h gudhi/Thread_safe_slicer.h
 * @ingroup multi_persistence
 *
 * @brief Native query worker computing the persistence of 1-parameter slices of a packed chain complex.
 *
 * The worker retains an immutable @ref Multi_parameter_filtered_complex snapshot and owns its current slice and
 * persistence state. Copies share the snapshot and clone the query state; see @ref clone and @ref fresh. A moved-from
 * worker keeps an empty snapshot, without cells or parameters, and no persistence state.
 *
 * Use one worker per concurrent query. The bundled backends keep mutable query state private to each worker;
 * custom backends must do the same. Serialize queries on the same worker, including barcode and cycle calls.
 *
 * A worker constructed from a complex alone (or default constructed) uses
 * `make_matrix_persistence_backend<Gudhi::persistence_matrix::Column_types::UNORDERED_SET, Matrix_form::RU>`: an RU
 * matrix with unordered-set columns and no vineyard updates, the only backend such a program compiles. Any other
 * backend is selected explicitly with `Thread_safe_slicer(complex, factory)`, where the factory is a typed factory
 * (`make_matrix_persistence_backend<Column, Form>`, `make_vineyard_persistence_backend<Column, Form>` or
 * `make_cohomology_persistence_backend`) or a downstream provider. The factory is the worker's only backend
 * selection: @ref is_vineyard reports the mode of the backends it creates, and copies, fresh workers and rebuilt
 * slicers keep the same factory.
 */
class Thread_safe_slicer {
 public:
  using value_type = double;
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  using Complex = Multi_parameter_filtered_complex;
  using Cycle = std::vector<Cell_id>;
  using Thread_safe = Thread_safe_slicer;
  template <typename Value = double>
  using Bar = Gudhi::persistence_matrix::Persistence_interval<Dimension, Value>;
  template <typename Value = double>
  using Barcode = std::vector<Bar<Value>>;
  template <typename Value = double>
  using Flat_barcode = std::vector<std::array<Value, 2>>;
  template <typename Value = double>
  using Multi_dimensional_barcode = std::vector<Barcode<Value>>;
  template <typename Value = double>
  using Multi_dimensional_flat_barcode = std::vector<Flat_barcode<Value>>;

  explicit Thread_safe_slicer(Complex complex = {});
  explicit Thread_safe_slicer(Complex complex, Backend_factory factory);
  explicit Thread_safe_slicer(const Slicer& source);
  Thread_safe_slicer(const Thread_safe_slicer& other);
  Thread_safe_slicer(Thread_safe_slicer&& other) noexcept;
  Thread_safe_slicer& operator=(const Thread_safe_slicer& other);
  Thread_safe_slicer& operator=(Thread_safe_slicer&& other) noexcept;
  ~Thread_safe_slicer();
  void swap(Thread_safe_slicer& other) noexcept;
  /**
   * @brief Returns a copy of this worker: same snapshot, copies of the current slice and of the persistence state,
   * which the copy then updates independently.
   */
  Thread_safe_slicer clone() const;
  /**
   * @brief Returns a worker on the same snapshot, with a copy of the current slice and the same factory, but with a
   * newly created backend, so its persistence computation is not initialized. Use it instead of @ref clone when the
   * persistence state of this worker is not needed, e.g., to give each thread its own worker.
   */
  Thread_safe_slicer fresh() const;

  const Complex& get_filtered_complex() const noexcept { return complex_; }
  const Complex& filtration() const noexcept { return complex_; }
  std::size_t get_number_of_cycle_generators() const { return complex_.num_cells(); }
  std::size_t get_number_of_parameters() const { return complex_.num_parameters(); }
  Dimension get_max_dimension() const { return complex_.get_max_dimension(); }
  std::span<const Dimension> get_dimensions() const { return complex_.get_dimensions(); }
  Dimension get_dimension(Index cell) const;
  std::span<const Index> get_boundary(Index cell) const { return complex_.topology_view().boundary(cell); }
  Grade_view grade_view() const { return complex_.grade_view(); }
  Topology_view topology_view() const { return complex_.topology_view(); }
  Backend_factory backend_factory() const noexcept { return factory_; }
  const Persistence_backend& get_persistence_algorithm() const;
  const std::vector<Index>& get_current_order() const;
  const std::vector<double>& get_slice() const noexcept { return slice_; }
  std::vector<double>& get_slice() noexcept { return slice_; }
  Box<double> get_bounding_box() const;
  bool persistence_computation_is_initialized() const noexcept;
  /**
   * @brief Whether the backends created by this worker's factory keep barcode slots across updates, as reported by
   * @ref Persistence_backend::is_vineyard when the worker was constructed.
   */
  bool is_vineyard() const noexcept { return vineyard_; }

  void set_slice(std::span<const double> values);
  template <class Array = std::initializer_list<double>>
  void set_slice(const Array& values) {
    if (values.size() != slice_.size()) throw std::invalid_argument("Slice size must equal the stored cell count.");
    std::copy(values.begin(), values.end(), slice_.begin());
  }
  void push_to(std::span<const double> base, std::span<const double> direction = {});
  template <class U>
  void push_to(const Line<U>& line) {
    if constexpr (std::is_same_v<U, double>) {
      push_to(std::span<const double>(line.base_point()), std::span<const double>(line.direction()));
    } else {
      // The projection uses double. Require wide integer coordinates to be in its consecutive-integer range.
      if constexpr (std::is_integral_v<U> && std::numeric_limits<U>::digits > std::numeric_limits<double>::digits) {
        constexpr auto limit = std::int64_t{1} << std::numeric_limits<double>::digits;
        const auto outside = [](U value) { return std::cmp_less(value, -limit) || std::cmp_greater(value, limit); };
        const auto& base_point = line.base_point();
        const auto& slope = line.direction();
        if (std::any_of(base_point.begin(), base_point.end(), outside) ||
            std::any_of(slope.begin(), slope.end(), outside))
          throw std::out_of_range("Integer line coordinates exceed the consecutive-integer range of double.");
      }
      const std::vector<double> base(line.base_point().begin(), line.base_point().end());
      const std::vector<double> direction(line.direction().begin(), line.direction().end());
      push_to(base, direction);
    }
  }
  template <class Array = std::initializer_list<double>>
  void push_to(const Array& base) {
    push_to(Line<typename Array::value_type>(base));
  }

  void initialize_persistence_computation(bool ignore_infinite = false);
  void update_persistence_computation(bool ignore_infinite = false);
  Persistence_pairs reduce(std::span<const Cell_id> order, std::span<const Slice_rank> groups);
  Persistence_pairs reduce_values(std::span<const double> arrivals);
  Persistence_pairs pairs();
  std::vector<Cycle> representative_cycles(bool update = true, std::optional<Dimension> degree = std::nullopt);
  Cycle representative_cycle(std::uint64_t bar_id, bool update = true);
  std::vector<std::vector<Cycle>> get_representative_cycles(bool update = true);
  std::vector<Cycle> get_representative_cycles_in_dim(Dimension degree, bool update = true);
  Cycle get_most_persistent_cycle(Dimension degree = 1, bool update = true);
  std::vector<Cycle> get_n_most_persistent_cycles(Dimension degree = 1, Index count = 1, bool update = true);

  template <bool by_dimension = true, typename Value = double, bool indices = false>
  auto get_barcode(int max_dimension = -1) {
    if (max_dimension < 0) max_dimension = get_max_dimension();
    const auto& endpoints = endpoint_pairs();
    if constexpr (by_dimension) {
      Multi_dimensional_barcode<Value> output(max_dimension < 0 ? 0 : static_cast<std::size_t>(max_dimension) + 1);
      for (const auto& pair : endpoints) {
        if (pair.dimension > max_dimension) continue;
        if (pair.dimension < 0) throw std::invalid_argument("Dimension-grouped barcodes require nonnegative degrees.");
        const auto [birth, death] = interval_values<Value, indices>(pair);
        output[pair.dimension].emplace_back(birth, death, pair.dimension);
      }
      return output;
    } else {
      Barcode<Value> output;
      output.reserve(endpoints.size());
      for (const auto& pair : endpoints) {
        if (pair.dimension > max_dimension) continue;
        const auto [birth, death] = interval_values<Value, indices>(pair);
        output.emplace_back(birth, death, pair.dimension);
      }
      return output;
    }
  }
  template <bool by_dimension = false, typename Value = double, bool indices = false>
  auto get_flat_barcode(int max_dimension = -1) {
    if (max_dimension < 0) max_dimension = get_max_dimension();
    const auto& endpoints = endpoint_pairs();
    if constexpr (by_dimension) {
      Multi_dimensional_flat_barcode<Value> output(max_dimension < 0 ? 0 : static_cast<std::size_t>(max_dimension) + 1);
      for (const auto& pair : endpoints) {
        if (pair.dimension > max_dimension) continue;
        if (pair.dimension < 0) throw std::invalid_argument("Dimension-grouped barcodes require nonnegative degrees.");
        const auto [birth, death] = interval_values<Value, indices>(pair);
        output[pair.dimension].push_back({birth, death});
      }
      return output;
    } else {
      Flat_barcode<Value> output;
      output.reserve(endpoints.size());
      for (const auto& pair : endpoints) {
        if (pair.dimension > max_dimension) continue;
        const auto [birth, death] = interval_values<Value, indices>(pair);
        output.push_back({birth, death});
      }
      return output;
    }
  }

 private:
  Thread_safe_slicer(Complex complex, const std::vector<double>& slice, Backend_factory factory);
  const std::vector<Endpoint_pair>& endpoint_pairs();
  bool same_active_basis(bool ignore_infinite) const;
  void record_active_basis();
  // A new backend from factory_, checked to keep the worker's vineyard mode.
  std::unique_ptr<Persistence_backend> fresh_backend() const;
  void require_initialized() const;
  template <typename Value>
  static Value numeric_value(double value) {
    if constexpr (std::numeric_limits<Value>::has_infinity) {
      return static_cast<Value>(value);
    } else {
      if (value == std::numeric_limits<double>::infinity()) return std::numeric_limits<Value>::max();
      if (value == -std::numeric_limits<double>::infinity()) return std::numeric_limits<Value>::lowest();
      const double upper = std::ldexp(1.0, std::numeric_limits<Value>::digits);
      const double lower = std::numeric_limits<Value>::is_signed ? -upper : 0.0;
      if (!std::isfinite(value) || value < lower || value >= upper)
        throw std::overflow_error("Barcode value is outside the requested scalar range.");
      return static_cast<Value>(value);
    }
  }
  template <typename Value, bool indices>
  std::pair<Value, Value> interval_values(const Endpoint_pair& pair) const {
    if constexpr (indices) {
      return {static_cast<Value>(pair.birth), pair.essential ? static_cast<Value>(-1) : static_cast<Value>(pair.death)};
    } else {
      constexpr Value infinity = std::numeric_limits<Value>::has_infinity ? std::numeric_limits<Value>::infinity()
                                                                          : std::numeric_limits<Value>::max();
      Value birth = numeric_value<Value>(slice_.at(pair.birth));
      Value death = pair.essential ? infinity : numeric_value<Value>(slice_.at(pair.death));
      if (!(birth <= death)) birth = death = infinity;
      return {birth, death};
    }
  }
  // Owner precedes the backend so teardown cannot observe expired topology spans.
  Complex complex_;
  Backend_factory factory_;
  // Mode of every backend created by factory_, read from the first one; record_active_basis reads it per cell.
  bool vineyard_;
  std::vector<double> slice_;
  std::vector<std::uint8_t> active_basis_;
  std::unique_ptr<Persistence_backend> persistence_;
  // The immutable empty snapshot a move leaves behind, reached when this worker (or its source) was constructed.
  const Complex* empty_;
};
}  // namespace Gudhi::multi_persistence

// The worker and the slicer facade share one implementation owner, reached from either header.
#include <gudhi/Slicer.h>

#endif  // GUDHI_MP_THREAD_SAFE_SLICER_H_INCLUDED

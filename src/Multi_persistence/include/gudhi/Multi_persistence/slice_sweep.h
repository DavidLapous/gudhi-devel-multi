/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux, Hannah Schreiber
 *
 *    Copyright (C) 2023 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file slice_sweep.h
 * @author David Loiseaux, Hannah Schreiber
 * @brief Tools shared by the invariants which are computed by restricting the module to a family of one parameter
 * slices of the grid (Hilbert function: lines, rank invariant: slice paths) and by summing the atoms of the
 * resulting signed measure (@ref Gudhi::multi_persistence::detail::Slice_sweep,
 * @ref Gudhi::multi_persistence::detail::Packed_sparse_accumulator, ...).
 */

#ifndef GUDHI_MP_SLICE_SWEEP_H_
#define GUDHI_MP_SLICE_SWEEP_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef GUDHI_USE_TBB
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#endif

#include <gudhi/Debug_utils.h>
#include <gudhi/Multi_persistence/tensor_helpers.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Slicer.h>
#include <gudhi/slicer_helpers.h>

namespace Gudhi {
namespace multi_persistence {

namespace detail {

#ifdef GUDHI_USE_TBB
template <class T>
using Thread_local_storage = tbb::enumerable_thread_specific<T>;
#else
/**
 * @private
 * @brief Stand-in for tbb::enumerable_thread_specific when TBB is not used: a single value for the single thread.
 */
template <class T>
class Thread_local_storage {
 public:
  explicit Thread_local_storage(const T &exemplar) : value_(exemplar) {}

  T &local() { return value_; }

  T *begin() { return &value_; }

  T *end() { return &value_ + 1; }

  const T *begin() const { return &value_; }

  const T *end() const { return &value_ + 1; }

 private:
  T value_;
};
#endif

/**
 * @private
 * @brief Calls @p fn with a std::integral_constant<std::size_t, N> for the value of N (2, 3 or 4) which is equal
 * to @p numberOfParameters, and returns what it returns. It lets the callers use the number of parameters as a
 * compile time constant. Throws std::runtime_error(@p errorMessage) for any other value.
 */
template <typename Fn>
inline decltype(auto) _dispatch_on_number_of_parameters(std::size_t numberOfParameters, const char *errorMessage,
                                                        Fn &&fn) {
  switch (numberOfParameters) {
    case 2:
      return fn(std::integral_constant<std::size_t, 2>{});
    case 3:
      return fn(std::integral_constant<std::size_t, 3>{});
    case 4:
      return fn(std::integral_constant<std::size_t, 4>{});
    default:
      throw std::runtime_error(errorMessage);
  }
}

/**
 * @private
 * @brief Calls @p function with the grades of @p source materialized once as explicit (multi-critical, flat) corners.
 * The values are shared read-only by all the workers of a query. Indexed grades keep their code-space meaning
 * (Int64 scalar, -1 / -2 becoming the minus / plus infinity sentinels); no physical grid is inferred.
 */
template <class Function>
decltype(auto) with_query_filtrations(const Multi_parameter_filtered_complex &source, Function &&function) {
  auto invoke = [&]<class Scalar>() -> decltype(auto) {
    using Filtration =
        multi_filtration::Multi_parameter_filtration_value<multi_filtration::Flat_array_filtration<Scalar>, false,
                                                           false>;
    const auto values = physical_filtration_values<Filtration>(source);
    return std::forward<Function>(function)(values);
  };
  const auto grades = source.grade_view();
  const auto scalar = grades.encoding == Grade_encoding::Indexed ? Grade_scalar::Int64 : grades.scalar;
  switch (scalar) {
    case Grade_scalar::Int32:
      return invoke.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return invoke.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return invoke.template operator()<float>();
    case Grade_scalar::Float64:
      return invoke.template operator()<double>();
  }
  throw std::invalid_argument("Unsupported query grade scalar.");
}

/**
 * @private
 * @brief Converts a query value to the arrival time of the numerical worker (a double), mapping the scalar infinity
 * sentinels to +/- infinity. Throws if a 64-bit integer cannot be represented exactly.
 */
template <class Scalar>
double query_arrival(Scalar value) {
  constexpr auto positive = multi_filtration::detail::MF_T_inf<Scalar>;
  constexpr auto negative = multi_filtration::detail::MF_T_m_inf<Scalar>;
  if (value == positive) return std::numeric_limits<double>::infinity();
  if (value == negative) return -std::numeric_limits<double>::infinity();
  if constexpr (std::is_same_v<Scalar, std::int64_t>) {
    const auto magnitude =
        value < 0 ? std::uint64_t(0) - static_cast<std::uint64_t>(value) : static_cast<std::uint64_t>(value);
    const auto bits = std::bit_width(magnitude);
    if (bits > 53 && (magnitude & ((std::uint64_t(1) << (bits - 53)) - 1)))
      throw std::overflow_error("Query arrival cannot be represented exactly by the numerical worker.");
  }
  return static_cast<double>(value);
}

/**
 * @private
 * @brief Calls @p emit(slot, birth, death) for every bar of @p worker whose dimension is the degree of the slot
 * (negative degrees are skipped). Bars are read in the query scalar, so integer coordinates compare exactly.
 */
template <class Scalar, class Indices, class Emit>
void for_each_query_bar(Thread_safe_slicer &worker, const Indices &degrees, Emit &&emit) {
  const auto bars = worker.template get_barcode<false, Scalar>();
  for (std::size_t slot = 0; slot < degrees.size(); ++slot) {
    if (degrees[slot] < 0) continue;
    for (const auto &bar : bars)
      if (std::cmp_equal(bar.dim, degrees[slot])) emit(slot, bar.birth, bar.death);
  }
}

/**
 * @private
 * @brief Private persistence state of one sweep thread: its own worker on the shared immutable chain, and the
 * shared query values.
 */
template <class Values>
struct Path_worker {
  Thread_safe_slicer worker;
  const Values *values;
};

/**
 * @private
 * @brief Holds what stays constant during the computation of an invariant which is obtained by restricting the
 * module to a family of one parameter slices ("paths") of the grid: the slicer, the family of paths, the degrees and
 * the options. It enumerates the paths, and the bars of the barcode of each path.
 *
 * @tparam Family Describes the paths, it has to provide:
 *  - `using Path = ...;` a value type which identifies one path.
 *  - `std::size_t path_count() const;` the number of paths.
 *  - `Path path_from_index(std::size_t index) const;` the path number @p index.
 *  - `void next_path(Path &path) const;` turns the path number i into the path number i + 1. Has to be consistent
 *    with @c path_from_index. Is never called on the last path.
 *  - `template <class Filtration_value> typename Filtration_value::value_type slice_value(const Filtration_value &,
 *    const Path &) const;` the filtration value of a simplex restricted to the path, `Filtration_value::T_inf` if it
 *    never appears on it.
 *
 * The object does not own the slicer or the degrees, they have to outlive it. The slicer is never modified: every
 * sweep (serial, vineyard or parallel) computes persistence with private workers on the shared immutable chain.
 */
template <class Slicer, class Family, typename U>
class Slice_sweep {
 public:
  using Path = typename Family::Path;

  Slice_sweep(const Slicer &slicer, Family family, const std::vector<U> &degrees, bool ignoreInf, int n_jobs)
      : slicer_(&slicer), family_(std::move(family)), degrees_(&degrees), ignoreInf_(ignoreInf), nJobs_(n_jobs) {}

  // The degrees are only referenced: refuse temporaries.
  Slice_sweep(const Slicer &, Family, std::vector<U> &&, bool, int) = delete;

  [[nodiscard]] const Family &family() const { return family_; }

  [[nodiscard]] std::size_t degree_count() const { return degrees_->size(); }

  /**
   * @brief Calls @p on_path(pathWorker, path) for every path of the family. The worker given to the callback is the
   * one to use to compute the barcode of that path (see @ref for_each_bar).
   *
   * With TBB, ordinary persistence uses one worker per thread. Vineyard persistence uses one fresh worker per
   * contiguous block and visits its paths in order. With n_jobs == 1 or without TBB, all paths use one worker.
   * Therefore, @p on_path has to be thread safe.
   */
  template <typename OnPath>
  void for_each_path(OnPath &&on_path) const {
    const std::size_t nbPaths = family_.path_count();
    if (nbPaths == 0) return;

    with_query_filtrations(slicer_->get_filtered_complex(), [&](const auto &values) {
      using Worker = Path_worker<std::remove_cvref_t<decltype(values)>>;

      // Visits the paths [begin, end).
      auto visit = [&](Worker &pathWorker, std::size_t begin, std::size_t end) {
        Path path = family_.path_from_index(begin);
        for (std::size_t index = begin; index != end;) {
          on_path(pathWorker, path);
          if (++index != end) family_.next_path(path);
        }
      };

#ifdef GUDHI_USE_TBB
      if (slicer_->is_vineyard() && nJobs_ != 1 && nbPaths > 1) {
        tbb::task_arena arena(nJobs_ > 0 ? nJobs_ : tbb::task_arena::automatic);
        arena.execute([&] {
          const auto blocks = std::min(nbPaths, static_cast<std::size_t>(arena.max_concurrency()));
          tbb::parallel_for(std::size_t{0}, blocks, [&](std::size_t block) {
            const auto begin = block * (nbPaths / blocks) + std::min(block, nbPaths % blocks);
            const auto end = begin + nbPaths / blocks + (block < nbPaths % blocks);
            Worker pathWorker{slicer_->fresh_worker(), &values};
            visit(pathWorker, begin, end);
          });
        });
        return;
      }
      if (!slicer_->is_vineyard() && nJobs_ != 1) {
        tbb::enumerable_thread_specific<Worker> threadWorkers([&] { return Worker{slicer_->fresh_worker(), &values}; });

        // limits the number of threads (n_jobs <= 0: as many as possible)
        tbb::task_arena arena(nJobs_ > 0 ? nJobs_ : tbb::task_arena::automatic);
        arena.execute([&] {
          tbb::parallel_for(tbb::blocked_range<std::size_t>(0, nbPaths),
                            [&](const tbb::blocked_range<std::size_t> &range) {
                              visit(threadWorkers.local(), range.begin(), range.end());
                            });
        });
        return;
      }
#endif

      Worker pathWorker{slicer_->fresh_worker(), &values};
      visit(pathWorker, 0, nbPaths);
    });
  }

  /**
   * @brief Computes the barcode of @p path with @p pathWorker and calls @p on_bar(degreeIndex, birth, death) for
   * every bar of the requested degrees. @p birth and @p death are the raw values of the worker, in the query scalar:
   * they are positions along the path, but can be negative, larger than the path, or infinite; it is up to the
   * caller to clip them. @p degreeIndex is the index of the degree in the degrees.
   */
  template <class PathWorker, typename OnBar>
  void for_each_bar(PathWorker &pathWorker, const Path &path, OnBar &&on_bar) const {
    using Scalar = typename std::remove_cvref_t<decltype((*pathWorker.values)[0])>::value_type;
    auto &worker = pathWorker.worker;
    auto &slice = worker.get_slice();
    const auto &filtrationValues = *pathWorker.values;

    for (std::size_t k = 0; k < filtrationValues.size(); ++k) {
      slice[k] = query_arrival(family_.slice_value(filtrationValues[k], path));
    }

    if (!worker.persistence_computation_is_initialized()) {
      worker.initialize_persistence_computation(ignoreInf_);
    } else {
      worker.update_persistence_computation(ignoreInf_);
    }

    for_each_query_bar<Scalar>(worker, *degrees_, std::forward<OnBar>(on_bar));
  }

 private:
  const Slicer *slicer_;
  Family family_;
  const std::vector<U> *degrees_;
  bool ignoreInf_;
  int nJobs_;
};

/**
 * @private
 * @brief Sums signed weights of the atoms of a measure on a space with K coordinates (the first one being the
 * degree). Atoms are stored in a hash map under a 64-bit key, which packs the coordinates in mixed radix. Atoms
 * whose weights cancel out are removed.
 */
template <std::size_t K, typename T, typename I>
class Packed_sparse_accumulator {
 public:
  using Key = std::uint64_t;
  using Coordinate = std::array<I, K>;
  using Entry = std::pair<Key, T>;

  explicit Packed_sparse_accumulator(const Coordinate &key_shape) : keyShape_(key_shape) { validate_key_shape(); }

  [[nodiscard]] std::size_t size() const { return weights_.size(); }

  void add(const Coordinate &coordinates, const T weight) { add_key(pack(coordinates), weight); }

  void add_key(const Key key, const T weight) {
    if (weight == T{0}) return;
    auto [it, inserted] = weights_.emplace(key, weight);
    if (inserted) return;
    it->second += weight;
    if (it->second == T{0}) weights_.erase(it);
  }

  void append_entries_to(std::vector<Entry> &out) const {
    for (const auto &[key, weight] : weights_) out.emplace_back(key, weight);
  }

  [[nodiscard]] static Coordinate unpack(Key key, const Coordinate &keyShape) {
    Coordinate coordinates{};
    for (std::size_t axis = K; axis-- > 0;) {
      const auto extent = static_cast<Key>(keyShape[axis]);
      coordinates[axis] = static_cast<I>(key % extent);
      key /= extent;
    }
    return coordinates;
  }

 private:
  void validate_key_shape() const {
    Key capacity = 1;
    constexpr Key max_key = std::numeric_limits<Key>::max();
    for (const auto extent_value : keyShape_) {
      if (extent_value <= I{0}) {
        throw std::runtime_error("Internal error: invalid sparse key shape.");
      }
      const auto extent = static_cast<Key>(extent_value);
      if (capacity > max_key / extent) {
        throw std::runtime_error("Sparse key space exceeds 64-bit capacity.");
      }
      capacity *= extent;
    }
  }

  [[nodiscard]] Key pack(const Coordinate &coordinates) const {
    Key key = 0;
    for (std::size_t axis = 0; axis < K; ++axis) {
      const auto extent = static_cast<Key>(keyShape_[axis]);
      const auto coordinate = static_cast<Key>(coordinates[axis]);
      GUDHI_CHECK(coordinate < extent, std::invalid_argument("Internal error: invalid sparse coordinate."));
      key = key * extent + coordinate;
    }
    return key;
  }

  Coordinate keyShape_{};
  std::unordered_map<Key, T> weights_;
};

/**
 * @private
 * @brief Merges the accumulators of all the threads into a signed measure, sorted by coordinates.
 */
template <std::size_t K, typename T, typename I>
inline Signed_measure<I, T> _merge_sparse_accumulators(
    const Thread_local_storage<Packed_sparse_accumulator<K, T, I>> &threadAccumulators,
    const std::array<I, K> &keyShape) {
  using Accumulator = Packed_sparse_accumulator<K, T, I>;

  std::size_t total = 0;
  for (const auto &local : threadAccumulators) total += local.size();

  std::vector<typename Accumulator::Entry> entries;
  entries.reserve(total);
  for (const auto &local : threadAccumulators) local.append_entries_to(entries);
  std::sort(entries.begin(), entries.end(),
            [](const auto &left, const auto &right) { return left.first < right.first; });

  Signed_measure<I, T> sm;
  sm.numberOfParameters = K;
  // TODO: would be better to not over-reserve as this will survive for a long time
  sm.coordinates.reserve(entries.size() * K);
  sm.values.reserve(entries.size());

  // The same key can come from several threads: combine them, and drop the atoms which cancel out.
  for (std::size_t i = 0; i < entries.size();) {
    const auto key = entries[i].first;
    T weight = 0;
    do {
      weight += entries[i].second;
      ++i;
    } while (i < entries.size() && entries[i].first == key);
    if (weight != 0) {
      const auto coordinate = Accumulator::unpack(key, keyShape);
      sm.coordinates.insert(sm.coordinates.end(), coordinate.begin(), coordinate.end());
      sm.values.push_back(weight);
    }
  }
  return sm;
}

/**
 * @private
 * @brief For each of K axes, one or two alternatives (a coordinate and a weight), the second one being optional.
 * Every axis has to get a primary alternative before it is used.
 */
template <std::size_t K, typename T, typename I>
struct Atom_options {
  std::array<std::array<I, 2>, K> coordinate{};
  std::array<std::array<T, 2>, K> weight{};
  std::array<std::size_t, K> count{};

  void set_primary(std::size_t axis, I coord, T w) {
    coordinate[axis][0] = coord;
    weight[axis][0] = w;
    count[axis] = 1;
  }

  void set_secondary(std::size_t axis, I coord, T w) {
    coordinate[axis][1] = coord;
    weight[axis][1] = w;
    count[axis] = 2;
  }
};

/**
 * @private
 * @brief Adds to @p acc the atoms (@p degreeIndex, c_0, ..., c_{K-1}) for every combination of one alternative per
 * axis of @p options for which @p accept(atom) is true. The weight of an atom is the product of the weights of the
 * chosen alternatives.
 *
 * A signed measure obtained by a Möbius inversion is a product over the axes of "a point and its neighbour with
 * the opposite sign": this is the sum of such a product.
 */
template <std::size_t K, typename T, typename I, class Accumulator, typename Accept>
inline void _emit_atom_product(Accumulator &acc, std::size_t degreeIndex, const Atom_options<K, T, I> &options,
                               Accept &&accept) {
  std::array<I, 1 + K> atom{};
  atom[0] = static_cast<I>(degreeIndex);
  std::array<std::size_t, K> choice{};  // mixed radix counter over the alternatives

  std::size_t axis = 0;
  while (axis < K) {
    T weight = 1;
    for (std::size_t ax = 0; ax < K; ++ax) {
      atom[1 + ax] = options.coordinate[ax][choice[ax]];
      weight = static_cast<T>(weight * options.weight[ax][choice[ax]]);
    }
    if (accept(atom)) acc.add(atom, weight);

    axis = 0;
    while (axis < K && ++choice[axis] == options.count[axis]) choice[axis++] = 0;
  }
}

}  // namespace detail

}  // namespace multi_persistence
}  // namespace Gudhi

#endif  // GUDHI_MP_SLICE_SWEEP_H_

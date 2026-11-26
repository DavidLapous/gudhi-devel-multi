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
 * @file slicer_helpers.h
 * @author David Loiseaux, Hannah Schreiber
 * @brief Contains the helper methods: @ref Gudhi::multi_persistence::build_complex_from_scc_file,
 * @ref Gudhi::multi_persistence::write_complex_to_scc_file,
 * @ref Gudhi::multi_persistence::build_complex_from_bitmap,
 * @ref Gudhi::multi_persistence::build_complex_from_simplex_tree,
 * @ref Gudhi::multi_persistence::build_slicer_from_scc_file,
 * @ref Gudhi::multi_persistence::build_slicer_from_bitmap,
 * @ref Gudhi::multi_persistence::build_slicer_from_simplex_tree.
 * @ref Gudhi::multi_persistence::persistence_on_slices.
 */

#ifndef GUDHI_MP_SLICER_HELPERS_H_
#define GUDHI_MP_SLICER_HELPERS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef GUDHI_USE_TBB
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#endif

#include <gudhi/Slicer.h>
#include <gudhi/Simplex_tree.h>
#include <gudhi/Multi_persistence/utils.h>
#include <gudhi/Multi_persistence/complex_helpers.h>  // vertex reconstruction moved here in #69
#include <gudhi/Multi_filtration/multi_filtration_utils.h>

namespace Gudhi::multi_filtration {
template <class StoragePolicy, bool Co, bool Ensure1Criticality>
class Multi_parameter_filtration_value;
template <class T>
class Flat_array_filtration;
template <class T>
class Nested_array_filtration;
template <class T>
class Degree_bifiltration;
}  // namespace Gudhi::multi_filtration
namespace Gudhi::multi_persistence {
namespace detail {
template <class T>
constexpr Grade_scalar grade_scalar() {
  if constexpr (std::is_same_v<T, std::int32_t>)
    return Grade_scalar::Int32;
  else if constexpr (std::is_same_v<T, std::int64_t>)
    return Grade_scalar::Int64;
  else if constexpr (std::is_same_v<T, float>)
    return Grade_scalar::Float32;
  else {
    static_assert(std::is_same_v<T, double>, "Unsupported grade scalar.");
    return Grade_scalar::Float64;
  }
}
template <class To, class From>
To convert_grade(From value);

#define GUDHI_DECLARE_GRADE_CONVERSIONS(To)                         \
  extern template To convert_grade<To, std::int32_t>(std::int32_t); \
  extern template To convert_grade<To, std::int64_t>(std::int64_t); \
  extern template To convert_grade<To, float>(float);               \
  extern template To convert_grade<To, double>(double);

GUDHI_DECLARE_GRADE_CONVERSIONS(std::int32_t)
GUDHI_DECLARE_GRADE_CONVERSIONS(std::int64_t)
GUDHI_DECLARE_GRADE_CONVERSIONS(float)
GUDHI_DECLARE_GRADE_CONVERSIONS(double)
#undef GUDHI_DECLARE_GRADE_CONVERSIONS
}  // namespace detail

// Adapters materialize numeric values only at interchange boundaries; the chain itself
// is the single immutable packed owner, never a filtration/backend template product.
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(std::span<const std::vector<Cell_id>> boundaries,
                                                                std::span<const Chain_dimension> dimensions,
                                                                const std::vector<Fil>& values);
template <class Fil>
Multi_parameter_filtered_complex complex_from_filtration_values(Topology_view topology, const std::vector<Fil>& values);
template <class Fil>
std::vector<Fil> physical_filtration_values(const Multi_parameter_filtered_complex& source);

// These interchange kernels have one instantiation owner in slicer_helpers.cpp.
#define GUDHI_DECLARE_FILTRATION_CONVERSIONS(Scalar, Storage, OneCritical)                                           \
  extern template Multi_parameter_filtered_complex complex_from_filtration_values(                                   \
      std::span<const std::vector<Cell_id>>, std::span<const Chain_dimension>,                                       \
      const std::vector<multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, \
                                                                           OneCritical>>&);                          \
  extern template Multi_parameter_filtered_complex complex_from_filtration_values(                                   \
      Topology_view,                                                                                                 \
      const std::vector<multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, \
                                                                           OneCritical>>&);                          \
  extern template std::vector<                                                                                       \
      multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, OneCritical>>     \
  physical_filtration_values<                                                                                        \
      multi_filtration::Multi_parameter_filtration_value<multi_filtration::Storage<Scalar>, false, OneCritical>>(    \
      const Multi_parameter_filtered_complex&);

#define GUDHI_DECLARE_SCALAR_FILTRATION_CONVERSIONS(Scalar)                    \
  GUDHI_DECLARE_FILTRATION_CONVERSIONS(Scalar, Flat_array_filtration, true)    \
  GUDHI_DECLARE_FILTRATION_CONVERSIONS(Scalar, Flat_array_filtration, false)   \
  GUDHI_DECLARE_FILTRATION_CONVERSIONS(Scalar, Nested_array_filtration, false) \
  GUDHI_DECLARE_FILTRATION_CONVERSIONS(Scalar, Degree_bifiltration, false)

GUDHI_DECLARE_SCALAR_FILTRATION_CONVERSIONS(std::int32_t)
GUDHI_DECLARE_SCALAR_FILTRATION_CONVERSIONS(std::int64_t)
GUDHI_DECLARE_SCALAR_FILTRATION_CONVERSIONS(float)
GUDHI_DECLARE_SCALAR_FILTRATION_CONVERSIONS(double)
#undef GUDHI_DECLARE_SCALAR_FILTRATION_CONVERSIONS
#undef GUDHI_DECLARE_FILTRATION_CONVERSIONS
inline Multi_parameter_filtered_complex build_permuted_complex(const Multi_parameter_filtered_complex& source,
                                                               const std::vector<Cell_id>& order) {
  return source.permute(order).complex;
}
inline std::pair<Multi_parameter_filtered_complex, std::vector<Cell_id>> build_permuted_complex(
    const Multi_parameter_filtered_complex& source) {
  auto result = source.colex();
  return {std::move(result.complex), std::move(result.new_to_old)};
}
Multi_parameter_filtered_complex build_complex_from_scc_file(const std::string& path, Grade_scalar scalar,
                                                             Lifetime_storage storage, bool rivet = false,
                                                             bool reverse = false, int shift_dimensions = 0);
template <class Fil>
Multi_parameter_filtered_complex build_complex_from_scc_file(const std::string& path, bool rivet = false,
                                                             bool reverse = false, int shift_dimensions = 0) {
  return build_complex_from_scc_file(
      path, detail::grade_scalar<typename Fil::value_type>(),
      Fil::ensures_1_criticality() ? Lifetime_storage::OneCritical : Lifetime_storage::MultiCritical, rivet, reverse,
      shift_dimensions);
}
void write_complex_to_scc_file(const std::string& path, const Multi_parameter_filtered_complex& source, int degree = -1,
                               bool rivet = false, bool ignore_last = false, bool strip_comments = false,
                               bool reverse = false);
char* serialize_value_to_char_buffer(const Multi_parameter_filtered_complex& source, char* start);
const char* deserialize_value_from_char_buffer(Multi_parameter_filtered_complex& destination, const char* start);
const char* deserialize_value_from_char_buffer(Multi_parameter_filtered_complex& destination,
                                               std::span<const char> bytes);
const char* deserialize_value_from_char_buffer(Slicer& destination, std::span<const char> bytes);
std::size_t get_serialization_size_of(const Multi_parameter_filtered_complex& source);

Multi_parameter_filtered_complex build_complex_from_bitmap(Grade_view vertex_values,
                                                           const std::vector<unsigned int>& shape);
template <class Fil>
Multi_parameter_filtered_complex build_complex_from_bitmap(const std::vector<Fil>& vertex_values,
                                                           const std::vector<unsigned int>& shape) {
  using Scalar = typename Fil::value_type;
  if (shape.empty() || vertex_values.empty()) return {};
  const auto parameters = vertex_values.front().num_parameters();
  std::vector<Scalar> payload;
  if (parameters && vertex_values.size() > payload.max_size() / parameters)
    throw std::overflow_error("Bitmap grade payload exceeds native capacity.");
  payload.reserve(vertex_values.size() * parameters);
  for (const auto& row : vertex_values) {
    if (row.num_generators() != 1 || row.num_parameters() != parameters)
      throw std::invalid_argument("Bitmap requires one-critical values with a common width.");
    for (std::size_t p = 0; p < parameters; ++p) payload.push_back(row(0, p));
  }
  const Grade_view values{detail::grade_scalar<Scalar>(),
                          Grade_encoding::Physical,
                          Lifetime_storage::OneCritical,
                          payload.data(),
                          payload.size(),
                          vertex_values.size(),
                          parameters,
                          {}};
  return build_complex_from_bitmap(values, shape);
}
template <class Fil, class Options>
Multi_parameter_filtered_complex build_complex_from_simplex_tree(Simplex_tree<Options>& tree) {
  if (tree.num_simplices() == 0) return {};
  std::vector<Chain_dimension> dimensions(tree.num_simplices());
  std::vector<std::vector<Cell_id>> boundaries(tree.num_simplices());
  std::vector<Fil> values(tree.num_simplices());
  Cell_id id = 0;
  for (auto simplex : tree.complex_simplex_range()) {
    tree.assign_key(simplex, id);
    dimensions[id++] = tree.dimension(simplex);
  }
  std::vector<Cell_id> order(tree.num_simplices()), inverse(tree.num_simplices());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](Cell_id a, Cell_id b) { return dimensions[a] < dimensions[b]; });
  for (Cell_id i = 0; i < order.size(); ++i) inverse[order[i]] = i;
  for (auto simplex : tree.complex_simplex_range()) {
    const auto index = inverse[tree.key(simplex)];
    dimensions[index] = tree.dimension(simplex);
    if constexpr (std::is_same_v<Fil, typename Options::Filtration_value>)
      values[index] = tree.filtration(simplex);
    else
      values[index] = tree.filtration(simplex).template as_type<Fil>();
    for (auto face : tree.boundary_simplex_range(simplex)) boundaries[index].push_back(inverse[tree.key(face)]);
    std::sort(boundaries[index].begin(), boundaries[index].end());
  }
  return complex_from_filtration_values(boundaries, dimensions, values);
}
template <class Fil>
Slicer build_slicer_from_scc_file(const std::string& path, bool rivet = false, bool reverse = false,
                                  int shift_dimensions = 0, Backend_options options = {}) {
  return Slicer(build_complex_from_scc_file<Fil>(path, rivet, reverse, shift_dimensions), options);
}
template <class Fil>
Slicer build_slicer_from_bitmap(const std::vector<Fil>& values, const std::vector<unsigned int>& shape,
                                Backend_options options = {}) {
  return Slicer(build_complex_from_bitmap(values, shape), options);
}
template <class Fil, class Options>
Slicer build_slicer_from_simplex_tree(Simplex_tree<Options>& tree, Backend_options options = {}) {
  return Slicer(build_complex_from_simplex_tree<Fil>(tree), options);
}
namespace detail {
template <bool indices, class U, class Worker, class Initialize>
auto _persistence_on_slices(Worker& source, Initialize&& initialize, unsigned int count, bool ignore_infinite = false)
    -> std::vector<typename Worker::template Multi_dimensional_flat_barcode<U>> {
  using Barcode = typename Worker::template Multi_dimensional_flat_barcode<U>;
  std::vector<Barcode> output(count);
  if (!count) return output;
  if (source.backend_options().vineyard) {
    initialize(source, 0);
    source.initialize_persistence_computation(false);
    output[0] = source.template get_flat_barcode<true, U, indices>();
    for (unsigned int i = 1; i < count; ++i) {
      initialize(source, i);
      source.update_persistence_computation();
      output[i] = source.template get_flat_barcode<true, U, indices>();
    }
  } else {
#ifdef GUDHI_USE_TBB
    tbb::enumerable_thread_specific<Thread_safe_slicer> workers([&] { return source.clone().fresh(); });
    tbb::parallel_for(0U, count, [&](unsigned int i) {
      auto& worker = workers.local();
      tbb::this_task_arena::isolate([&] {
        initialize(worker, i);
        worker.initialize_persistence_computation(ignore_infinite);
        output[i] = worker.template get_flat_barcode<true, U, indices>();
      });
    });
#else
    for (unsigned int i = 0; i < count; ++i) {
      initialize(source, i);
      source.initialize_persistence_computation(ignore_infinite);
      output[i] = source.template get_flat_barcode<true, U, indices>();
    }
#endif
  }
  return output;
}
}  // namespace detail
template <class U, bool indices = false, class Worker, class Points, class Directions>
auto persistence_on_slices(Worker& source, const Points& points, const Directions& directions,
                           bool ignore_infinite = false) {
  if (directions.size() && directions.size() != points.size())
    throw std::invalid_argument("There should be as many directions as base points.");
  return detail::_persistence_on_slices<indices, U>(
      source,
      [&](auto& worker, std::size_t i) {
        using Scalar = std::decay_t<decltype(points[i][0])>;
        if (directions.empty())
          worker.push_to(Line<Scalar>(points[i]));
        else
          worker.push_to(Line<Scalar>(points[i], directions[i]));
      },
      points.size(), ignore_infinite);
}
template <class U, bool indices = false, class Worker, class Slices>
auto persistence_on_slices(Worker& source, const Slices& slices, bool ignore_infinite = false) {
  return detail::_persistence_on_slices<indices, U>(
      source, [&](auto& worker, std::size_t i) { worker.set_slice(slices[i]); }, slices.size(), ignore_infinite);
}
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_SLICER_HELPERS_H_

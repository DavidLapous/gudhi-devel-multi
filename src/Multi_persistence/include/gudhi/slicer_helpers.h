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
// Reexported owners: filtration-value conversions, SCC files and raw-buffer serialization.
#include <gudhi/Multi_persistence/filtration_value_conversions.h>
#include <gudhi/Multi_persistence/scc_io.h>
#include <gudhi/Multi_persistence/slicer_serialization.h>

namespace Gudhi::multi_persistence {
inline Multi_parameter_filtered_complex build_permuted_complex(const Multi_parameter_filtered_complex& source,
                                                               const std::vector<Cell_id>& order) {
  return source.permute(order).complex;
}
inline std::pair<Multi_parameter_filtered_complex, std::vector<Cell_id>> build_permuted_complex(
    const Multi_parameter_filtered_complex& source) {
  auto result = source.colex();
  return {std::move(result.complex), std::move(result.new_to_old)};
}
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
// Packs the tree straight into the published layout. Cell IDs are the stable dimension-major order of
// complex_simplex_range(); tree keys are left at their traversal indices, as before.
template <class Fil, class Options>
Multi_parameter_filtered_complex build_complex_from_simplex_tree(Simplex_tree<Options>& tree) {
  using Scalar = typename Fil::value_type;
  constexpr bool one_critical = Fil::ensures_1_criticality();
  std::vector<typename Simplex_tree<Options>::Simplex_handle> handles;
  std::vector<Chain_dimension> traversal_dimensions;
  std::vector<std::size_t> cells_of_dimension;
  std::size_t corners = 0;
  auto filtration = [&](auto simplex) -> decltype(auto) {
    if constexpr (std::is_same_v<Fil, typename Options::Filtration_value>)
      return tree.filtration(simplex);
    else
      return tree.filtration(simplex).template as_type<Fil>();
  };
  for (auto simplex : tree.complex_simplex_range()) {
    const Chain_dimension dimension = tree.dimension(simplex);
    tree.assign_key(simplex, static_cast<Cell_id>(handles.size()));
    handles.push_back(simplex);
    traversal_dimensions.push_back(dimension);
    if (cells_of_dimension.size() <= static_cast<std::size_t>(dimension)) cells_of_dimension.resize(dimension + 1);
    ++cells_of_dimension[dimension];
    if constexpr (!one_critical) corners += filtration(simplex).num_generators();
  }
  const std::size_t cells = handles.size();
  if (cells == 0) return {};
  // A q-simplex has q + 1 facets and a vertex none, so the dimension counts fix every CSR offset.
  std::vector<Cell_id> next_id(cells_of_dimension.size());
  std::size_t incidences = 0;
  for (std::size_t dimension = 0, first = 0; dimension < cells_of_dimension.size(); ++dimension) {
    next_id[dimension] = static_cast<Cell_id>(first);
    first += cells_of_dimension[dimension];
    if (dimension) incidences += cells_of_dimension[dimension] * (dimension + 1);
  }
  std::vector<Cell_id> id_of_key(cells), key_of_id(cells);
  for (std::size_t key = 0; key < cells; ++key) {
    const auto id = next_id[traversal_dimensions[key]]++;
    id_of_key[key] = id;
    key_of_id[id] = static_cast<Cell_id>(key);
  }
  const std::size_t parameters = filtration(handles[key_of_id[0]]).num_parameters();
  Packed_topology topology;
  topology.dimensions.resize(cells);
  topology.boundary_offsets.resize(cells + 1);
  topology.boundary_indices.resize(incidences);
  Packed_grades grades;
  grades.scalar = detail::grade_scalar<Scalar>();
  grades.storage = one_critical ? Lifetime_storage::OneCritical : Lifetime_storage::MultiCritical;
  grades.is_kcritical = !one_critical;
  grades.num_parameters = parameters;
  grades.cell_count = cells;
  if constexpr (one_critical) corners = cells;
  std::vector<Scalar> payload;
  if (parameters && corners > payload.max_size() / parameters)
    throw std::overflow_error("Grade payload exceeds vector capacity.");
  payload.resize(corners * parameters);
  if constexpr (!one_critical) grades.cell_corner_offsets.resize(cells + 1);
  std::size_t incidence = 0, corner = 0;
  for (std::size_t id = 0; id < cells; ++id) {
    const auto key = key_of_id[id];
    const auto simplex = handles[key];
    const auto dimension = traversal_dimensions[key];
    topology.dimensions[id] = dimension;
    topology.boundary_offsets[id] = incidence;
    if (dimension) incidence += dimension + 1;
    decltype(auto) value = filtration(simplex);
    const std::size_t generators = value.num_generators();
    if (generators && (value.num_parameters() != parameters || (!one_critical && !parameters)))
      throw std::invalid_argument("All corners must have the inferred nonzero width.");
    if constexpr (!one_critical) grades.cell_corner_offsets[id] = corner;
    for (std::size_t g = 0; g < generators; ++g, ++corner)
      for (std::size_t p = 0; p < parameters; ++p) payload[corner * parameters + p] = value(g, p);
  }
  topology.boundary_offsets[cells] = incidence;
  if constexpr (!one_critical) grades.cell_corner_offsets[cells] = corner;
  // Depth-first facets: the facet of tau u {w} opposite a vertex v of tau is the w-child of the facet of tau
  // opposite v, so a q-simplex costs q sibling lookups instead of a descent from its parent per facet. Publication
  // sorts every row.
  using Siblings = typename Simplex_tree<Options>::Siblings;
  const std::size_t stride = cells_of_dimension.size() + 1;
  std::vector<const Siblings*> facet_children(stride * stride);
  auto fill = [&](auto& self, const Siblings* siblings, Cell_id parent, std::size_t depth) -> void {
    const Siblings* const* facets = facet_children.data() + depth * stride;
    const Siblings** next = facet_children.data() + (depth + 1) * stride;
    for (auto simplex = siblings->members().begin(); simplex != siblings->members().end(); ++simplex) {
      const auto id = id_of_key[tree.key(simplex)];
      next[0] = siblings;
      if (depth) {
        auto row = topology.boundary_indices.begin() + topology.boundary_offsets[id];
        row[0] = parent;
        for (std::size_t i = 0; i < depth; ++i) {
          const auto face = facets[i]->find(simplex->first);
          row[i + 1] = id_of_key[tree.key(face)];
          next[i + 1] = face->second.children();
        }
      }
      if (tree.has_children(simplex)) self(self, simplex->second.children(), id, depth + 1);
    }
  };
  fill(fill, tree.root(), 0, 0);
  grades.physical_values = std::move(payload);
  return Multi_parameter_filtered_complex::from_owned(std::move(topology), std::move(grades));
}
// Slicer builders: without backend arguments they use the default backend of Slicer(complex); otherwise they take
// both the options and the typed factory compiling them, as the three-argument Slicer constructor. The former forms
// forwarding only Backend_options are replaced by passing the matching factory, e.g.
// build_slicer_from_scc_file<Fil>(path, rivet, reverse, shift, options, make_matrix_persistence_backend<Column, Form>).
template <class Fil>
Slicer build_slicer_from_scc_file(const std::string& path, bool rivet = false, bool reverse = false,
                                  int shift_dimensions = 0) {
  return Slicer(build_complex_from_scc_file<Fil>(path, rivet, reverse, shift_dimensions));
}
template <class Fil>
Slicer build_slicer_from_scc_file(const std::string& path, bool rivet, bool reverse, int shift_dimensions,
                                  Backend_options options, Backend_factory factory) {
  return Slicer(build_complex_from_scc_file<Fil>(path, rivet, reverse, shift_dimensions), options, factory);
}
template <class Fil>
Slicer build_slicer_from_bitmap(const std::vector<Fil>& values, const std::vector<unsigned int>& shape) {
  return Slicer(build_complex_from_bitmap(values, shape));
}
template <class Fil>
Slicer build_slicer_from_bitmap(const std::vector<Fil>& values, const std::vector<unsigned int>& shape,
                                Backend_options options, Backend_factory factory) {
  return Slicer(build_complex_from_bitmap(values, shape), options, factory);
}
template <class Fil, class Options>
Slicer build_slicer_from_simplex_tree(Simplex_tree<Options>& tree) {
  return Slicer(build_complex_from_simplex_tree<Fil>(tree));
}
template <class Fil, class Options>
Slicer build_slicer_from_simplex_tree(Simplex_tree<Options>& tree, Backend_options options, Backend_factory factory) {
  return Slicer(build_complex_from_simplex_tree<Fil>(tree), options, factory);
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

#include <gudhi/Bitmap_cubical_complex.h>

namespace Gudhi::multi_persistence {
inline Multi_parameter_filtered_complex build_complex_from_bitmap(Grade_view input,
                                                                  const std::vector<unsigned int>& shape) {
  if (shape.empty() || input.cell_count == 0) return {};
  if (input.encoding != Grade_encoding::Physical || input.storage != Lifetime_storage::OneCritical)
    throw std::invalid_argument("Bitmap requires physical one-critical vertex values.");
  std::size_t vertex_count = 1;
  std::size_t total_cells = 1;
  for (auto width : shape) {
    if (width == 0 || vertex_count > std::numeric_limits<std::size_t>::max() / width)
      throw std::invalid_argument("Bitmap shape has zero or overflowing extent.");
    vertex_count *= width;
    const auto extent = std::uint64_t{2} * width - 1;
    if (extent > std::numeric_limits<Cell_id>::max() || total_cells > std::numeric_limits<Cell_id>::max() / extent)
      throw std::overflow_error("Bitmap cell count exceeds uint32.");
    total_cells *= extent;
  }
  if (vertex_count != input.cell_count ||
      (input.num_parameters && input.cell_count > std::numeric_limits<std::size_t>::max() / input.num_parameters) ||
      input.value_count != input.cell_count * input.num_parameters || (input.value_count && !input.values))
    throw std::invalid_argument("Bitmap shape and physical vertex payload disagree.");
  auto build = [&]<class Scalar>() {
    using Base = Gudhi::cubical_complex::Bitmap_cubical_complex_base<char>;
    using Bitmap = Gudhi::cubical_complex::Bitmap_cubical_complex<Base>;
    Bitmap cub(shape, std::vector<char>(input.cell_count), false);
    std::vector<Chain_dimension> dimensions(cub.num_simplices());
    std::vector<std::vector<Cell_id>> boundaries(cub.num_simplices());
    Cell_id cell = 0;
    for (std::size_t degree = 0; degree <= shape.size(); ++degree)
      for (auto simplex : cub.skeleton_simplex_range(degree)) {
        cub.assign_key(simplex, cell);
        dimensions[cell] = degree;
        for (auto face : cub.boundary_simplex_range(simplex)) boundaries[cell].push_back(cub.key(face));
        std::sort(boundaries[cell].begin(), boundaries[cell].end());
        ++cell;
      }
    const auto vertices = get_vertices_from_ordered_boundaries<Cell_id>(boundaries, dimensions);
    const auto* source = static_cast<const Scalar*>(input.values);
    std::vector<std::vector<Scalar>> values(
        cub.num_simplices(), std::vector<Scalar>(input.num_parameters, multi_filtration::detail::MF_T_m_inf<Scalar>));
    for (Cell_id i = 0; i < values.size(); ++i)
      for (auto vertex : vertices[i])
        for (std::size_t p = 0; p < input.num_parameters; ++p)
          values[i][p] = std::max(values[i][p], source[vertex * input.num_parameters + p]);
    return detail::packed_storage::build_physical_ranges(std::span<const std::vector<Cell_id>>(boundaries), dimensions,
                                                         values, std::nullopt);
  };
  switch (input.scalar) {
    case Grade_scalar::Int32:
      return build.template operator()<std::int32_t>();
    case Grade_scalar::Int64:
      return build.template operator()<std::int64_t>();
    case Grade_scalar::Float32:
      return build.template operator()<float>();
    case Grade_scalar::Float64:
      return build.template operator()<double>();
  }
  throw std::invalid_argument("Invalid bitmap scalar type.");
}
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_SLICER_HELPERS_H_

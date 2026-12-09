/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Copyright (C) 2023 Inria
 *
 *    Modification(s):
 *      - 2025/04 Hannah Schreiber: simplifications with new simplex tree constructors + name changes
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file multi_simplex_tree_helpers.h
 * @author David Loiseaux
 * @brief Contains the @ref Gudhi::multi_persistence::Simplex_tree_options_multidimensional_filtration struct,
 * as well as the helper methods @ref Gudhi::multi_persistence::make_multi_dimensional,
 * @ref Gudhi::multi_persistence::make_one_dimensional, @ref Gudhi::multi_persistence::build_simplex_tree_from_complex,
 * @ref Gudhi::multi_persistence::fill_axis_with_lowerstar and
 * @ref Gudhi::multi_persistence::fill_axis_with_distance_matrix.
 */

#ifndef GUDHI_MP_MULTI_SIMPLEX_TREE_HELPERS_H_
#define GUDHI_MP_MULTI_SIMPLEX_TREE_HELPERS_H_

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <type_traits>
#include <stdexcept>
#include <vector>

#ifdef GUDHI_USE_TBB
#include <oneapi/tbb/parallel_for.h>
#endif

#include <gudhi/Debug_utils.h>
#include <gudhi/Simplex_tree.h>
#include <gudhi/Simplex_tree/simplex_tree_options.h>
#include <gudhi/Multi_filtration/multi_filtration_utils.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_filtration/Degree_bifiltration.h>
#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_persistence/Line.h>
#include <gudhi/Multi_persistence/utils.h>
#include <gudhi/Multi_persistence/complex_helpers.h>
#include <gudhi/slicer_helpers.h>

namespace Gudhi {
namespace multi_persistence {

/**
 * @ingroup multi_persistence
 *
 * @brief Model of @ref SimplexTreeOptions. Same as @ref Gudhi::Simplex_tree_options_default but with a custom
 * filtration value type.
 *
 * @tparam MultiFiltrationValue Has to respect the @ref FiltrationValue concept.
 */
template <typename MultiFiltrationValue>
struct Simplex_tree_options_multidimensional_filtration : Simplex_tree_options_default {
  using Filtration_value = MultiFiltrationValue;
};

/**
 * @ingroup multi_persistence
 *
 * @brief Constructs a multi-dimensional simplex tree from the given one-dimensional simplex tree.
 *
 * All simplices are copied from the one-dimensional simplex tree \f$ st \f$ to the multi-dimensional simplex tree
 * \f$ st_multi \f$. To begin, all filtration values of \f$ st_multi \f$ are initialized to the given default value.
 * Then, all filtration values of \f$ st \f$ are projected onto \f$ st_multi \f$ at the given dimension index.
 *
 * @tparam MultiDimSimplexTreeOptions Options for the multi-dimensional simplex tree. Should follow the
 * @ref SimplexTreeOptions concept. It has to define a @ref FiltrationValue with the additional methods:
 * `num_parameters()` which returns the number of parameters, `num_generators()` which returns the number of generators
 * and `operator(g, p)` which return a (modifiable) reference to the \f$ p^{th} \f$ element of the \f$ g^{th} \f$
 * generator. It should also define a type `value_type` with the type of an element in the filtration value.
 * @tparam OneDimSimplexTree Type of the one-dimensional @ref Gudhi::Simplex_tree. The `Filtration_value` type has to
 * be convertible to the `Filtration_value::value_type` of `MultiDimSimplexTreeOptions`.
 * @param st Simplex tree to project.
 * @param default_value Default value of the multi-dimensional filtration values. Has therefore to contain at least
 * one generator and as many parameters than the final tree should have. One of the elements of the first generator
 * will take the value of the projected value, so make sure to initialize the default value such that the `operator()`
 * makes the change of value possible.
 * @param dimension Dimension index to which the filtration values should be projected onto.
 */
template <class MultiDimSimplexTreeOptions, class OneDimSimplexTree>
inline Simplex_tree<MultiDimSimplexTreeOptions> make_multi_dimensional(
    const OneDimSimplexTree &st, const typename MultiDimSimplexTreeOptions::Filtration_value &default_value,
    const std::size_t dimension = 0) {
  using OneDimF = typename OneDimSimplexTree::Options::Filtration_value;
  using MultiDimF = typename MultiDimSimplexTreeOptions::Filtration_value;

  static_assert(std::is_convertible_v<OneDimF, typename MultiDimF::value_type>,
                "A filtration value of the one dimensional tree should be convertible to an element of a filtration "
                "value of the multi dimensional simplex tree.");

  auto num_param = default_value.num_parameters();

  GUDHI_CHECK(dimension < num_param,
              "Given dimension is too high, it has to be smaller than the number of parameters.");
  GUDHI_CHECK(default_value.num_generators() > 0,
              "The default value for the filtration values should contain at least one generator.");

  auto translate = [&](const OneDimF &f) -> MultiDimF {
    auto res = default_value;
    res(0, dimension) = f;
    return res;
  };

  Simplex_tree<MultiDimSimplexTreeOptions> multi_st(st, translate);
  multi_st.set_num_parameters(num_param);

  return multi_st;
}

/**
 * @ingroup multi_persistence
 *
 * @brief Constructs a one-dimensional simplex tree from the given multi-dimensional simplex tree.
 *
 * All simplices are copied from the multi-dimensional simplex tree \f$ st \f$ to the one-dimensional simplex tree
 * \f$ st_one \f$. All filtration values of \f$ st_one \f$ are initialized with the element value at given dimension
 * index of the first generator of the corresponding multi-dimensional filtration value in \f$ st \f$.
 *
 * @tparam OneDimSimplexTreeOptions Options for the one-dimensional simplex tree. Should follow the
 * @ref SimplexTreeOptions concept.
 * @tparam MultiDimSimplexTree Type of the multi-dimensional @ref Gudhi::Simplex_tree. It has to define a
 * @ref FiltrationValue with the additional methods: `num_parameters()` which returns the number of parameters,
 * `num_generators()` which returns the number of generators and `operator(g, p)` which returns the value of the
 * \f$ p^{th} \f$ element of the \f$ g^{th} \f$ generator. It should also define a type `value_type` with the type of
 * an element in the filtration value, which has to be convertible to `Filtration_value` of `OneDimSimplexTreeOptions`.
 * @param st Simplex tree to project.
 * @param dimension Dimension index in the first generator to project.
 */
template <class OneDimSimplexTreeOptions, class MultiDimSimplexTree>
inline Simplex_tree<OneDimSimplexTreeOptions> make_one_dimensional(const MultiDimSimplexTree &st,
                                                                   const std::size_t dimension = 0) {
  using OneDimF = typename OneDimSimplexTreeOptions::Filtration_value;
  using MultiDimF = typename MultiDimSimplexTree::Options::Filtration_value;

  static_assert(std::is_convertible_v<typename MultiDimF::value_type, OneDimF>,
                "An element of a filtration value of the multi dimensional tree should be convertible to a filtration "
                "value of the one dimensional simplex tree.");

  auto translate = [dimension](const MultiDimF &f) -> OneDimF {
    GUDHI_CHECK(dimension < f.num_parameters(),
                "Given dimension is too high, it has to be smaller than the number of parameters.");
    GUDHI_CHECK(f.num_generators() > 0, "A filtration value of the multi tree should contain at least one generator.");
    return f(0, dimension);
  };

  Simplex_tree<OneDimSimplexTreeOptions> one_st(st, translate);
  one_st.set_num_parameters(1);

  return one_st;
}

// TODO: unit test
/**
 * @brief Constructs a one-dimensional simplex tree from the given multi-dimensional simplex tree.
 *
 * All simplices are copied from the multi-dimensional simplex tree \f$ st \f$ to the one-dimensional simplex tree
 * \f$ st_one \f$. All filtration values of \f$ st_one \f$ are initialized with the element value at the intersection
 * point of the given line and the cone spanned by the corresponding multi-dimensional filtration value in \f$ st \f$.
 *
 * @tparam OneDimSimplexTreeOptions Options for the one-dimensional simplex tree. Should follow the
 * @ref SimplexTreeOptions concept.
 * @tparam MultiDimSimplexTree Type of the multi-dimensional @ref Gudhi::Simplex_tree. It has to define a
 * @ref FiltrationValue with the additional methods: `num_parameters()` which returns the number of parameters,
 * `num_generators()` which returns the number of generators and `operator(g, p)` which returns the value of the
 * \f$ p^{th} \f$ element of the \f$ g^{th} \f$ generator. It should also define a type `value_type` with the type of
 * an element in the filtration value, which has to be convertible to `Filtration_value` of `OneDimSimplexTreeOptions`.
 * @tparam U Template argument of the @ref Gudhi::multi_persistence::Line class.
 * @param st Simplex tree to project.
 * @param line Line with positive slope into which to project the multi parameter filtration onto to obtain
 * a 1-parameter filtration.
 * @param dimension Coordinate of the point resulting from the projection into the line to store as filtration value.
 */
template <class OneDimSimplexTreeOptions, class MultiDimSimplexTree,
          typename U = typename MultiDimSimplexTree::Filtration_value::value_type>
inline Simplex_tree<OneDimSimplexTreeOptions> make_one_dimensional(const MultiDimSimplexTree &st, const Line<U> line,
                                                                   const std::size_t dimension = 0) {
  using OneDimF = typename OneDimSimplexTreeOptions::Filtration_value;
  using MultiDimF = typename MultiDimSimplexTree::Options::Filtration_value;

  static_assert(std::is_convertible_v<typename MultiDimF::value_type, OneDimF>,
                "An element of a filtration value of the multi dimensional tree should be convertible to a filtration "
                "value of the one dimensional simplex tree.");

  auto translate = [dimension, &line](const MultiDimF &f) -> OneDimF {
    GUDHI_CHECK(dimension < f.num_parameters(),
                "Given dimension is too high, it has to be smaller than the number of parameters.");
    GUDHI_CHECK(f.num_generators() > 0, "A filtration value of the multi tree should contain at least one generator.");
    return line[line.compute_forward_intersection(f)][dimension];
  };

  Simplex_tree<OneDimSimplexTreeOptions> one_st(st, translate);
  one_st.set_num_parameters(1);

  return one_st;
}

// TODO: unit test
/**
 * @brief Constructs a multi-parameter filtered simplex tree from the given complex.
 *
 * @tparam SimplexTreeOptions Options of the @ref Gudhi::Simplex_tree to construct.
 * Values are materialized only for interchange into the target simplex tree.
 * @param cpx Complex to translate. Precondition: the cells retained by @p maxDim already form a simplicial complex
 * (a cell of dimension \f$ d > 0 \f$ lists its distinct facets, the vertices of dimension 0 have empty boundaries,
 * and no simplex appears twice). Only the guards needed for memory-safe traversal are checked: they throw
 * `std::invalid_argument`. Other non-simplicial inputs are not detected.
 * @param maxDim Maximal dimension to include in the translation. If negative, all dimensions are kept. Default: -1.
 * @param numParam New number of parameters if it should change. If negative, it remains the same. If the new value
 * is smaller than the old one, the generators are shortened from the end to fit. If the new value is greater,
 * the generators are extended from the end with -inf if `Co` and with +inf otherwise. Default: -1.
 */
template <class SimplexTreeOptions>
inline Simplex_tree<SimplexTreeOptions> build_simplex_tree_from_complex(const Multi_parameter_filtered_complex &cpx,
                                                                        int maxDim = -1, int numParam = -1) {
  using ST = Simplex_tree<SimplexTreeOptions>;
  using Index = typename ST::Vertex_handle;
  const auto numberOfSimplices = cpx.num_cells();
  ST st;
  st.set_num_parameters(numParam < 0 ? static_cast<int>(cpx.num_parameters()) : numParam);
  if (!numberOfSimplices) return st;
  struct Boundary_rows {
    Topology_view topology;
    std::size_t size() const { return topology.size(); }
    auto operator[](std::size_t cell) const { return topology.boundary(cell); }
  };
  const Boundary_rows boundaries{cpx.topology_view()};
  const auto dimensions = cpx.get_dimensions();
  // Deferred, not run: the input is required to be simplicial, so the full semantic validation of the retained cells
  // (exactly d + 1 facets of dimension d - 1 per d-cell, distinct facets via a per-face duplicate scan, a span of
  // d + 1 vertices, and a global duplicate-simplex set) is left to the producer of the complex.
  //
  // Materialize as explicit (multi-critical, flat) corners, then convert to the target storage with `as_type`:
  // building e.g. a Degree-Rips value directly from flat coordinates would misread the second axis.
  using Target = typename ST::Filtration_value;
  using Source = multi_filtration::Multi_parameter_filtration_value<
      multi_filtration::Flat_array_filtration<typename Target::value_type>, false, false>;
  const auto values = physical_filtration_values<Source>(cpx);
  auto value = [&](std::size_t i) -> Target {
    const auto &f = values[i];
    if (numParam >= 0 && static_cast<std::size_t>(numParam) != f.num_parameters())
      return f.copy(numParam, f.num_generators()).template as_type<Target>();
    return f.template as_type<Target>();
  };
  // A cell whose reconstruction reaches no vertex of dimension 0 carries the null vertex (the smallest value of the
  // sorted set); the simplex tree must never receive it as a real vertex.
  auto insertable = [](const std::vector<Index> &simplex) {
    if (simplex.front() == null_vertex<Index>())
      throw std::invalid_argument("Input complex is not simplicial: a cell does not reach a vertex of dimension 0.");
  };
  if (cpx.is_ordered_by_dimension()) {
    // Arbitrary slicers are unvalidated: the face reads of the reconstruction are guarded (packed topologies only
    // guarantee face IDs below the global cell count, not below the max_dim prefix or the current cell).
    const auto simplices = detail::_get_vertices_from_ordered_boundaries<Index, true>(boundaries, dimensions, maxDim);
    for (std::size_t i = 0; i < simplices.size(); ++i) {
      insertable(simplices[i]);
      st.insert_simplex(simplices[i], value(i));
    }
  } else {
    // The DFS reconstruction only follows face IDs (below the global cell count) and throws on cycles.
    const auto simplices = get_vertices_from_boundaries<Index>(boundaries, dimensions, maxDim);
    for (std::size_t i = 0; i < numberOfSimplices; ++i) {
      // Out of the max_dim scope: an excluded empty-boundary row may still carry the prepopulated null vertex.
      if (simplices[i].empty() || (maxDim >= 0 && dimensions[i] > maxDim)) continue;
      insertable(simplices[i]);
      // A face may already exist as a subface of an earlier coface: then only its value is assigned (#69).
      auto sh = st.find(simplices[i]);
      if (sh == ST::null_simplex())
        st.insert_simplex_and_subfaces(ST::Filtration_maintenance::IGNORE_VALIDITY, simplices[i], value(i));
      else
        st.get_filtration_value(sh) = value(i);
    }
  }

  return st;
}

// TODO: unit test
/**
 * @brief Fills the values at given parameter of the first generator of all filtration values in the given simplex tree
 * with a lower star filtration generated from the given vertex filtration values.
 *
 * @tparam MultiDimSimplexTree Type of the multi-dimensional @ref Gudhi::Simplex_tree. It has to define a
 * @ref FiltrationValue with the additional methods: `num_parameters()` which returns the number of parameters,
 * `num_generators()` which returns the number of generators and `operator(g, p)` which returns the value of the
 * \f$ p^{th} \f$ element of the \f$ g^{th} \f$ generator. It should also define a type `value_type` with the type of
 * an element in the filtration value.
 * @tparam RandomAccessRange Random access range of value convertible into
 * `MultiDimSimplexTree::Filtration_value::value_type`.
 * @param st Simplex tree to modify.
 * @param vertexFiltration Initial vertex filtration values for the 1D lower star filtration.
 * @param axis Parameter to fill with the lower star filtration.
 */
template <class MultiDimSimplexTree, class RandomAccessRange>
inline void fill_axis_with_lowerstar(MultiDimSimplexTree &st, const RandomAccessRange &vertexFiltration,
                                     std::size_t axis) {
  using T = typename MultiDimSimplexTree::Filtration_value::value_type;
  for (auto sh : st.complex_simplex_range()) {
    auto &current_birth = st.get_filtration_value(sh);
    T maxValue = Gudhi::multi_filtration::detail::MF_T_m_inf<T>;
    for (auto vertex : st.simplex_vertex_range(sh)) {
      GUDHI_CHECK(static_cast<std::size_t>(vertex) < vertexFiltration.size(),
                  std::invalid_argument("Vertex filtration values does not have a value for every vertex."));
      GUDHI_CHECK(!Gudhi::multi_filtration::detail::_is_nan(vertexFiltration[vertex]),
                  std::invalid_argument("Filtration value should not be NaN."));
      maxValue = std::max(maxValue, static_cast<T>(vertexFiltration[vertex]));
    }
    GUDHI_CHECK(axis < current_birth.num_parameters(), std::invalid_argument("Axis is not a valid parameter index."));
    current_birth(0, axis) = maxValue;
  }
}

// TODO: unit test
/**
 * @brief Fills the values at given parameter of the first generator of all filtration values in the given simplex tree
 * with a lower star filtration generated from the given distance matrix.
 *
 * @tparam MultiDimSimplexTree Type of the multi-dimensional @ref Gudhi::Simplex_tree. It has to define a
 * @ref FiltrationValue with the additional methods: `num_parameters()` which returns the number of parameters,
 * and `operator(g, p)` which returns the value of the \f$ p^{th} \f$ element of the \f$ g^{th} \f$ generator.
 * It should also define a type `value_type` with the type of an element in the filtration value.
 * @tparam RandomAccess2DRange 2-dimensional random access range of value convertible into
 * `MultiDimSimplexTree::Filtration_value::value_type`.
 * @param st Simplex tree to modify.
 * @param distanceMatrix Distance matrix. Must take the vertex handles of the simplex tree as indices (e.g. if the
 * simplex tree stores vertex 0, 1 and 3, there should be a distance entry at indices 0, 1 and 3. The index 2 will
 * be skipped) and be symmetric.
 * @param vertexValue Value for the vertices.
 * @param axis Parameter to fill with the lower star filtration.
 */
template <class MultiDimSimplexTree, class RandomAccess2DRange>
inline void fill_axis_with_distance_matrix(MultiDimSimplexTree &st, const RandomAccess2DRange &distanceMatrix,
                                           typename MultiDimSimplexTree::Filtration_value::value_type vertexValue,
                                           std::size_t axis) {
  using T = typename MultiDimSimplexTree::Filtration_value::value_type;
  for (auto sh : st.complex_simplex_range()) {
    auto &current_birth = st.get_filtration_value(sh);
    T maxValue = vertexValue;
    for (auto v1 : st.simplex_vertex_range(sh)) {
      for (auto v2 : st.simplex_vertex_range(sh)) {
        if (v1 < v2) {
          GUDHI_CHECK(static_cast<std::size_t>(v1) < distanceMatrix.size(),
                      std::invalid_argument("Distance matrix values does not have a column for every vertex."));
          GUDHI_CHECK(static_cast<std::size_t>(v2) < distanceMatrix[v1].size(),
                      std::invalid_argument("Distance matrix values does not have a row for every vertex."));
          auto val = distanceMatrix[v1][v2];
          GUDHI_CHECK(!Gudhi::multi_filtration::detail::_is_nan(val),
                      std::invalid_argument("Filtration value should not be NaN."));
          maxValue = std::max(maxValue, static_cast<T>(val));
        }
      }
    }
    GUDHI_CHECK(axis < current_birth.num_parameters(), std::invalid_argument("Axis is not a valid parameter index."));
    current_birth(0, axis) = maxValue;
  }
}

template <class DegreeRipsBiFilSimplexTree, class OneDimSimplexTree, class RandomAccessRange>
inline DegreeRipsBiFilSimplexTree build_degree_filtration(const OneDimSimplexTree &st,
                                                          const RandomAccessRange &degrees) {
  using F = typename DegreeRipsBiFilSimplexTree::Filtration_value;
  using T = typename F::value_type;
  static_assert(std::is_same_v<typename F::Storage_policy, Gudhi::multi_filtration::Degree_bifiltration<T>>,
                "Resulting simplex tree must have `Degree_bifiltration` as filtration value storage policy.");

  const auto dimension = st.dimension();
  GUDHI_CHECK(dimension == 0 || dimension == 1,
              std::invalid_argument("Degree filtration requires a complex of dimension 0 or 1."));

  const std::size_t numGen = degrees.size();
  const std::size_t numVertices = st.num_vertices();

  std::size_t maxDeg = 0;
  for (auto d : degrees) {
    GUDHI_CHECK(d >= 0, std::invalid_argument("Degrees have to be positive."));
    maxDeg = std::max(maxDeg, static_cast<std::size_t>(d));
  }

  DegreeRipsBiFilSimplexTree out = make_multi_dimensional<typename DegreeRipsBiFilSimplexTree::Options>(st, {0, 0});
  if (dimension == 0) {
    for (auto sh : out.complex_simplex_range()) {
      auto &f = out.get_filtration_value(sh);
      const T birth = f(0, 0);
      f.set_num_generators(numGen);
      for (std::size_t g = 0; g < numGen; ++g)
        f(numGen - 1 - g, 0) = degrees[g] == 0 ? birth : F::T_inf;
    }
    return out;
  }

  // Flat storage of the filtration values of all cells incident to each vertex.
  // After sorting, row[0] is the vertex value and row[d] is the filtration of its d-th incident edge
  // (monotonously increasing filtration assumed).
  // Assumes vertex labels are contiguous in [0, numVertices).
  std::vector<std::size_t> offsets(numVertices + 1, 0);
  for (auto sh : st.complex_simplex_range())
    for (auto v : st.simplex_vertex_range(sh)) ++offsets[static_cast<std::size_t>(v) + 1];
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

  std::vector<T> flatEdgeFiltrationOfNodes(offsets.back());
  {
    std::vector<std::size_t> pos(offsets.begin(), offsets.end() - 1);
    for (auto sh : st.complex_simplex_range()) {
      const T fil = static_cast<T>(st.filtration(sh));
      for (std::size_t v : st.simplex_vertex_range(sh)) flatEdgeFiltrationOfNodes[pos[v]++] = fil;
    }
  }

  // Per-vertex, per-degree filtration values, in reversed degree order
  // (to obtain "at most degree i" instead of "at least degree i").
  std::vector<T> perDegree(numVertices * numGen);
  auto fill_per_degree = [&](std::size_t i) {
    auto b = flatEdgeFiltrationOfNodes.begin() + offsets[i];
    auto e = flatEdgeFiltrationOfNodes.begin() + offsets[i + 1];
    const std::size_t n = static_cast<std::size_t>(e - b);
    const std::size_t k = std::min(n, maxDeg + 1);
    if (k == n)
      std::sort(b, e);
    else
      std::partial_sort(b, b + k, e);

    T *row = &perDegree[i * numGen];
    for (std::size_t g = 0; g < numGen; ++g) {
      const std::size_t d = static_cast<std::size_t>(degrees[g]);
      row[numGen - 1 - g] = (d < n) ? b[d] : F::T_inf;
    }
  };

#ifdef GUDHI_USE_TBB
  tbb::parallel_for(std::size_t{0}, numVertices, fill_per_degree);
#else
  for (std::size_t i = 0; i < numVertices; ++i) {
    fill_per_degree(i);
  }
#endif

  // Fill the output.
  for (auto sh : out.complex_simplex_range()) {
    auto &f = out.get_filtration_value(sh);
    const T originalFil = f(0, 0);
    f.set_num_generators(numGen);
    for (std::size_t g = 0; g < numGen; ++g) f(g, 0) = originalFil;
    for (auto v : out.simplex_vertex_range(sh)) {
      const T *row = &perDegree[static_cast<std::size_t>(v) * numGen];
      for (std::size_t g = 0; g < numGen; ++g) f(g, 0) = std::max(f(g, 0), row[g]);
    }
  }

  return out;
}

}  // namespace multi_persistence
}  // namespace Gudhi

#endif  // GUDHI_MP_MULTI_SIMPLEX_TREE_HELPERS_H_

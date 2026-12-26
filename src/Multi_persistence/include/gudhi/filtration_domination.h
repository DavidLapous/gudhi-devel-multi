/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file filtration_domination.h
 * @author David Loiseaux
 * @brief Removal of filtration-dominated edges of multi-filtered flag complexes, after "Filtration-Domination in
 * Bifiltered Graphs" (Alonso, Kerber, Pritam), for any number of parameters and any number of corners.
 */

#ifndef GUDHI_FILTRATION_DOMINATION_H_
#define GUDHI_FILTRATION_DOMINATION_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_persistence/grade_numeric_impl.h>

namespace Gudhi::multi_persistence {

namespace detail::filtration_domination {

/* Lifetime of each edge: the contiguous rows of its minimal corners, in lexicographic order and without +inf
 * coordinate. No row means never alive. Lifetimes that are already in this form are borrowed: their values must neither
 * move nor change as long as this object or a graph built on it is used, which is not checked. Only the others are
 * copied. */
template <class T>
class Lifetimes {
 public:
  explicit Lifetimes(std::size_t num_parameters) : width_(num_parameters) {
    if (!num_parameters) throw std::invalid_argument("num_parameters must be positive.");
  }
  Lifetimes(const Lifetimes&) = delete;
  Lifetimes& operator=(const Lifetimes&) = delete;

  std::size_t num_parameters() const { return width_; }
  std::size_t size() const { return rows_.size(); }
  std::span<const T> operator[](std::size_t e) const { return rows_[e]; }

  // Adds the next edge, alive above any of the given corners, and borrows them if possible.
  void borrow(std::span<const T> corners) {
    bool canonical = true;
    for (std::size_t i = 0; i < corners.size() && canonical; i += width_)
      canonical = is_reachable(&corners[i]) && (i == 0 || !is_less(&corners[i], &corners[i - width_])) &&
                  !is_redundant(corners.first(i), &corners[i]);
    if (canonical)
      rows_.push_back(corners);
    else
      copy(corners);
  }

  // Same, but the given corners are not needed afterwards.
  void copy(std::span<const T> corners) {
    order_.clear();
    for (std::size_t i = 0; i < corners.size(); i += width_)
      if (is_reachable(&corners[i])) order_.push_back(&corners[i]);
    std::sort(order_.begin(), order_.end(), [this](const T* a, const T* b) { return is_less(a, b); });
    std::vector<T> kept;
    for (const T* corner : order_)
      if (!is_redundant(kept, corner)) kept.insert(kept.end(), corner, corner + width_);
    // The rows stay in place when `owned_` grows, since its vectors are moved.
    rows_.push_back(owned_.emplace_back(std::move(kept)));
  }

 private:
  std::size_t width_;
  std::vector<std::span<const T>> rows_;
  std::vector<std::vector<T>> owned_;
  std::vector<const T*> order_;

  bool is_less(const T* a, const T* b) const { return std::lexicographical_compare(a, a + width_, b, b + width_); }

  bool is_reachable(const T* corner) const {
    bool reachable = true;
    for (std::size_t k = 0; k < width_; ++k) {
      if constexpr (std::is_floating_point_v<T>)
        if (std::isnan(corner[k])) throw std::invalid_argument("Grade coordinates cannot be NaN.");
      reachable &= corner[k] != packed_storage::positive_infinity<T>();
    }
    return reachable;
  }

  // Whether a corner is above a previous one. These are canonical and not after it in lexicographic order, so that the
  // last one is the only candidate for two parameters.
  bool is_redundant(std::span<const T> previous, const T* corner) const {
    for (std::size_t i = width_ == 2 && !previous.empty() ? previous.size() - 2 : 0; i < previous.size(); i += width_)
      if (std::equal(corner, corner + width_, &previous[i], [](T x, T y) { return y <= x; })) return true;
    return false;
  }
};

/* Graph whose edges are alive on the union of the positive cones of their corners. It borrows the edges and their
 * lifetimes. Never alive edges are not part of the graph. The graph and the order of its edges are kept up to date by
 * the removals, so that passes can be repeated. P is the number of parameters, or 0 when it is only known at runtime.
 */
template <class T, std::size_t P>
class Edge_graph {
 public:
  using Edge = std::array<Cell_id, 2>;

  Edge_graph(std::span<const Edge> edges, std::size_t num_vertices, const Lifetimes<T>& lifetimes)
      : edges_(edges), lifetimes_(lifetimes), neighbours_(num_vertices) {
    for (Cell_id e = 0; e < edges.size(); ++e) {
      if (lifetime(e).empty()) continue;
      order_.push_back(e);
      neighbours_[edges[e][0]].push_back({edges[e][1], e});
      neighbours_[edges[e][1]].push_back({edges[e][0], e});
    }
    for (auto& row : neighbours_) std::sort(row.begin(), row.end(), by_vertex);
    std::sort(order_.begin(), order_.end(), [this](Cell_id a, Cell_id b) {
      const auto x = lifetime(a), y = lifetime(b);
      if (std::lexicographical_compare(y.begin(), y.end(), x.begin(), x.end())) return true;
      if (std::lexicographical_compare(x.begin(), x.end(), y.begin(), y.end())) return false;
      return edges_[b] < edges_[a];
    });
  }

  // Remaining edges, in decreasing lexicographic order of their corners, then of their vertices.
  std::vector<Cell_id> take_order() && { return std::move(order_); }

  /* Tests every remaining edge once, in order, and returns whether one was removed. Sequential on purpose: two edges
   * can dominate each other, so each test must see the previous removals. */
  bool remove_dominated_edges(bool strongly) {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < order_.size(); ++i) {
      if (strongly ? is_strongly_dominated(order_[i]) : is_dominated(order_[i]))
        disconnect(order_[i]);
      else
        order_[kept++] = order_[i];
    }
    const bool changed = kept != order_.size();
    order_.resize(kept);
    return changed;
  }

  /* Whether a single common neighbour v of the endpoints a and b dominates ab during its whole lifetime: av and bv are
   * alive whenever ab is, and so is vw whenever ab, aw and bw are, for every other common neighbour w. */
  bool is_strongly_dominated(Cell_id e) {
    const auto target = lifetime(e);
    collect_common_neighbours(e);
    return std::any_of(common_.begin(), common_.end(), [&](const Common_neighbour& v) {
      return contains(lifetime(v.edges[0]), target) && contains(lifetime(v.edges[1]), target) &&
             reaches_common_neighbours(v.vertex, target);
    });
  }

  /* Whether ab is dominated at each grade of its lifetime, by a common neighbour that can depend on the grade.
   *
   * The search starts at the corners of ab. At a grade p, it chooses a vertex v that dominates ab at p, if any. Above
   * p, v fails exactly where another common neighbour w is reached without vw. Each such grade is above a join q of p
   * and a corner of the triangle abw where v already fails, so it remains to search from the joins q. This terminates,
   * since q has strictly more common neighbours than p. A grade whose search is over covers every grade above it, for
   * all later branches. The current path is explicit, so that its length is not limited by the call stack. */
  bool is_dominated(Cell_id e) {
    if (is_strongly_dominated(e)) return true;
    if (common_.empty()) return false;
    const auto corners = lifetime(e);
    triangle(common_.size() - 1, corners);
    covered_.clear();
    for (std::size_t i = 0; i < corners.size(); i += width())
      if (!is_dominated_above(corners.subspan(i, width()))) return false;
    return true;
  }

 private:
  struct Neighbour {
    Cell_id vertex, edge;
  };
  struct Common_neighbour {
    Cell_id vertex;
    Edge edges;
  };

  std::span<const Edge> edges_;
  const Lifetimes<T>& lifetimes_;
  std::vector<Cell_id> order_;
  std::vector<std::vector<Neighbour>> neighbours_;  // Sorted by vertex.
  // Scratch of the tested edge: its common neighbours and, for the first ones, the lifetime of their triangle.
  std::vector<Common_neighbour> common_;
  std::vector<std::vector<T>> triangles_;
  std::size_t num_triangles_ = 0;
  std::vector<T> partial_;
  // Scratch of the search of `is_dominated`: the grades from a corner to the current one with their chosen vertices,
  // and the grades above which the edge is known to be dominated.
  struct Step {
    std::size_t apex, num_covered;  // Position in `common_`, and size of `covered_` when the step was added.
  };
  std::vector<Step> steps_;
  std::vector<T> path_, covered_, failure_, join_;
  std::vector<std::size_t> active_;

  static bool by_vertex(const Neighbour& a, const Neighbour& b) { return a.vertex < b.vertex; }

  std::size_t width() const { return P ? P : lifetimes_.num_parameters(); }

  std::span<const T> lifetime(Cell_id e) const { return lifetimes_[e]; }

  void disconnect(Cell_id e) {
    for (int side : {0, 1}) {
      auto& row = neighbours_[edges_[e][side]];
      row.erase(std::lower_bound(row.begin(), row.end(), Neighbour{edges_[e][1 - side], e}, by_vertex));
    }
  }

  bool contains(std::span<const T> outer, std::span<const T> inner) const {
    const auto p = width();
    if constexpr (P == 2) {
      // Linear merge of canonical staircases: the last outer corner that is not to the right is also the lowest one.
      std::size_t o = 0;
      for (std::size_t i = 0; i < inner.size(); i += 2) {
        while (o < outer.size() && outer[o] <= inner[i]) o += 2;
        if (o == 0 || !(outer[o - 1] <= inner[i + 1])) return false;
      }
      return true;
    }
    for (std::size_t i = 0; i < inner.size(); i += p)
      if (!is_above(inner.data() + i, outer)) return false;
    return true;
  }

  // Whether a grade is above one of the given corners, which can be in any order.
  bool is_above(const T* grade, std::span<const T> corners) const {
    const auto p = width();
    for (std::size_t i = 0; i < corners.size(); i += p) {
      bool above = true;
      for (std::size_t k = 0; k < p && above; ++k) above = corners[i + k] <= grade[k];
      if (above) return true;
    }
    return false;
  }

  void collect_common_neighbours(Cell_id e) {
    common_.clear();
    num_triangles_ = 0;
    const auto &a = neighbours_[edges_[e][0]], &b = neighbours_[edges_[e][1]];
    for (auto i = a.begin(), j = b.begin(); i != a.end() && j != b.end();) {
      if (i->vertex < j->vertex) {
        ++i;
      } else if (j->vertex < i->vertex) {
        ++j;
      } else {
        common_.push_back({i->vertex, {i->edge, j->edge}});
        ++i, ++j;
      }
    }
  }

  // Lifetime of the triangle of the tested edge with its k-th common neighbour, computed at most once per tested edge.
  std::span<const T> triangle(std::size_t k, std::span<const T> target) {
    if (triangles_.size() < common_.size()) triangles_.resize(common_.size());
    for (; num_triangles_ <= k; ++num_triangles_) {
      const auto a = lifetime(common_[num_triangles_].edges[0]), b = lifetime(common_[num_triangles_].edges[1]);
      auto& corners = triangles_[num_triangles_];
      const auto p = width();
      if (target.size() == p && a.size() == p && b.size() == p) {
        corners.resize(p);
        for (std::size_t i = 0; i < p; ++i) corners[i] = std::max(target[i], std::max(a[i], b[i]));
      } else {
        packed_storage::intersect_corners<T>(target, a, p, partial_);
        packed_storage::intersect_corners<T>(partial_, b, p, corners);
      }
    }
    return triangles_[k];
  }

  // Moves forward to the given vertex, or to the next one if it is not a neighbour.
  static bool advance(auto& it, auto end, Cell_id vertex) {
    while (it != end && it->vertex < vertex) ++it;
    return it != end && it->vertex == vertex;
  }

  bool reaches_common_neighbours(Cell_id v, std::span<const T> target) {
    auto it = neighbours_[v].cbegin();
    const auto end = neighbours_[v].cend();
    for (std::size_t k = 0; k < common_.size(); ++k) {
      const auto w = common_[k].vertex;
      if (w == v) continue;
      // Triangle lifetimes are never empty, since the graph has no edge with an empty lifetime.
      if (!advance(it, end, w) || !contains(lifetime(it->edge), triangle(k, target))) return false;
    }
    return true;
  }

  bool is_dominated_above(std::span<const T> corner) {
    const auto p = width();
    path_.assign(corner.begin(), corner.end());
    steps_.clear();
    while (true) {
      const auto apex = find_apex(path_.data() + path_.size() - p);
      if (apex == common_.size()) return false;
      steps_.push_back({apex, covered_.size()});
      while (!find_failure(steps_.back().apex, path_.data() + path_.size() - p)) {
        // The grades covered since this step was added are all above it.
        covered_.resize(steps_.back().num_covered);
        covered_.insert(covered_.end(), path_.end() - p, path_.end());
        path_.resize(path_.size() - p);
        steps_.pop_back();
        if (steps_.empty()) return true;
      }
      path_.insert(path_.end(), failure_.begin(), failure_.end());
    }
  }

  // Position in `common_` of a vertex that dominates the tested edge at the given grade, or the size of `common_`.
  std::size_t find_apex(const T* grade) {
    active_.clear();
    for (std::size_t k = 0; k < common_.size(); ++k)
      if (is_above(grade, triangles_[k])) active_.push_back(k);
    for (const auto v : active_) {
      const auto& row = neighbours_[common_[v].vertex];
      auto it = row.cbegin();
      if (std::all_of(active_.begin(), active_.end(), [&](std::size_t w) {
            return w == v || (advance(it, row.end(), common_[w].vertex) && is_above(grade, lifetime(it->edge)));
          }))
        return v;
    }
    return common_.size();
  }

  // Sets `failure_` to the first grade in lexicographic order, among the joins of the given grade with a triangle
  // corner, where the apex does not dominate the tested edge and which is not covered yet. Returns false if none is
  // left.
  bool find_failure(std::size_t apex, const T* grade) {
    const auto p = width();
    failure_.clear();
    join_.resize(p);
    const auto& row = neighbours_[common_[apex].vertex];
    auto it = row.cbegin();
    for (std::size_t w = 0; w < common_.size(); ++w) {
      if (w == apex) continue;
      const auto alive = advance(it, row.end(), common_[w].vertex) ? lifetime(it->edge) : std::span<const T>{};
      const auto& corners = triangles_[w];
      for (std::size_t i = 0; i < corners.size(); i += p) {
        for (std::size_t k = 0; k < p; ++k) join_[k] = std::max(grade[k], corners[i + k]);
        if (!is_above(join_.data(), alive) && (failure_.empty() || join_ < failure_) &&
            !is_above(join_.data(), covered_))
          failure_ = join_;
      }
    }
    return !failure_.empty();
  }
};

/* Calls run_passes(graph) on the graph of the given edges, and returns the remaining ones in their order. This is the
 * only place where the number of parameters is dispatched. */
template <class T, class F>
std::vector<Cell_id> reduce_graph(std::span<const std::array<Cell_id, 2>> edges, std::size_t num_vertices,
                                  const Lifetimes<T>& lifetimes, F&& run_passes) {
  const auto run = [&]<std::size_t P>(std::integral_constant<std::size_t, P>) {
    Edge_graph<T, P> graph(edges, num_vertices, lifetimes);
    run_passes(graph);
    return std::move(graph).take_order();
  };
  switch (lifetimes.num_parameters()) {
    case 2:
      return run(std::integral_constant<std::size_t, 2>{});
    case 3:
      return run(std::integral_constant<std::size_t, 3>{});
    case 4:
      return run(std::integral_constant<std::size_t, 4>{});
    default:
      return run(std::integral_constant<std::size_t, 0>{});
  }
}

// Sorted vertices of each edge, as ranks among the vertices of all edges. Vertex IDs are only compared.
template <class Vertex>
std::pair<std::vector<std::array<Cell_id, 2>>, std::size_t> rank_edges(std::span<const Vertex> endpoints) {
  if (endpoints.size() >= packed_storage::missing_rank) throw std::overflow_error("Too many edges.");
  std::vector<Vertex> vertices(endpoints.begin(), endpoints.end());
  std::sort(vertices.begin(), vertices.end());
  vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
  const auto rank = [&](Vertex v) {
    return static_cast<Cell_id>(std::lower_bound(vertices.begin(), vertices.end(), v) - vertices.begin());
  };
  std::vector<std::array<Cell_id, 2>> edges(endpoints.size() / 2);
  for (std::size_t e = 0; e < edges.size(); ++e) {
    const auto [low, high] = std::minmax({rank(endpoints[2 * e]), rank(endpoints[2 * e + 1])});
    if (low == high) throw std::invalid_argument("An edge must have two distinct vertices.");
    edges[e] = {low, high};
  }
  auto sorted = edges;
  std::sort(sorted.begin(), sorted.end());
  if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    throw std::invalid_argument("Edges must be distinct.");
  return {std::move(edges), vertices.size()};
}

template <class Vertex>
std::vector<Cell_id> reduce(std::span<const Vertex> endpoints, const Grade_view& grades, std::size_t max_strong_passes,
                            std::size_t max_passes) {
  static_assert(std::is_integral_v<Vertex>, "Vertex IDs must be integers.");
  if (grades.encoding != Grade_encoding::Physical || grades.storage == Lifetime_storage::DegreeRips)
    throw std::invalid_argument("Filtration domination requires explicit physical grades.");
  if (endpoints.size() % 2 || endpoints.size() / 2 != grades.cell_count)
    throw std::invalid_argument("Filtration domination requires two vertices and one lifetime per edge.");
  if (endpoints.empty()) return {};
  const auto p = grades.num_parameters;
  const bool multicritical = grades.storage == Lifetime_storage::MultiCritical;
  const auto offsets = grades.cell_corner_offsets;
  std::vector<Cell_id> survivors;
  grade_numeric::visit_scalar(grades.scalar, [&]<class T>(T) {
    Lifetimes<T> lifetimes(p);  // Rejects p == 0.
    if (multicritical)
      packed_storage::check_offsets(offsets, grades.cell_count, grades.value_count / p, "cell_corner_offsets");
    if (grades.value_count != packed_storage::checked_product(multicritical ? offsets.back() : grades.cell_count, p) ||
        (grades.value_count && !grades.values))
      throw std::invalid_argument("Physical grade payload does not match its extent.");

    const auto [edges, num_vertices] = rank_edges(endpoints);
    const std::span<const T> values(static_cast<const T*>(grades.values), grades.value_count);
    for (std::size_t e = 0; e < grades.cell_count; ++e) {
      const auto first = multicritical ? offsets[e] : e, last = multicritical ? offsets[e + 1] : e + 1;
      lifetimes.borrow(values.subspan(first * p, (last - first) * p));
    }
    survivors = reduce_graph(std::span(edges), num_vertices, lifetimes, [&](auto& graph) {
      for (auto pass = max_strong_passes; pass > 0 && graph.remove_dominated_edges(true);) --pass;
      for (auto pass = max_passes; pass > 0 && graph.remove_dominated_edges(false);) --pass;
    });
  });
  return survivors;
}

}  // namespace detail::filtration_domination

/**
 * @ingroup multi_persistence
 *
 * @brief Removes filtration-dominated edges from a filtered graph, one at a time. The flag complex of the remaining
 * graph has the same persistent homology, in every degree and at every finite grade, as the flag complex of the given
 * one.
 *
 * An edge \f$ ab \f$ is filtration-dominated if, in the graph of every grade where \f$ ab \f$ is alive, there is a
 * vertex adjacent to \f$ a \f$, to \f$ b \f$ and to every other common neighbour of \f$ a \f$ and \f$ b \f$. This
 * vertex can depend on the grade. Edges are tested in decreasing lexicographic order of their sorted minimal corners,
 * then of their sorted vertices, and a dominated edge is removed before the next test. The vertices are assumed to be
 * alive whenever one of their edges is.
 *
 * Grades are compared in their own scalar type and never converted. A corner with a \f$ +\infty \f$ coordinate (the
 * maximal value for an integer type) is never reached. An edge without any other corner is never alive, and is removed.
 * No other value is special. In particular, if the grades are indices in a grid, the last index and the ones after it
 * are ordinary grades, whatever they stand for.
 *
 * @tparam Vertex Integer type of the vertex IDs, which can be arbitrary and are only compared.
 * @param endpoints The two vertices of each edge, one edge after the other. Edges must be distinct and without loop.
 * @param grades Explicit physical grades, whose `i`-th cell is the `i`-th edge. Corners can be redundant and unsorted.
 * They are read in place, except the ones of such edges, and must not change during the call.
 * @param max_passes Maximal number of times that the remaining edges are all tested. A removal can make an edge that
 * was already tested dominated. The passes share the same graph, and stop after the first one that removes nothing.
 * @param max_strong_passes Same for the faster passes of @ref remove_strongly_filtration_dominated_edges, done first.
 * @return The positions in the input of the remaining edges, in the order in which they were tested.
 * @exception std::invalid_argument If the edges or the grades are invalid, or if the grades are indexed or implicit.
 */
template <class Vertex>
std::vector<Cell_id> remove_filtration_dominated_edges(std::span<const Vertex> endpoints, const Grade_view& grades,
                                                       std::size_t max_passes = 1, std::size_t max_strong_passes = 0) {
  return detail::filtration_domination::reduce(endpoints, grades, max_strong_passes, max_passes);
}

/**
 * @ingroup multi_persistence
 *
 * @brief Same as @ref remove_filtration_dominated_edges, but only removes the edges that are strongly
 * filtration-dominated, i.e., dominated by the same vertex at every grade where they are alive. This test is faster.
 */
template <class Vertex>
std::vector<Cell_id> remove_strongly_filtration_dominated_edges(std::span<const Vertex> endpoints,
                                                                const Grade_view& grades, std::size_t max_passes = 1) {
  return detail::filtration_domination::reduce(endpoints, grades, max_passes, 0);
}

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_FILTRATION_DOMINATION_H_

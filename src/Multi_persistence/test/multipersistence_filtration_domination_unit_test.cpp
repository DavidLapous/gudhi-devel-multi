/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE "multi_persistence"
#include <boost/test/unit_test.hpp>
#include <boost/mpl/list.hpp>

#include <gudhi/filtration_domination.h>

using namespace Gudhi::multi_persistence;
namespace domination = Gudhi::multi_persistence::detail::filtration_domination;

using Scalars = boost::mpl::list<std::int32_t, std::int64_t, float, double>;
using Indices = std::vector<Cell_id>;
template <class T>
using Corners = std::vector<std::vector<T>>;

template <class T>
struct Filtered_edge {
  std::int64_t a, b;
  Corners<T> corners;
};

template <class T>
constexpr Grade_scalar scalar_of = std::is_same_v<T, std::int32_t>   ? Grade_scalar::Int32
                                   : std::is_same_v<T, std::int64_t> ? Grade_scalar::Int64
                                   : std::is_same_v<T, float>        ? Grade_scalar::Float32
                                                                     : Grade_scalar::Float64;

// Packs the edges, one-critical if possible unless asked otherwise, and calls f(endpoints, grades).
template <class T, class F>
auto with_view(const std::vector<Filtered_edge<T>>& edges, std::size_t p, bool force_multicritical, F&& f) {
  std::vector<std::int64_t> endpoints;
  std::vector<T> values;
  std::vector<Chain_offset> offsets{0};
  bool multicritical = force_multicritical;
  for (const auto& e : edges) {
    endpoints.insert(endpoints.end(), {e.a, e.b});
    for (const auto& corner : e.corners) values.insert(values.end(), corner.begin(), corner.end());
    offsets.push_back(offsets.back() + e.corners.size());
    multicritical |= e.corners.size() != 1;
  }
  if (!multicritical) offsets.clear();
  const Grade_view view{scalar_of<T>,
                        Grade_encoding::Physical,
                        multicritical ? Lifetime_storage::MultiCritical : Lifetime_storage::OneCritical,
                        values.data(),
                        values.size(),
                        edges.size(),
                        p,
                        offsets};
  return f(endpoints, view);
}

template <class T>
Indices ordinary_survivors(const std::vector<Filtered_edge<T>>& edges, std::size_t p, std::size_t max_passes = 1,
                           std::size_t max_strong_passes = 0) {
  return with_view(edges, p, false, [&](const auto& endpoints, const Grade_view& view) {
    return remove_filtration_dominated_edges<std::int64_t>(endpoints, view, max_passes, max_strong_passes);
  });
}

template <class T>
Indices survivors(const std::vector<Filtered_edge<T>>& edges, std::size_t p, bool force_multicritical = false,
                  std::size_t max_passes = 1) {
  return with_view(edges, p, force_multicritical, [&](const auto& endpoints, const Grade_view& view) {
    return remove_strongly_filtration_dominated_edges<std::int64_t>(endpoints, view, max_passes);
  });
}

// Domination of one edge of the unreduced graph, by the production kernel.
template <class T, std::size_t P>
bool is_dominated(const std::vector<Filtered_edge<T>>& edges, std::size_t p, Cell_id e, bool strongly = false);
template <class T, std::size_t P>
bool is_strongly_dominated(const std::vector<Filtered_edge<T>>& edges, std::size_t p, Cell_id e) {
  return is_dominated<T, P>(edges, p, e, true);
}
template <class T, std::size_t P>
bool is_dominated(const std::vector<Filtered_edge<T>>& edges, std::size_t p, Cell_id e, bool strongly) {
  std::vector<std::array<Cell_id, 2>> ends;
  domination::Lifetimes<T> lifetimes(p);
  Cell_id num_vertices = 0;
  for (const auto& edge : edges) {
    ends.push_back({static_cast<Cell_id>(edge.a), static_cast<Cell_id>(edge.b)});
    num_vertices = std::max({num_vertices, ends.back()[0] + 1, ends.back()[1] + 1});
    std::vector<T> values;
    for (const auto& corner : edge.corners) values.insert(values.end(), corner.begin(), corner.end());
    lifetimes.copy(values);
  }
  domination::Edge_graph<T, P> graph(ends, num_vertices, lifetimes);
  return strongly ? graph.is_strongly_dominated(e) : graph.is_dominated(e);
}

/* Brute oracle: every corner coordinate is an integer level, so that lifetimes are constant between the points of the
 * finite grid of levels. It evaluates the pointwise definition at each point and shares no code with the kernel. */
class Grid_oracle {
 public:
  using Level_edge = Filtered_edge<int>;

  Grid_oracle(const std::vector<Level_edge>& edges, std::size_t p, int num_levels) {
    std::vector<int> point(p, 0);
    while (true) {
      points_.push_back(point);  // In lexicographic order.
      auto k = p;
      while (k > 0 && ++point[k - 1] == num_levels) point[--k] = 0;
      if (k == 0) break;
    }
    for (std::size_t i = 0; i < edges.size(); ++i) {
      std::set<std::vector<int>> alive;
      for (const auto& g : points_)
        if (std::any_of(edges[i].corners.begin(), edges[i].corners.end(), [&](const auto& c) { return below(c, g); }))
          alive.insert(g);
      // Minimal points, in lexicographic order.
      std::vector<std::vector<int>> minimal;
      for (auto g : alive) {
        bool is_minimal = true;
        for (auto& x : g) {
          --x;
          is_minimal &= !alive.count(g);
          ++x;
        }
        if (is_minimal) minimal.push_back(g);
      }
      const auto [low, high] = std::minmax({edges[i].a, edges[i].b});
      vertices_.insert({low, high});
      alive_[{low, high}] = alive;
      if (!alive.empty()) order_.emplace_back(minimal, low, high, static_cast<Cell_id>(i));
    }
    std::sort(order_.rbegin(), order_.rend());
  }

  bool is_dominated_at(std::int64_t a, std::int64_t b, const std::vector<int>& g) const {
    return std::any_of(vertices_.begin(), vertices_.end(), [&](std::int64_t v) { return is_witness(v, a, b, g); });
  }
  // Canonical corners of a remaining edge.
  std::vector<std::vector<int>> corners(std::int64_t a, std::int64_t b) const {
    for (const auto& [corners, low, high, index] : order_)
      if (std::pair{low, high} == std::minmax({a, b})) return corners;
    return {};
  }
  // At least one witness per grade, which can change with the grade.
  bool is_dominated(std::int64_t a, std::int64_t b) const {
    return std::all_of(points_.begin(), points_.end(),
                       [&](const auto& g) { return !adjacent(a, b, g) || is_dominated_at(a, b, g); });
  }
  // One witness for all grades.
  bool is_strongly_dominated(std::int64_t a, std::int64_t b) const {
    return std::any_of(vertices_.begin(), vertices_.end(), [&](std::int64_t v) {
      return std::all_of(points_.begin(), points_.end(),
                         [&](const auto& g) { return !adjacent(a, b, g) || is_witness(v, a, b, g); });
    });
  }

  // One more pass on the remaining edges.
  Indices reduce(bool strongly = true) {
    Indices remaining;
    decltype(order_) order;
    for (const auto& edge : order_) {
      const auto& [corners, a, b, index] = edge;
      if (strongly ? is_strongly_dominated(a, b) : is_dominated(a, b)) {
        alive_.erase({a, b});
      } else {
        remaining.push_back(index);
        order.push_back(edge);
      }
    }
    order_ = order;
    return remaining;
  }

  // Euler characteristic of the flag complex at each point.
  std::vector<int> euler() const {
    const std::vector<std::int64_t> vertices(vertices_.begin(), vertices_.end());
    std::vector<int> result;
    for (const auto& g : points_) {
      int value = 0;
      for (unsigned s = 1; s < 1u << vertices.size(); ++s) {
        int sign = -1;
        for (std::size_t i = 0; i < vertices.size() && sign; ++i) {
          if (!(s >> i & 1)) continue;
          sign = -sign;
          for (std::size_t j = 0; j < i; ++j)
            if ((s >> j & 1) && !adjacent(vertices[j], vertices[i], g)) sign = 0;
        }
        value += sign;
      }
      result.push_back(value);
    }
    return result;
  }

 private:
  std::vector<std::vector<int>> points_;
  std::set<std::int64_t> vertices_;
  std::map<std::pair<std::int64_t, std::int64_t>, std::set<std::vector<int>>> alive_;
  std::vector<std::tuple<std::vector<std::vector<int>>, std::int64_t, std::int64_t, Cell_id>> order_;

  static bool below(const std::vector<int>& a, const std::vector<int>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), [](int x, int y) { return x <= y; });
  }
  bool adjacent(std::int64_t a, std::int64_t b, const std::vector<int>& g) const {
    const auto it = alive_.find(std::minmax({a, b}));
    return it != alive_.end() && it->second.count(g);
  }
  bool is_witness(std::int64_t v, std::int64_t a, std::int64_t b, const std::vector<int>& g) const {
    if (v == a || v == b || !adjacent(v, a, g) || !adjacent(v, b, g)) return false;
    return std::all_of(vertices_.begin(), vertices_.end(), [&](std::int64_t w) {
      return w == v || w == a || w == b || !adjacent(w, a, g) || !adjacent(w, b, g) || adjacent(v, w, g);
    });
  }
};

constexpr std::int64_t exact = std::int64_t{1} << 53;  // The double conversions of exact and exact + 1 are equal.

// Increasing map of the levels: neighbouring int64 grades collapse in double, and the lowest floating grade is -inf.
template <class T>
T grade_of(int level, int num_levels) {
  if (level == num_levels) return detail::packed_storage::positive_infinity<T>();
  if constexpr (std::is_same_v<T, std::int64_t>) return exact + level;
  if constexpr (std::is_floating_point_v<T>)
    if (level == 0) return -std::numeric_limits<T>::infinity();
  return static_cast<T>(level - 1);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(filtration_domination_matches_grid_oracle, T, Scalars) {
  std::mt19937 rng(7);
  const auto draw = [&](int bound) { return static_cast<int>(rng() % bound); };
  std::size_t removed = 0, kept = 0, changing = 0, repeated = 0, more = 0;
  // Number of parameters and of levels: extents 2, 3 and 4 are fixed at compile time, the others are not.
  for (const auto [p, num_levels] : {std::pair{1, 4}, {2, 6}, {3, 3}, {4, 2}, {5, 2}, {7, 2}}) {
    for (int round = 0; round < 120; ++round) {
      const int num_vertices = 4 + draw(3), max_corners = 1 + round % (p == 2 ? 5 : 3);
      std::vector<std::int64_t> ids;
      for (int v = 0; v < num_vertices; ++v) ids.push_back(v % 2 ? exact + v : -exact - v);
      std::vector<Filtered_edge<int>> levels;
      for (int i = 0; i < num_vertices; ++i)
        for (int j = 0; j < i; ++j) {
          if (draw(8) == 0) continue;
          Filtered_edge<int> e{ids[i], ids[j], {}};
          if (draw(2)) std::swap(e.a, e.b);
          // Raw corners: unsorted, repeated, dominated, unreachable, or none at all.
          const int count = max_corners == 1 ? 1 : draw(20) ? 1 + draw(max_corners) : 0;
          for (int c = 0; c < count; ++c) {
            auto& corner = e.corners.emplace_back();
            for (int k = 0; k < p; ++k) corner.push_back(draw(40 * p) ? draw(num_levels) : num_levels);
          }
          levels.push_back(std::move(e));
        }
      std::shuffle(levels.begin(), levels.end(), rng);
      std::vector<Filtered_edge<T>> edges;
      for (const auto& e : levels) {
        auto& edge = edges.emplace_back(Filtered_edge<T>{e.a, e.b, {}});
        for (const auto& corner : e.corners) {
          edge.corners.emplace_back();
          for (int level : corner) edge.corners.back().push_back(grade_of<T>(level, num_levels));
        }
      }
      Grid_oracle oracle(levels, p, num_levels);
      auto ordinary = oracle;
      const auto euler = oracle.euler();
      for (const auto& e : levels) changing += oracle.is_dominated(e.a, e.b) && !oracle.is_strongly_dominated(e.a, e.b);
      const auto expected = oracle.reduce();
      const auto result = survivors(edges, p);
      BOOST_REQUIRE_EQUAL_COLLECTIONS(result.begin(), result.end(), expected.begin(), expected.end());
      BOOST_REQUIRE(result == survivors(edges, p, true));
      // Repeated passes, until nothing changes.
      auto previous = expected, next = oracle.reduce();
      BOOST_REQUIRE(survivors(edges, p, false, 2) == next);
      repeated += next != previous;
      while (next != previous) previous = std::exchange(next, oracle.reduce());
      BOOST_REQUIRE(survivors(edges, p, false, 100) == next);
      BOOST_REQUIRE(oracle.euler() == euler);
      // Strong passes, then ordinary ones, and ordinary passes alone.
      for (auto* o : {&oracle, &ordinary}) {
        next = o->reduce(false);
        if (o == &ordinary) {
          BOOST_REQUIRE(ordinary_survivors(edges, p) == next);
          more += next.size() < expected.size();
        }
        do previous = std::exchange(next, o->reduce(false));
        while (next != previous);
        BOOST_REQUIRE(ordinary_survivors(edges, p, 100, o == &oracle ? 100 : 0) == next);
        BOOST_REQUIRE(o->euler() == euler);
      }
      kept += result.size();
      removed += edges.size() - result.size();
    }
  }
  // The comparison is not vacuous.
  BOOST_CHECK_GT(removed, 500);
  BOOST_CHECK_GT(kept, 500);
  BOOST_CHECK_GT(changing, 20);
  BOOST_CHECK_GT(repeated, 5);
  BOOST_CHECK_GT(more, 10);
}

// 01 is the first edge and is alive from the start, and the other vertices are joined to it at random grades.
BOOST_AUTO_TEST_CASE(filtration_domination_search_matches_grid_oracle) {
  std::mt19937 rng(11);
  const auto draw = [&](int bound) { return static_cast<int>(rng() % bound); };
  std::size_t strong = 0, changing = 0, late = 0;  // Late: dominated at the start, but not at every grade.
  for (const auto [p, num_levels] : {std::pair{1, 6}, {2, 5}, {3, 3}, {4, 2}, {5, 2}, {6, 2}})
    for (int round = 0; round < 1500; ++round) {
      const int num_vertices = 5 + draw(6), max_corners = 1 + draw(3), sparsity = 4 + draw(12);
      std::vector<Filtered_edge<int>> edges{{0, 1, {std::vector<int>(p, 0)}}};
      for (int v = 2; v < num_vertices; ++v) {
        const bool early = draw(2);
        for (int u = 0; u < v; ++u) {
          if (u > 1 && draw(sparsity) == 0) continue;
          auto& e = edges.emplace_back(Filtered_edge<int>{u, v, {}});
          const int count = 1 + draw(max_corners);
          for (int c = 0; c < count; ++c) {
            auto& corner = e.corners.emplace_back();
            // Half of the vertices are common neighbours from the start, and most edges between them are as old.
            for (int k = 0; k < p; ++k) corner.push_back((u > 1 ? draw(6) > 0 : early) ? 0 : draw(num_levels));
          }
        }
      }
      const Grid_oracle oracle(edges, p, num_levels);
      const bool expected = oracle.is_dominated(0, 1);
      for (auto& e : edges) e.corners = oracle.corners(e.a, e.b);
      BOOST_REQUIRE_EQUAL((is_dominated<int, 0>(edges, p, 0)), expected);
      if (p == 2) BOOST_REQUIRE_EQUAL((is_dominated<int, 2>(edges, p, 0)), expected);
      if (p == 3) BOOST_REQUIRE_EQUAL((is_dominated<int, 3>(edges, p, 0)), expected);
      if (p == 4) BOOST_REQUIRE_EQUAL((is_dominated<int, 4>(edges, p, 0)), expected);
      const bool is_strong = oracle.is_strongly_dominated(0, 1);
      BOOST_REQUIRE_EQUAL((is_strongly_dominated<int, 0>(edges, p, 0)), is_strong);
      strong += is_strong;
      changing += expected && !is_strong;
      late += !expected && oracle.is_dominated_at(0, 1, std::vector<int>(p, 0));
    }
  BOOST_CHECK_GT(strong, 500);
  BOOST_CHECK_GT(changing, 300);
  BOOST_CHECK_GT(late, 300);
}

BOOST_AUTO_TEST_CASE(filtration_domination_needs_joins_of_all_axes) {
  // Vertex v_i is adjacent to every common neighbour of 01 except x_i, which is reached at the i-th unit grade. Hence
  // 01 is dominated everywhere except above (1, ..., 1), and this is not seen from the joins of fewer than p corners.
  for (const int p : {2, 3, 4, 5, 6, 24}) {
    const std::vector<int> zero(p, 0);
    std::vector<Filtered_edge<int>> edges{{0, 1, {zero}}};
    for (int i = 0; i < p; ++i) {
      const int v = 2 + i, x = 2 + p + i;
      auto unit = zero;
      unit[i] = 1;
      for (int u = 0; u < v; ++u) edges.push_back({u, v, {zero}});
      for (int u : {0, 1}) edges.push_back({u, x, {unit}});
      for (int j = 0; j < p; ++j)
        if (j != i) edges.push_back({2 + j, x, {zero}});
    }
    const auto check = [&](bool expected) {
      BOOST_CHECK_EQUAL((is_dominated<int, 0>(edges, p, 0)), expected);
      if (p == 2) BOOST_CHECK_EQUAL((is_dominated<int, 2>(edges, p, 0)), expected);
      if (p == 3) BOOST_CHECK_EQUAL((is_dominated<int, 3>(edges, p, 0)), expected);
      if (p == 4) BOOST_CHECK_EQUAL((is_dominated<int, 4>(edges, p, 0)), expected);
      BOOST_CHECK((!is_strongly_dominated<int, 0>(edges, p, 0)));
      if (p > 4) return;
      const Grid_oracle oracle(edges, p, 2);
      BOOST_CHECK_EQUAL(oracle.is_dominated(0, 1), expected);
      for (unsigned s = 0; s < (1u << p) - 1; ++s) {
        std::vector<int> grade;
        for (int k = 0; k < p; ++k) grade.push_back(s >> k & 1);
        BOOST_CHECK(oracle.is_dominated_at(0, 1, grade));
      }
    };
    check(false);
    // Joining v_0 to x_0 from (1, ..., 1) is enough, but not one step later.
    edges.push_back({2, 2 + p, {std::vector<int>(p, 1)}});
    check(true);
    edges.back().corners[0].back() = 2;
    check(false);
  }
}

// A long path of witnesses: v_i is adjacent to x_j only for j < i, and x_i is reached at grade i.
BOOST_AUTO_TEST_CASE(filtration_domination_long_search) {
  constexpr int n = 150;
  std::vector<Filtered_edge<int>> edges{{0, 1, {{0, 0}}}};
  for (int i = 0; i < n; ++i) {
    for (int u = 0; u < 2 + i; ++u) edges.push_back({u, 2 + i, {{0, 0}}});
    for (int u : {0, 1}) edges.push_back({u, 2 + n + i, {{i, i}}});
    for (int j = i + 1; j < n; ++j) edges.push_back({2 + j, 2 + n + i, {{0, 0}}});
  }
  // The search goes through all vertices v_i, and none is left at grade n - 1.
  BOOST_CHECK((!is_dominated<int, 2>(edges, 2, 0)));
  edges.push_back({1 + n, 1 + 2 * n, {{n - 1, n - 1}}});
  BOOST_CHECK((is_dominated<int, 2>(edges, 2, 0)));
}

BOOST_AUTO_TEST_CASE(filtration_domination_rejects_changing_witness) {
  // 01 is dominated by 2 before grade 2 and by 3 from grade 1, but by no vertex during its whole lifetime.
  std::vector<Filtered_edge<int>> edges{{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 2, {{0, 0}}},
                                        {0, 3, {{1, 1}}}, {1, 3, {{1, 1}}}, {2, 3, {{1, 1}}},
                                        {0, 4, {{2, 2}}}, {1, 4, {{2, 2}}}, {3, 4, {{2, 2}}}};
  BOOST_CHECK(Grid_oracle(edges, 2, 3).is_dominated(0, 1));
  BOOST_CHECK(!Grid_oracle(edges, 2, 3).is_strongly_dominated(0, 1));
  BOOST_CHECK((!is_strongly_dominated<int, 2>(edges, 2, 0)));
  BOOST_CHECK((is_dominated<int, 2>(edges, 2, 0)));
  // 2 becomes a witness for all grades once it is adjacent to 4 as soon as 4 is a common neighbour.
  edges.push_back({2, 4, {{2, 1}}});
  BOOST_CHECK((is_strongly_dominated<int, 2>(edges, 2, 0)));
}

BOOST_AUTO_TEST_CASE(filtration_domination_incomparable_lifetimes) {
  const auto dominated = [](Corners<int> ab, Corners<int> av, Corners<int> bv) {
    return is_strongly_dominated<int, 2>({{0, 1, ab}, {0, 2, av}, {1, 2, bv}}, 2, 0);
  };
  BOOST_CHECK(!dominated({{0, 1}}, {{1, 0}}, {{0, 0}}));
  BOOST_CHECK(dominated({{0, 1}, {1, 0}}, {{0, 1}, {1, 0}}, {{0, 0}}));
  // The union of the two corners is needed: neither one covers the lifetime of the edge.
  BOOST_CHECK(!dominated({{0, 1}, {1, 0}}, {{0, 1}}, {{0, 0}}));
  BOOST_CHECK(!dominated({{0, 1}, {1, 0}}, {{0, 1}, {2, 0}}, {{0, 0}}));
  // 3 is a common neighbour from the join (2, 2) of incomparable corners only.
  std::vector<Filtered_edge<int>> edges{{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 2, {{0, 0}}},
                                        {0, 3, {{0, 2}}}, {1, 3, {{2, 0}}}, {2, 3, {{2, 2}}}};
  BOOST_CHECK((is_strongly_dominated<int, 2>(edges, 2, 0)));
  edges.back().corners = {{2, 3}, {3, 2}};
  BOOST_CHECK((!is_strongly_dominated<int, 2>(edges, 2, 0)));
}

BOOST_AUTO_TEST_CASE_TEMPLATE(filtration_domination_empty_lifetimes, T, Scalars) {
  constexpr T inf = detail::packed_storage::positive_infinity<T>();
  // Without pass, only the edges that are never alive are removed.
  BOOST_CHECK((survivors<T>({{0, 1, {{0, 0}}}, {0, 2, {{0, inf}}}, {1, 2, {{0, 0}}}}, 2, false, 0) == Indices{2, 0}));
  // An edge that is never alive is removed, even without common neighbour, and is never a witness.
  BOOST_CHECK(survivors<T>({}, 2).empty());
  BOOST_CHECK(survivors<T>({{0, 1, {}}}, 2).empty());
  BOOST_CHECK(survivors<T>({{0, 1, {{0, inf}}}}, 2).empty());
  BOOST_CHECK(survivors<T>({{0, 1, {{inf, 0}, {0, inf}}}}, 2).empty());
  BOOST_CHECK((survivors<T>({{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 2, {}}}, 2) == Indices{1, 0}));
  BOOST_CHECK((survivors<T>({{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 2, {{0, inf}}}}, 2) == Indices{1, 0}));
  BOOST_CHECK((survivors<T>({{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 2, {{0, 0}}}}, 2) == Indices{1, 0}));
}

// Lifetimes in canonical form are read in place, and the other ones are copied without their useless corners.
BOOST_AUTO_TEST_CASE_TEMPLATE(filtration_domination_lifetimes, T, Scalars) {
  constexpr T inf = detail::packed_storage::positive_infinity<T>();
  const auto check = [](std::size_t p, const std::vector<T>& corners, const std::vector<T>& expected) {
    const auto stored = corners;
    domination::Lifetimes<T> lifetimes(p);
    lifetimes.borrow(corners);
    lifetimes.copy(corners);
    // More copies do not move the previous ones.
    const auto borrowed = lifetimes[0], copied = lifetimes[1];
    for (int i = 0; i < 100; ++i) lifetimes.copy(corners);
    BOOST_REQUIRE_EQUAL(lifetimes.size(), 102);
    BOOST_CHECK(lifetimes[0].data() == borrowed.data() && lifetimes[1].data() == copied.data());
    for (const auto row : {borrowed, copied, lifetimes[101]})
      BOOST_CHECK_EQUAL_COLLECTIONS(row.begin(), row.end(), expected.begin(), expected.end());
    if (!expected.empty()) {
      BOOST_CHECK_EQUAL(borrowed.data() == corners.data(), corners == expected);
      BOOST_CHECK(copied.data() != corners.data());
    }
    BOOST_CHECK(corners == stored);
  };
  // Canonical.
  check(1, {4}, {4});
  check(2, {0, 5, 1, 3, 4, 0}, {0, 5, 1, 3, 4, 0});
  check(3, {0, 5, 0, 0, 6, -1, 1, 0, 9}, {0, 5, 0, 0, 6, -1, 1, 0, 9});
  check(5, {0, 0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 1, 0});
  // Unsorted.
  check(2, {4, 0, 0, 5, 1, 3}, {0, 5, 1, 3, 4, 0});
  check(4, {1, 0, 0, 0, 0, 0, 0, 1}, {0, 0, 0, 1, 1, 0, 0, 0});
  // Repeated or dominated, possibly by a corner that is not the previous one.
  check(1, {4, 2, 3, 2}, {2});
  check(2, {0, 5, 0, 5, 1, 5, 1, 3}, {0, 5, 1, 3});
  check(2, {0, 5, 0, 3}, {0, 3});
  check(3, {0, 5, 0, 1, 0, 9, 2, 5, 0}, {0, 5, 0, 1, 0, 9});
  // Unreachable corners, but not the greatest finite ones.
  const T high = std::is_integral_v<T> ? std::numeric_limits<T>::max() - 1 : std::numeric_limits<T>::max();
  check(1, {inf}, {});
  check(2, {}, {});
  check(2, {0, inf, 1, high}, {1, high});
  check(4, {high, 0, 0, 0, inf, 0, 0, 0}, {high, 0, 0, 0});
}

// The last index of a grid and its length can both stand for +inf, but are ordinary grades: an edge that is only alive
// from there is removed if it is dominated, and kept if it closes a cycle.
BOOST_AUTO_TEST_CASE(filtration_domination_indices_after_the_grid) {
  constexpr int size = 4;
  for (const int last : {size - 1, size}) {
    BOOST_CHECK((survivors<int>({{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 2, {{0, last}}}}, 2) == Indices{1, 0}));
    BOOST_CHECK((survivors<int>({{0, 1, {{0, 0}}}, {0, 2, {{0, 0}}}, {1, 3, {{0, 0}}}, {2, 3, {{0, last}}}}, 2) ==
                 Indices{3, 2, 1, 0}));
  }
}

BOOST_AUTO_TEST_CASE(filtration_domination_exact_int64) {
  // The first three grades, and all vertices, would be equal after a conversion to double.
  using Edges = std::vector<Filtered_edge<std::int64_t>>;
  const auto triangle = [](std::int64_t late) {
    return Edges{{exact, exact + 1, {{exact, exact}}},
                 {exact, exact + 2, {{exact, late}}},
                 {exact + 2, exact + 1, {{exact, exact}}}};
  };
  // The latest edge is tested first, and removed. In double, the three results would be the first one.
  BOOST_CHECK((survivors(triangle(exact), 2) == Indices{1, 0}));
  BOOST_CHECK((survivors(triangle(exact + 1), 2) == Indices{2, 0}));
  BOOST_CHECK((survivors(triangle(exact - 1), 2) == Indices{0, 1}));
  BOOST_CHECK((!is_strongly_dominated<std::int64_t, 2>(
      {{0, 1, {{exact, exact}}}, {0, 2, {{exact, exact + 1}}}, {1, 2, {{exact, exact}}}}, 2, 0)));
  // Extreme IDs and the largest finite grade.
  constexpr auto low = std::numeric_limits<std::int64_t>::min(), high = std::numeric_limits<std::int64_t>::max();
  BOOST_CHECK((survivors(Edges{{high, low, {{high - 1}}}, {0, low, {{high - 1}}}, {high, 0, {{high - 2}}}}, 1) ==
               Indices{1, 2}));
}

BOOST_AUTO_TEST_CASE(filtration_domination_high_dimension) {
  // Only the last of many coordinates matters.
  constexpr std::size_t p = 40;
  std::vector<double> zero(p, 0.), last(p, 0.);
  last.back() = 1.;
  BOOST_CHECK((is_strongly_dominated<double, 0>({{0, 1, {last}}, {0, 2, {zero}}, {1, 2, {zero}}}, p, 0)));
  BOOST_CHECK((!is_strongly_dominated<double, 0>({{0, 1, {zero}}, {0, 2, {zero}}, {1, 2, {last}}}, p, 0)));
  BOOST_CHECK((survivors<double>({{0, 1, {zero}}, {0, 2, {zero}}, {1, 2, {last}}}, p) == Indices{1, 0}));
}

BOOST_AUTO_TEST_CASE(filtration_domination_invalid_input) {
  using Edges = std::vector<Filtered_edge<double>>;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  BOOST_CHECK_THROW(survivors(Edges{{3, 3, {{0, 0}}}}, 2), std::invalid_argument);
  BOOST_CHECK_THROW(survivors(Edges{{0, 1, {{0, 0}}}, {1, 0, {{1, 1}}}}, 2), std::invalid_argument);
  BOOST_CHECK_THROW(survivors(Edges{{0, 1, {{0, nan}}}}, 2), std::invalid_argument);
  BOOST_CHECK_THROW(survivors(Edges{{0, 1, {{}}}}, 0), std::invalid_argument);
  with_view<double>({{0, 1, {{0, 0}}}}, 2, false, [](auto endpoints, Grade_view view) {
    const auto run = [&] { remove_strongly_filtration_dominated_edges<std::int64_t>(endpoints, view); };
    endpoints.push_back(2);
    BOOST_CHECK_THROW(run(), std::invalid_argument);
    endpoints.push_back(3);
    BOOST_CHECK_THROW(run(), std::invalid_argument);
    endpoints.resize(2);
    view.storage = Lifetime_storage::DegreeRips;
    BOOST_CHECK_THROW(run(), std::invalid_argument);
    view.storage = Lifetime_storage::OneCritical;
    view.encoding = Grade_encoding::Indexed;
    BOOST_CHECK_THROW(run(), std::invalid_argument);
  });
  with_view<double>({{0, 1, {{0, 1}, {1, 0}}}}, 2, true, [](const auto& endpoints, const Grade_view& valid) {
    const auto rejects = [&](auto&& change) {
      auto view = valid;
      change(view);
      BOOST_CHECK_THROW(remove_filtration_dominated_edges<std::int64_t>(endpoints, view), std::invalid_argument);
    };
    BOOST_CHECK((remove_filtration_dominated_edges<std::int64_t>(endpoints, valid) == Indices{0}));
    rejects([](Grade_view& view) { view.num_parameters = 0; });
    rejects([](Grade_view& view) { --view.value_count; });
    rejects([](Grade_view& view) { view.value_count -= 2; });
    rejects([](Grade_view& view) { view.values = nullptr; });
    rejects([](Grade_view& view) { view.cell_corner_offsets = {}; });
    rejects([](Grade_view& view) { view.cell_corner_offsets = view.cell_corner_offsets.first(1); });
    rejects([](Grade_view& view) { view.storage = Lifetime_storage::OneCritical; });
  });
  // Also if another corner is already known to be redundant.
  BOOST_CHECK_THROW(survivors(Edges{{0, 1, {{1, 1}, {0, 0}, {0, nan}}}}, 2), std::invalid_argument);
}

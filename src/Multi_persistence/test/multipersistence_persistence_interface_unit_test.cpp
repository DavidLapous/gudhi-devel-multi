/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Hannah Schreiber
 *
 *    Copyright (C) 2024 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

#include <algorithm>
#include <limits>
#include <tuple>
#include <vector>

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE "multi_persistence"
#include <boost/test/unit_test.hpp>

#include <gudhi/Multi_persistence/Persistence_backend.h>
#include <gudhi/Multi_persistence/Persistence_backend_matrix.h>
#include <gudhi/Multi_persistence/Persistence_backend_vineyard.h>
#include <gudhi/Multi_persistence/Persistence_interface_cohomology.h>

using namespace Gudhi::multi_persistence;

namespace {
struct Topology_fixture {
  std::vector<Chain_offset> offsets{0};
  std::vector<Cell_id> faces;
  std::vector<Chain_dimension> dimensions;

  Topology_fixture(std::initializer_list<std::vector<Cell_id>> boundaries,
                   std::initializer_list<Chain_dimension> degrees)
      : dimensions(degrees) {
    for (const auto& boundary : boundaries) {
      faces.insert(faces.end(), boundary.begin(), boundary.end());
      offsets.push_back(faces.size());
    }
  }
  Topology_view view() const { return {offsets, faces, dimensions}; }
};

// Every bundled variant, each paired with the typed factory compiling exactly that variant.
struct Variant : Backend_options {
  Backend_factory factory;
};
template <Column_policy Column>
void add_matrix_variants(std::vector<Variant>& result) {
  result.push_back(
      {{Backend_kind::Matrix, Matrix_form::R, Column, false}, make_matrix_persistence_backend<Column, Matrix_form::R>});
  result.push_back({{Backend_kind::Matrix, Matrix_form::RU, Column, false},
                    make_matrix_persistence_backend<Column, Matrix_form::RU>});
  result.push_back({{Backend_kind::Matrix, Matrix_form::RU, Column, true},
                    make_vineyard_persistence_backend<Column, Matrix_form::RU>});
  result.push_back({{Backend_kind::Matrix, Matrix_form::Chain, Column, false},
                    make_matrix_persistence_backend<Column, Matrix_form::Chain>});
  result.push_back({{Backend_kind::Matrix, Matrix_form::Chain, Column, true},
                    make_vineyard_persistence_backend<Column, Matrix_form::Chain>});
}
std::vector<Variant> variants() {
  std::vector<Variant> result;
  add_matrix_variants<Column_policy::UnorderedSet>(result);
  add_matrix_variants<Column_policy::Vector>(result);
  add_matrix_variants<Column_policy::IntrusiveSet>(result);
  result.push_back({{Backend_kind::Cohomology, Matrix_form::RU, Column_policy::UnorderedSet, false},
                    make_cohomology_persistence_backend});
  return result;
}
std::unique_ptr<Persistence_backend> make_backend(const Variant& variant) { return variant.factory(variant); }

using Pair_key = std::tuple<Cell_id, Cell_id, bool, Chain_dimension>;
std::vector<Pair_key> pair_keys(const std::vector<Endpoint_pair>& pairs) {
  std::vector<Pair_key> keys;
  for (const auto& pair : pairs) keys.emplace_back(pair.birth, pair.death, pair.essential, pair.dimension);
  std::sort(keys.begin(), keys.end());
  return keys;
}

Topology_fixture build_topology() {
  return {{{}, {0, 5}, {}, {}, {}, {}, {0, 4}, {5, 3}, {5, 4}, {2, 3}, {2, 4}, {3, 4}, {1, 6, 8}, {9, 10, 11}},
          {0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2}};
}

std::vector<Cell_id> sorted_cycle(std::vector<Cell_id> cycle) {
  std::sort(cycle.begin(), cycle.end());
  return cycle;
}
}  // namespace

BOOST_AUTO_TEST_CASE(all_bundled_algorithms_and_initialized_clones) {
  auto topology = build_topology();
  const Cell_id missing = std::numeric_limits<Cell_id>::max();
  const std::vector<double> values{0, 7, 2, 3, 4, 1, 5, 11, 6, 10, 8, 9, 12, 13};
  const std::vector<Cell_id> permutation{0, 5, 2, 3, 4, 6, 8, 1, 10, 11, 9, 7, 12, 13};
  std::vector<Pair_key> expected{{0, missing, true, 0}, {1, 12, false, 1}, {2, 10, false, 0},     {3, 11, false, 0},
                                 {4, 6, false, 0},      {5, 8, false, 0},  {7, missing, true, 1}, {9, 13, false, 1}};
  std::sort(expected.begin(), expected.end());
  for (const auto& options : variants()) {
    auto backend = make_backend(options);
    BOOST_CHECK(!backend->initialized());
    BOOST_CHECK(!backend->clone()->initialized());
    BOOST_CHECK_THROW(backend->update(values, false), std::logic_error);
    backend->initialize(topology.view(), values, false);
    BOOST_CHECK(backend->initialized());
    BOOST_CHECK(backend->current_order() == permutation);
    BOOST_CHECK(pair_keys(backend->pairs()) == expected);
    auto clone = backend->clone();
    BOOST_CHECK(clone->initialized());
    BOOST_CHECK(clone->current_order() == permutation);
    BOOST_CHECK(pair_keys(clone->pairs()) == expected);
    BOOST_CHECK_EQUAL(backend->has_representatives(),
                      options.kind == Backend_kind::Matrix && options.matrix != Matrix_form::R);
    if (!backend->has_representatives()) {
      BOOST_CHECK_THROW(backend->representative_cycle(0, true), std::logic_error);
      BOOST_CHECK_THROW(backend->representative_cycles(true), std::logic_error);
      continue;
    }
    BOOST_CHECK_THROW(backend->representative_cycle(0, false), std::logic_error);
    const std::vector<std::vector<Cell_id>> expected_cycles{{0},    {0, 5},    {0, 2},      {0, 3},
                                                            {0, 4}, {1, 6, 8}, {9, 10, 11}, {7, 8, 11}};
    const auto cycles = backend->representative_cycles(true);
    BOOST_REQUIRE_EQUAL(cycles.size(), expected_cycles.size());
    for (std::size_t slot = 0; slot < cycles.size(); ++slot) {
      BOOST_CHECK(sorted_cycle(cycles[slot]) == expected_cycles[slot]);
      BOOST_CHECK(sorted_cycle(backend->representative_cycle(slot, false)) == expected_cycles[slot]);
    }
    auto cached_clone = backend->clone();
    BOOST_CHECK(cached_clone->representative_cycles(false) == cycles);
    backend->update(values, false);
    BOOST_CHECK_THROW(backend->representative_cycle(0, false), std::logic_error);
    BOOST_CHECK(cached_clone->representative_cycles(false) == cycles);
  }
}

BOOST_AUTO_TEST_CASE(vineyard_slots_strict_ties_and_divergent_clones) {
  Topology_fixture topology{{{}, {}}, {0, 0}};
  const std::vector<double> initial{0, 1}, crossing{1, 0}, tied{0, 0};
  for (auto options : variants()) {
    if (!options.vineyard) continue;
    auto backend = make_backend(options);
    backend->initialize(topology.view(), initial, false);
    const auto before = backend->pairs();
    auto clone = backend->clone();
    backend->update(crossing, false);
    const auto after = backend->pairs();
    BOOST_REQUIRE_EQUAL(after.size(), 2);
    BOOST_CHECK_EQUAL(after[0].bar_id, before[0].bar_id);
    BOOST_CHECK_EQUAL(after[1].bar_id, before[1].bar_id);
    BOOST_CHECK(backend->current_order() == std::vector<Cell_id>({1, 0}));
    backend->update(tied, false);
    BOOST_CHECK(backend->current_order() == std::vector<Cell_id>({1, 0}));
    BOOST_CHECK(clone->current_order() == std::vector<Cell_id>({0, 1}));
    BOOST_CHECK(pair_keys(clone->pairs()) == pair_keys(before));
    const auto cycles = backend->representative_cycles(true);
    BOOST_CHECK(backend->representative_cycles(false) == cycles);
    auto cached = backend->clone();
    BOOST_CHECK(cached->representative_cycles(false) == cycles);
  }
}

BOOST_AUTO_TEST_CASE(prepared_orders_sparse_degrees_and_lifecycle_admission) {
  Topology_fixture topology{{{}, {}, {0, 1}, {}}, {1000000000, 1000000000, 1000000001, 2000000000}};
  const std::vector<Cell_id> order{0, 1, 2, 3}, groups{0, 0, 1, 2};
  const std::vector<Pair_key> expected{{0, std::numeric_limits<Cell_id>::max(), true, 1000000000},
                                       {1, 2, false, 1000000000},
                                       {3, std::numeric_limits<Cell_id>::max(), true, 2000000000}};
  for (const auto& options : variants()) {
    auto backend = make_backend(options);
    backend->reduce(topology.view(), {order, groups});
    BOOST_CHECK(pair_keys(backend->pairs()) == expected);
    if (backend->has_representatives()) {
      BOOST_CHECK_EQUAL(backend->representative_cycles(true, 2000000000).size(), 1);
      BOOST_CHECK_EQUAL(backend->representative_cycles(true, 123456789).size(), 0);
    }
    const std::vector<Cell_id> duplicate{0, 0, 2, 3}, backwards_groups{0, 1, 0, 2};
    const std::vector<Cell_id> boundary_after{2, 0, 1, 3}, bad_tie{1, 0, 2, 3};
    BOOST_CHECK_THROW(backend->reduce(topology.view(), {duplicate, groups}), std::invalid_argument);
    BOOST_CHECK_THROW(backend->reduce(topology.view(), {order, backwards_groups}), std::invalid_argument);
    BOOST_CHECK_THROW(backend->reduce(topology.view(), {boundary_after, groups}), std::invalid_argument);
    BOOST_CHECK_THROW(backend->reduce(topology.view(), {bad_tie, groups}), std::invalid_argument);
    // Rejected scratch validation must not invalidate retained pair/cycle slots.
    BOOST_CHECK(pair_keys(backend->pairs()) == expected);
    const std::vector<Cell_id> subset{0, 1, 2}, subset_groups{0, 0, 1};
    if (options.vineyard) {
      BOOST_CHECK_THROW(backend->reduce(topology.view(), {subset, subset_groups}), std::invalid_argument);
      auto fresh = make_backend(options);
      fresh->reduce(topology.view(), {subset, subset_groups});
      BOOST_CHECK_EQUAL(fresh->pairs().size(), 2);
    } else {
      backend->reduce(topology.view(), {subset, subset_groups});
      BOOST_CHECK_EQUAL(backend->pairs().size(), 2);
    }
  }
}

BOOST_AUTO_TEST_CASE(cohomology_copy_move_and_cross_snapshot_assignments) {
  Topology_fixture first{{{}, {}, {0, 1}}, {0, 0, 1}}, second{{{}}, {1000000000}};
  const std::vector<double> initial{0, 1, 2}, crossing{1, 0, 2}, single{0};
  Persistence_interface_cohomology fresh, fresh_copy(fresh), fresh_move(std::move(fresh_copy));
  BOOST_CHECK(!fresh_move.initialized());
  Persistence_interface_cohomology source;
  source.initialize(first.view(), initial, false);
  const auto expected = pair_keys(source.pairs());
  Persistence_interface_cohomology copy(source), moved(std::move(copy));
  BOOST_CHECK(!copy.initialized());
  BOOST_CHECK(pair_keys(moved.pairs()) == expected);
  Persistence_interface_cohomology assigned;
  assigned.initialize(second.view(), single, false);
  assigned = source;
  assigned = assigned;
  assigned.update(crossing, false);
  BOOST_CHECK(pair_keys(source.pairs()) == expected);
  source = std::move(source);
  BOOST_CHECK(pair_keys(source.pairs()) == expected);
  source = std::move(assigned);
  BOOST_CHECK(!assigned.initialized());
  source.update(initial, false);
  BOOST_CHECK(pair_keys(source.pairs()) == expected);
  moved.initialize(second.view(), single, false);
  source = moved;
  moved = Persistence_interface_cohomology{};
  source.update(single, false);
  BOOST_REQUIRE_EQUAL(source.pairs().size(), 1);
  BOOST_CHECK_EQUAL(source.pairs()[0].dimension, 1000000000);
}

BOOST_AUTO_TEST_CASE(empty_infinities_and_explicit_capability_errors) {
  Topology_fixture empty{{}, {}}, vertex{{{}}, {0}};
  const std::vector<double> no_values{}, infinite{std::numeric_limits<double>::infinity()};
  for (const auto& options : variants()) {
    auto backend = make_backend(options);
    backend->initialize(empty.view(), no_values, true);
    BOOST_CHECK(backend->initialized());
    BOOST_CHECK(backend->pairs().empty());
    BOOST_CHECK(backend->clone()->initialized());
    backend->initialize(vertex.view(), infinite, true);
    // Scalar vineyard retains the historical ignoreInf-is-ignored contract.
    BOOST_CHECK_EQUAL(backend->pairs().size(), options.vineyard ? 1 : 0);
    const std::vector<double> nan{std::numeric_limits<double>::quiet_NaN()};
    BOOST_CHECK_THROW(backend->update(nan, false), std::invalid_argument);
    BOOST_CHECK_THROW(backend->update(no_values, false), std::invalid_argument);
  }
  BOOST_CHECK_EQUAL(variants().size(), 16);
  // Typed factories reject the historical invalid options and any options describing another variant.
  BOOST_CHECK_THROW(
      (make_matrix_persistence_backend<Column_policy::UnorderedSet, Matrix_form::RU>({Backend_kind::Graph})),
      std::invalid_argument);
  BOOST_CHECK_THROW(make_cohomology_persistence_backend({Backend_kind::Graph}), std::invalid_argument);
  BOOST_CHECK_THROW((make_matrix_persistence_backend<Column_policy::Vector, Matrix_form::R>(
                        {Backend_kind::Matrix, Matrix_form::R, Column_policy::Vector, true})),
                    std::invalid_argument);
  BOOST_CHECK_THROW((make_vineyard_persistence_backend<Column_policy::Vector, Matrix_form::RU>(
                        {Backend_kind::Matrix, Matrix_form::R, Column_policy::Vector, true})),
                    std::invalid_argument);
  BOOST_CHECK_THROW(
      make_cohomology_persistence_backend({Backend_kind::Cohomology, Matrix_form::RU, Column_policy::Vector, true}),
      std::invalid_argument);
  BOOST_CHECK_THROW((make_matrix_persistence_backend<Column_policy::Vector, Matrix_form::RU>(
                        {Backend_kind::Matrix, Matrix_form::RU, Column_policy::UnorderedSet, false})),
                    std::invalid_argument);
  BOOST_CHECK_THROW((make_matrix_persistence_backend<Column_policy::Vector, Matrix_form::RU>(
                        {Backend_kind::Matrix, Matrix_form::Chain, Column_policy::Vector, false})),
                    std::invalid_argument);
  BOOST_CHECK_THROW((make_vineyard_persistence_backend<Column_policy::Vector, Matrix_form::RU>(
                        {Backend_kind::Matrix, Matrix_form::RU, Column_policy::Vector, false})),
                    std::invalid_argument);
  BOOST_CHECK_THROW((make_matrix_persistence_backend<Column_policy::Vector, Matrix_form::RU>(
                        {Backend_kind::Cohomology, Matrix_form::RU, Column_policy::Vector, false})),
                    std::invalid_argument);
  // The cohomology factory ignores the matrix form and column policy, as the runtime selection did.
  BOOST_CHECK(
      make_cohomology_persistence_backend({Backend_kind::Cohomology, Matrix_form::R, Column_policy::Vector, false}));
}

BOOST_AUTO_TEST_CASE(active_scalar_arrivals_clones_and_prepared_to_scalar_transition) {
  Topology_fixture topology{{{}, {}, {}, {}, {0, 2}}, {0, 0, 0, 0, 1}};
  const double infinity = std::numeric_limits<double>::infinity();
  const std::vector<double> initial{-infinity, infinity, 0, 1, 2};
  const std::vector<double> crossing{-infinity, infinity, 1, 0, 2};
  const std::vector<double> tied{-infinity, infinity, 0, 0, 2};
  const std::vector<double> changed{-infinity, 0, 0, 0, 2};
  const std::vector<Cell_id> active{0, 2, 3, 4}, groups{0, 1, 2, 3};
  for (const auto& options : variants()) {
    auto backend = make_backend(options);
    backend->reduce_values(topology.view(), initial);
    BOOST_CHECK(backend->current_order() == active);
    const auto before = backend->pairs();
    for (const auto& pair : before) {
      BOOST_CHECK_NE(pair.birth, 1);
      if (!pair.essential) BOOST_CHECK_NE(pair.death, 1);
    }
    auto clone = backend->clone();
    backend->reduce_values(topology.view(), crossing);
    BOOST_CHECK(backend->current_order() == std::vector<Cell_id>({0, 3, 2, 4}));
    backend->reduce_values(topology.view(), tied);
    BOOST_CHECK(backend->current_order() == (options.vineyard ? std::vector<Cell_id>({0, 3, 2, 4}) : active));
    BOOST_CHECK(clone->current_order() == active);
    BOOST_CHECK(pair_keys(clone->pairs()) == pair_keys(before));
    clone->reduce_values(topology.view(), initial);
    if (options.vineyard) {
      auto prepared = make_backend(options);
      prepared->reduce(topology.view(), {active, groups});
      prepared->reduce_values(topology.view(), crossing);
      prepared->reduce_values(topology.view(), tied);
      BOOST_CHECK(prepared->current_order() == std::vector<Cell_id>({0, 3, 2, 4}));
      const auto retained = prepared->pairs();
      BOOST_CHECK_THROW(prepared->reduce_values(topology.view(), changed), std::invalid_argument);
      BOOST_CHECK(pair_keys(prepared->pairs()) == pair_keys(retained));
      auto fresh = make_backend(options);
      fresh->reduce_values(topology.view(), changed);
      BOOST_CHECK_EQUAL(fresh->current_order().size(), topology.dimensions.size());
    } else {
      backend->reduce_values(topology.view(), changed);
      BOOST_CHECK_EQUAL(backend->current_order().size(), topology.dimensions.size());
    }
  }
}

BOOST_AUTO_TEST_CASE(nonzero_adjacent_differential_composition_is_rejected) {
  Topology_fixture invalid{{{}, {}, {0, 1}, {2}}, {0, 0, 1, 2}};
  const std::vector<double> arrivals{0, 0, 1, 2};
  const std::vector<Cell_id> order{0, 1, 2, 3};
  const std::vector<Slice_rank> groups{0, 0, 1, 2};
  for (const auto& options : variants()) {
    auto initialized = make_backend(options);
    BOOST_CHECK_THROW(initialized->initialize(invalid.view(), arrivals, false), std::invalid_argument);
    auto scalar = make_backend(options);
    BOOST_CHECK_THROW(scalar->reduce_values(invalid.view(), arrivals), std::invalid_argument);
    auto prepared = make_backend(options);
    BOOST_CHECK_THROW(prepared->reduce(invalid.view(), {order, groups}), std::invalid_argument);
  }
}

BOOST_AUTO_TEST_CASE(present_mask_excludes_empty_lifetimes_without_conflating_infinity) {
  Topology_fixture vertices{{{}, {}, {}, {}}, {0, 0, 0, 0}};
  const double infinity = std::numeric_limits<double>::infinity();
  const std::vector<double> initial{infinity, 0, 1, infinity};
  const std::vector<double> crossing{infinity, 1, 0, infinity}, tied{infinity, 0, 0, infinity};
  const std::vector<std::uint8_t> present{0, 1, 1, 1}, bad_width{1, 1}, bad_value{0, 1, 2, 1};
  Topology_fixture edge{{{}, {}, {0, 1}}, {0, 0, 1}};
  const std::vector<double> edge_values{0, 0, 1};
  const std::vector<std::uint8_t> missing_face{0, 1, 1}, absent_edge{0, 1, 0};
  for (const auto& options : variants()) {
    auto backend = make_backend(options);
    backend->initialize(vertices.view(), initial, false, present);
    BOOST_CHECK(backend->current_order() == std::vector<Cell_id>({1, 2, 3}));
    BOOST_CHECK_EQUAL(backend->pairs().size(), 3);
    auto clone = backend->clone();
    backend->update(crossing, false, present);
    backend->update(tied, false, present);
    BOOST_CHECK(backend->current_order() ==
                (options.vineyard ? std::vector<Cell_id>({2, 1, 3}) : std::vector<Cell_id>({1, 2, 3})));
    BOOST_CHECK(clone->current_order() == std::vector<Cell_id>({1, 2, 3}));
    const auto retained = pair_keys(backend->pairs());
    BOOST_CHECK_THROW(backend->update(tied, false, bad_width), std::invalid_argument);
    BOOST_CHECK_THROW(backend->update(tied, false, bad_value), std::invalid_argument);
    BOOST_CHECK(pair_keys(backend->pairs()) == retained);
    backend->update(tied, true, present);
    BOOST_CHECK_EQUAL(backend->pairs().size(), options.vineyard ? 3 : 2);
    backend->initialize(vertices.view(), initial, false);
    BOOST_CHECK_EQUAL(backend->pairs().size(), 4);
    auto closure = make_backend(options);
    BOOST_CHECK_THROW(closure->initialize(edge.view(), edge_values, false, missing_face), std::invalid_argument);
    closure->initialize(edge.view(), edge_values, false, absent_edge);
    BOOST_CHECK(closure->current_order() == std::vector<Cell_id>({1}));
  }
}

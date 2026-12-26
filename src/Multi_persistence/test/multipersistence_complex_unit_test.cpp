/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Hannah Schreiber
 *
 *    Copyright (C) 2025 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <numeric>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE "multi_persistence"
#include <boost/test/unit_test.hpp>
#include <boost/mpl/list.hpp>

#include "runtime_test_fixtures.h"
#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_filtration/Nested_array_filtration.h>
#include <gudhi/Multi_parameter_filtration_value.h>

using Gudhi::multi_filtration::Flat_array_filtration;
using Gudhi::multi_filtration::Multi_parameter_filtration_value;
using Gudhi::multi_filtration::Nested_array_filtration;
using Gudhi::multi_persistence::Multi_parameter_filtered_complex;

using I = std::uint32_t;
using D = int;

using list_of_tested_variants =
    boost::mpl::list<Multi_parameter_filtration_value<Flat_array_filtration<double>>,
                     Multi_parameter_filtration_value<Nested_array_filtration<double>>,
                     Multi_parameter_filtration_value<Flat_array_filtration<std::int32_t>>,
                     Multi_parameter_filtration_value<Nested_array_filtration<std::int32_t>>,
                     Multi_parameter_filtration_value<Flat_array_filtration<std::int64_t>>,
                     Multi_parameter_filtration_value<Nested_array_filtration<std::int64_t>>,
                     Multi_parameter_filtration_value<Flat_array_filtration<float>>,
                     Multi_parameter_filtration_value<Nested_array_filtration<float>>>;

BOOST_AUTO_TEST_CASE_TEMPLATE(multi_complex_constructors, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using T = typename Fil::value_type;
  using ini = std::initializer_list<T>;

  Multi_parameter_filtered_complex emptyC;
  BOOST_CHECK_EQUAL(emptyC.get_number_of_cycle_generators(), 0);
  BOOST_CHECK_EQUAL(emptyC.num_parameters(), 0);
  BOOST_CHECK(emptyC.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(emptyC).size(), 0);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(emptyC).size(), 0);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(emptyC).size(), 0);
  BOOST_CHECK_EQUAL(emptyC.get_max_dimension(), -1);

  BC bc = {{}, {}, {}, {0, 1}, {0, 2}, {3, 4}};
  DC dc = {0, 0, 0, 1, 1, 2};
  FC fc = {ini{0, 1, 2}, ini{0, 1, 2}, ini{0, 1, 2}, ini{3, 4, 5}, ini{3, 4, 5}, ini{6, 7, 8}};

  Multi_parameter_filtered_complex copyC = runtime_test::complex<Fil>(bc, dc, fc);
  BOOST_CHECK_EQUAL(copyC.get_number_of_cycle_generators(), 6);
  BOOST_CHECK_EQUAL(copyC.num_parameters(), 3);
  BOOST_CHECK(copyC.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(copyC).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(copyC).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(copyC).size(), 6);
  BOOST_CHECK_EQUAL(copyC.get_max_dimension(), 2);
  // BOOST_CHECK_EQUAL(copyC.get_dimension(0), 0);
  // BOOST_CHECK_EQUAL(copyC.get_dimension(1), 0);
  // BOOST_CHECK_EQUAL(copyC.get_dimension(2), 0);
  // BOOST_CHECK_EQUAL(copyC.get_dimension(3), 1);
  // BOOST_CHECK_EQUAL(copyC.get_dimension(4), 1);
  // BOOST_CHECK_EQUAL(copyC.get_dimension(5), 2);

  bc = {{}, {}, {0, 1}, {}, {0, 3}, {2, 4}};
  dc = {0, 0, 1, 0, 1, 2};
  fc = {ini{0, 1, 2}, ini{0, 1, 2}, ini{3, 4, 5}, ini{0, 1, 2}, ini{3, 4, 5}, ini{6, 7, 8}};

  Multi_parameter_filtered_complex moveC = runtime_test::complex<Fil>(bc, dc, fc);
  BOOST_CHECK_EQUAL(moveC.get_number_of_cycle_generators(), 6);
  BOOST_CHECK_EQUAL(moveC.num_parameters(), 3);
  BOOST_CHECK(!moveC.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(moveC).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(moveC).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(moveC).size(), 6);
  BOOST_CHECK_EQUAL(moveC.get_max_dimension(), 2);
  // BOOST_CHECK_EQUAL(moveC.get_dimension(0), 0);
  // BOOST_CHECK_EQUAL(moveC.get_dimension(1), 0);
  // BOOST_CHECK_EQUAL(moveC.get_dimension(2), 1);
  // BOOST_CHECK_EQUAL(moveC.get_dimension(3), 0);
  // BOOST_CHECK_EQUAL(moveC.get_dimension(4), 1);
  // BOOST_CHECK_EQUAL(moveC.get_dimension(5), 2);

  std::array<std::vector<I>, 6> bc2 = {std::vector<I>{},     std::vector<I>{},     std::vector<I>{},
                                       std::vector<I>{0, 1}, std::vector<I>{0, 2}, std::vector<I>{3, 4}};
  std::vector<std::vector<T>> fc20 = {{0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {3, 4, 5}, {3, 4, 5}, {6, 7, 8}};
  std::vector<std::vector<std::vector<T>>> fc21 = {{{0, 1, 2}, {1, 2, 3}},
                                                   {{0, 1, 2}, {0, 3, 1}},
                                                   {{0, 1, 2}},
                                                   {{3, 4, 5}, {1, 5, 2}},
                                                   {{3, 4, 5}, {1, 5, 2}, {4, 1, 9}},
                                                   {{6, 7, 8}, {5, 6, 7}}};

  Multi_parameter_filtered_complex any1(bc2, runtime_test::Dimensions{0, 0, 0, 1, 1, 2}, fc20);
  BOOST_CHECK_EQUAL(any1.get_number_of_cycle_generators(), 6);
  BOOST_CHECK_EQUAL(any1.num_parameters(), 3);
  BOOST_CHECK(any1.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1)[0].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1)[1].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1)[2].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1)[3].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1)[4].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any1)[5].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(any1).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(any1).size(), 6);
  BOOST_CHECK_EQUAL(any1.get_max_dimension(), 2);

  std::vector<Fil> normalized;
  for (const auto& corners : fc21) {
    auto filtration = Fil::inf(3);
    for (const auto& corner : corners) filtration.add_generator(corner);
    normalized.push_back(std::move(filtration));
  }
  Multi_parameter_filtered_complex any2 =
      runtime_test::complex<Fil>(bc2, runtime_test::Dimensions{0, 0, 0, 1, 1, 2}, normalized);
  BOOST_CHECK_EQUAL(any2.get_number_of_cycle_generators(), 6);
  BOOST_CHECK_EQUAL(any2.num_parameters(), 3);
  BOOST_CHECK(any2.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2)[0].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2)[1].num_generators(), 2);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2)[2].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2)[3].num_generators(), 2);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2)[4].num_generators(), 3);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(any2)[5].num_generators(), 1);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(any2).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(any2).size(), 6);
  BOOST_CHECK_EQUAL(any2.get_max_dimension(), 2);

  const BC emptyBoundaries = {{}, {}};
  const DC vertexDimensions = {0, 0};
  using NestedInput = std::vector<std::vector<std::vector<T>>>;
  const NestedInput firstEmpty = {{}, {{2, 3, 4}}};
  Complex inferred(emptyBoundaries, vertexDimensions, firstEmpty);
  BOOST_REQUIRE_EQUAL(runtime_test::values<Fil>(inferred).size(), 2);
  BOOST_CHECK_EQUAL(inferred.get_number_of_parameters(), 3);
  // An empty corner set is absence, not a corner at (+Inf, +Inf, +Inf).
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(inferred)[0].num_generators(), 0);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(inferred)[0].num_parameters(), 3);
  BOOST_CHECK(inferred.has_empty_lifetime(0));
  BOOST_CHECK(!inferred.has_empty_lifetime(1));
  BOOST_REQUIRE_EQUAL(inferred.present_cells().size(), 2);
  BOOST_CHECK_EQUAL(inferred.present_cells()[0], 0);
  BOOST_CHECK_EQUAL(inferred.present_cells()[1], 1);
  BOOST_CHECK(runtime_test::values<Fil>(inferred)[1] == Fil(ini{2, 3, 4}));
  BOOST_CHECK(runtime_test::boundaries(inferred) == emptyBoundaries);
  BOOST_CHECK(runtime_test::dimensions(inferred) == vertexDimensions);

  const NestedInput allEmpty(2);
  Complex typedEmpty(emptyBoundaries, vertexDimensions, allEmpty, 3);
  BOOST_REQUIRE_EQUAL(runtime_test::values<Fil>(typedEmpty).size(), 2);
  BOOST_CHECK_EQUAL(typedEmpty.get_number_of_parameters(), 3);
  for (I cell = 0; cell < 2; ++cell) {
    BOOST_CHECK_EQUAL(runtime_test::values<Fil>(typedEmpty)[cell].num_generators(), 0);
    BOOST_CHECK_EQUAL(runtime_test::values<Fil>(typedEmpty)[cell].num_parameters(), 3);
    BOOST_CHECK(typedEmpty.has_empty_lifetime(cell));
  }
  BOOST_REQUIRE_EQUAL(typedEmpty.present_cells().size(), 2);
  BOOST_CHECK_EQUAL(typedEmpty.present_cells()[0], 0);
  BOOST_CHECK_EQUAL(typedEmpty.present_cells()[1], 0);

  // Finite caller-provided arrivals must not activate absent cells.
  Gudhi::multi_persistence::Slicer inferredQuery(inferred);
  inferredQuery.set_slice({0, 7});
  inferredQuery.initialize_persistence_computation();
  BOOST_CHECK(inferredQuery.get_current_order() == (std::vector<I>{1}));
  BOOST_CHECK(inferredQuery.get_flat_barcode() ==
              (std::vector<std::array<double, 2>>{{7, std::numeric_limits<double>::infinity()}}));
  Gudhi::multi_persistence::Slicer emptyQuery(typedEmpty);
  emptyQuery.set_slice({0, 7});
  emptyQuery.initialize_persistence_computation();
  BOOST_CHECK(emptyQuery.get_current_order().empty());
  BOOST_CHECK(emptyQuery.get_flat_barcode().empty());

  // Preserve a nonempty +Inf corner separately from an empty lifetime.
  const NestedInput infiniteCorner = {{}, {{Fil::T_inf, Fil::T_inf, Fil::T_inf}}};
  const Complex withInfinity(emptyBoundaries, vertexDimensions, infiniteCorner);
  BOOST_CHECK(withInfinity.has_empty_lifetime(0));
  BOOST_CHECK(!withInfinity.has_empty_lifetime(1));
  BOOST_CHECK(runtime_test::values<Fil>(withInfinity)[1] == Fil::inf(3));
  Gudhi::multi_persistence::Slicer infinityQuery(withInfinity);
  infinityQuery.set_slice({0, 7});
  infinityQuery.initialize_persistence_computation();
  BOOST_CHECK(infinityQuery.get_current_order() == (std::vector<I>{1}));
  BOOST_CHECK(infinityQuery.get_flat_barcode() == inferredQuery.get_flat_barcode());
  Complex emptyContainer(BC{}, DC{}, NestedInput{}, 3);
  BOOST_CHECK_EQUAL(emptyContainer.get_number_of_parameters(), 0);
  BOOST_CHECK(runtime_test::values<Fil>(emptyContainer).empty());

  const NestedInput mismatched = {{}, {{1, 2}, {2, 3, 4}}};
  BOOST_CHECK_THROW(Complex(emptyBoundaries, vertexDimensions, mismatched), std::invalid_argument);
  const NestedInput zeroCorner = {{}, {{1, 2}, {}}};
  BOOST_CHECK_THROW(Complex(emptyBoundaries, vertexDimensions, zeroCorner), std::invalid_argument);

  Multi_parameter_filtered_complex copyCC = copyC.astype(Gudhi::multi_persistence::Grade_scalar::Int64);
  BOOST_CHECK_EQUAL(copyCC.get_number_of_cycle_generators(), 6);
  BOOST_CHECK_EQUAL(copyCC.num_parameters(), 3);
  BOOST_CHECK(copyCC.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(copyCC).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(copyCC).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(copyCC).size(), 6);
  BOOST_CHECK_EQUAL(copyCC.get_max_dimension(), 2);
  // BOOST_CHECK_EQUAL(copyCC.get_dimension(0), 0);
  // BOOST_CHECK_EQUAL(copyCC.get_dimension(1), 0);
  // BOOST_CHECK_EQUAL(copyCC.get_dimension(2), 0);
  // BOOST_CHECK_EQUAL(copyCC.get_dimension(3), 1);
  // BOOST_CHECK_EQUAL(copyCC.get_dimension(4), 1);
  // BOOST_CHECK_EQUAL(copyCC.get_dimension(5), 2);

  Multi_parameter_filtered_complex copyCC2 = copyC.astype(Gudhi::multi_persistence::Grade_scalar::Int64);
  BOOST_CHECK_EQUAL(copyCC2.get_number_of_cycle_generators(), 6);
  BOOST_CHECK_EQUAL(copyCC2.num_parameters(), 3);
  BOOST_CHECK(copyCC2.is_ordered_by_dimension());
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(copyCC2).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::dimensions(copyCC2).size(), 6);
  BOOST_CHECK_EQUAL(runtime_test::boundaries(copyCC2).size(), 6);
  BOOST_CHECK_EQUAL(copyCC2.get_max_dimension(), 2);
  // BOOST_CHECK_EQUAL(copyCC2.get_dimension(0), 0);
  // BOOST_CHECK_EQUAL(copyCC2.get_dimension(1), 0);
  // BOOST_CHECK_EQUAL(copyCC2.get_dimension(2), 0);
  // BOOST_CHECK_EQUAL(copyCC2.get_dimension(3), 1);
  // BOOST_CHECK_EQUAL(copyCC2.get_dimension(4), 1);
  // BOOST_CHECK_EQUAL(copyCC2.get_dimension(5), 2);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(multi_complex_sorts, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using Index = typename Complex::Index;
  using ini = std::initializer_list<typename Fil::value_type>;

  BC bc = {{2, 6}, {}, {1, 3}, {}, {}, {0}, {1, 4}};
  DC dc = {2, 0, 1, 0, 0, 3, 1};
  FC fc = {ini{3, 4, 5}, ini{0, 1, 2}, ini{0, 2, 2}, ini{0, 2, 1}, ini{1, 2, 3}, ini{6, 4, 5}, ini{1, 3, 3}};

  Multi_parameter_filtered_complex cpx = runtime_test::complex<Fil>(bc, dc, fc);
  BOOST_CHECK(!cpx.is_ordered_by_dimension());

  bc = {{}, {}, {}, {0, 1}, {1, 2}, {3, 4}, {5}};
  dc = {0, 0, 0, 1, 1, 2, 3};
  fc = {ini{0, 2, 1}, ini{0, 1, 2}, ini{1, 2, 3}, ini{0, 2, 2}, ini{1, 3, 3}, ini{3, 4, 5}, ini{6, 4, 5}};

  Multi_parameter_filtered_complex byDimC(cpx);
  byDimC = byDimC.colex().complex;
  BOOST_CHECK(byDimC.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(byDimC) == bc);
  BOOST_CHECK(runtime_test::dimensions(byDimC) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(byDimC) == fc);

  bc = {{}, {}, {0, 1}, {}, {0, 3}, {2, 4}, {5}};
  dc = {0, 0, 1, 0, 1, 2, 3};
  fc = {ini{0, 1, 2}, ini{0, 2, 1}, ini{0, 2, 2}, ini{1, 2, 3}, ini{1, 3, 3}, ini{3, 4, 5}, ini{6, 4, 5}};

  Multi_parameter_filtered_complex lexC(cpx);
  const auto filtrationValues = runtime_test::values<Fil>(lexC);
  std::vector<Index> order(lexC.num_cells());
  std::iota(order.begin(), order.end(), Index{0});
  std::sort(order.begin(), order.end(), [&](Index i, Index j) {
    return is_strict_less_than_lexicographically(filtrationValues[i], filtrationValues[j]);
  });
  lexC = lexC.permute(order).complex;
  BOOST_CHECK(!lexC.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(lexC) == bc);
  BOOST_CHECK(runtime_test::dimensions(lexC) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(lexC) == fc);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(multi_complex_other, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using Index = typename Complex::Index;
  using ini = std::initializer_list<typename Fil::value_type>;

  BC bc = {{}, {}, {}, {0, 1}, {1, 2}, {3, 4}, {5}};
  DC dc = {0, 0, 0, 1, 1, 2, 3};
  FC fc = {ini{0, 2, 1}, ini{0, 1, 2}, ini{1, 2, 3}, ini{0, 2, 2}, ini{1, 3, 3}, ini{3, 4, 5}, ini{6, 4, 5}};

  Multi_parameter_filtered_complex cpx = runtime_test::complex<Fil>(bc, dc, fc);
  Multi_parameter_filtered_complex cpxToGrid = runtime_test::complex<Fil>(bc, dc, fc);
  Multi_parameter_filtered_complex cpxToGridCoord = runtime_test::complex<Fil>(bc, dc, fc);

  std::vector<std::vector<double>> grid = {{0, 2, 4, 8}, {0, 3, 6, 9}, {0, 4, 8, 16}};
  fc = {ini{0, 3, 0}, ini{0, 0, 4}, ini{2, 3, 4}, ini{0, 3, 4}, ini{2, 3, 4}, ini{4, 3, 4}, ini{8, 3, 4}};

  cpxToGrid = cpxToGrid.coarsen(grid, false);
  BOOST_CHECK(cpxToGrid.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(cpxToGrid) == bc);
  BOOST_CHECK(runtime_test::dimensions(cpxToGrid) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(cpxToGrid) == fc);
  BOOST_CHECK_EQUAL(cpxToGrid.get_max_dimension(), 3);

  fc = {ini{0, 1, 0}, ini{0, 0, 1}, ini{1, 1, 1}, ini{0, 1, 1}, ini{1, 1, 1}, ini{2, 1, 1}, ini{3, 1, 1}};

  cpxToGridCoord = cpxToGridCoord.coarsen(grid);
  BOOST_CHECK(cpxToGridCoord.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(cpxToGridCoord) == bc);
  BOOST_CHECK(runtime_test::dimensions(cpxToGridCoord) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(cpxToGridCoord) == fc);
  BOOST_CHECK_EQUAL(cpxToGridCoord.get_max_dimension(), 3);

  bc = {{}, {}, {}, {0, 1}, {1, 2}};
  dc = {0, 0, 0, 1, 1};
  fc = {ini{0, 2, 1}, ini{0, 1, 2}, ini{1, 2, 3}, ini{0, 2, 2}, ini{1, 3, 3}};

  BOOST_CHECK(cpx.is_ordered_by_dimension());
  auto edit = cpx.prune(1);
  cpx = std::move(edit.complex);
  Index idx = cpx.num_cells();
  BOOST_CHECK(cpx.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(cpx) == bc);
  BOOST_CHECK(runtime_test::dimensions(cpx) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(cpx) == fc);
  BOOST_CHECK_EQUAL(cpx.get_max_dimension(), 1);
  BOOST_CHECK_EQUAL(idx, 5);

  BC bc2 = {{}, {}, {}, {0, 1}, {1, 2}, {3, 4}, {5}};
  DC dc2 = {0, 0, 0, 1, 1, 2, 3};
  FC fc2 = {ini{0, 2, 1}, ini{0, 1, 2}, ini{3, 4, 5}, ini{0, 2, 0}, ini{1, 2, 4}, ini{3, 4, 3}, ini{6, 4, 2}};

  Multi_parameter_filtered_complex cpxIncr = runtime_test::complex<Fil>(bc2, dc2, fc2);
  cpxIncr = cpxIncr.nondecreasing();

  fc2 = {ini{0, 2, 1}, ini{0, 1, 2}, ini{3, 4, 5}, ini{0, 2, 2}, ini{3, 4, 5}, ini{3, 4, 5}, ini{6, 4, 5}};

  BOOST_CHECK(cpxIncr.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(cpxIncr) == bc2);
  BOOST_CHECK(runtime_test::dimensions(cpxIncr) == dc2);
  BOOST_CHECK(runtime_test::values<Fil>(cpxIncr) == fc2);

  bc2 = {{}, {0, 2}, {}, {}, {5}, {1, 6}, {2, 3}};
  dc2 = {0, 1, 0, 0, 3, 2, 2};
  fc2 = {ini{0, 2, 1}, ini{0, 2, 0}, ini{0, 1, 2}, ini{3, 4, 5}, ini{6, 4, 2}, ini{3, 4, 3}, ini{1, 2, 4}};

  Multi_parameter_filtered_complex cpxIncr2 = runtime_test::complex<Fil>(bc2, dc2, fc2);
  cpxIncr2 = cpxIncr2.nondecreasing();

  fc2 = {ini{0, 2, 1}, ini{0, 2, 2}, ini{0, 1, 2}, ini{3, 4, 5}, ini{6, 4, 5}, ini{3, 4, 5}, ini{3, 4, 5}};

  BOOST_CHECK(!cpxIncr2.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(cpxIncr2) == bc2);
  BOOST_CHECK(runtime_test::dimensions(cpxIncr2) == dc2);
  BOOST_CHECK(runtime_test::values<Fil>(cpxIncr2) == fc2);
}

BOOST_AUTO_TEST_CASE(nondecreasing_intersects_bifiltration_corners_in_cell_order) {
  const auto low = std::numeric_limits<std::int64_t>::lowest();
  const auto high = std::numeric_limits<std::int64_t>::max();
  const runtime_test::Boundaries boundaries = {{1, 2}, {}, {}, {}, {1, 3}};
  const runtime_test::Dimensions dimensions = {1, 0, 0, 0, 1};
  std::vector<std::vector<std::vector<std::int64_t>>> grades = {
      {{low, low}}, {{0, 8}, {2, 6}, {4, 3}, {8, 0}}, {{3, 7}, {4, 6}, {6, 2}, {high, 0}}, {}, {{0, 0}}};
  const Multi_parameter_filtered_complex source(boundaries, dimensions, grades);
  const auto repaired = source.nondecreasing();

  // At x = 3 only the lower of the two maxima survives. At y = 6 both faces advance.
  grades[0] = {{3, 7}, {4, 6}, {6, 3}, {8, 2}, {high, 0}};
  grades[4].clear();
  BOOST_CHECK(repaired == Multi_parameter_filtered_complex(boundaries, dimensions, grades));
  BOOST_CHECK(repaired.shares_topology(source));
  BOOST_CHECK(repaired.nondecreasing() == repaired);
}

using list_of_scalars = boost::mpl::list<std::int32_t, std::int64_t, float, double>;

BOOST_AUTO_TEST_CASE_TEMPLATE(nondecreasing_matches_cartesian_maxima_on_all_small_staircases, T, list_of_scalars) {
  using Limits = std::numeric_limits<T>;
  using Corners = std::vector<std::vector<T>>;
  const T high = Limits::has_infinity ? Limits::infinity() : Limits::max();
  const T low = Limits::has_infinity ? -high : Limits::lowest();
  const std::array<T, 4> axis = {low, 0, 1, high};

  // Every antichain of the 4 x 4 grid, the empty one included: pair increasing x with decreasing y.
  std::vector<Corners> staircases;
  for (unsigned xs = 0; xs < 16; ++xs)
    for (unsigned ys = 0; ys < 16; ++ys) {
      std::vector<T> x, y;
      for (unsigned k = 0; k < 4; ++k) {
        if (xs >> k & 1) x.push_back(axis[k]);
        if (ys >> (3 - k) & 1) y.push_back(axis[3 - k]);
      }
      if (x.size() != y.size()) continue;
      Corners corners;
      for (std::size_t k = 0; k < x.size(); ++k) corners.push_back({x[k], y[k]});
      staircases.push_back(corners);
    }
  const std::size_t count = staircases.size();
  BOOST_REQUIRE_EQUAL(count, 70U);

  const auto maxima = [](const Corners& a, const Corners& b) {
    Corners out;
    for (const auto& u : a)
      for (const auto& v : b) out.push_back({std::max(u[0], v[0]), std::max(u[1], v[1])});
    return out;
  };
  // Edges come before their vertices, so the repair order differs from the stable cell order.
  const std::size_t edges = count * (count - 1) / 2;
  runtime_test::Boundaries boundaries;
  std::vector<Corners> grades, expected;
  for (std::size_t i = 0; i < count; ++i)
    for (std::size_t j = i + 1; j < count; ++j) {
      boundaries.push_back({static_cast<I>(edges + i), static_cast<I>(edges + j)});
      grades.push_back(staircases[(i + j) % count]);
      expected.push_back(maxima(maxima(grades.back(), staircases[i]), staircases[j]));
    }
  runtime_test::Dimensions dimensions(edges, 1);
  boundaries.resize(edges + count);
  dimensions.resize(edges + count, 0);
  grades.insert(grades.end(), staircases.begin(), staircases.end());
  expected.insert(expected.end(), staircases.begin(), staircases.end());

  // Publication sorts and minimizes the raw Cartesian maxima.
  const auto repaired = Multi_parameter_filtered_complex(boundaries, dimensions, grades).nondecreasing();
  BOOST_CHECK(repaired == Multi_parameter_filtered_complex(boundaries, dimensions, expected));
  BOOST_CHECK(repaired.nondecreasing() == repaired);
}

BOOST_AUTO_TEST_CASE(nondecreasing_materializes_physical_degree_rips) {
  using namespace Gudhi::multi_persistence;
  Packed_grades grades;
  grades.storage = Lifetime_storage::DegreeRips;
  grades.num_parameters = 2;
  grades.cell_count = 3;
  grades.cell_corner_offsets = {0, 3, 5, 6};
  grades.physical_values = std::vector<double>{0, 2, 4, 1, 3, 0};
  grades.physical_second_starts = std::vector<double>{4, 3, 0};
  grades.physical_second_steps = std::vector<double>{-2, -1, -1};
  const auto source = Multi_parameter_filtered_complex::from_owned(Packed_topology{{0, 0, 0, 2}, {0, 1}, {0, 0, 1}},
                                                                   std::move(grades));
  const std::vector<std::vector<std::vector<double>>> expected = {
      {{0, 4}, {2, 2}, {4, 0}}, {{1, 3}, {3, 2}}, {{1, 4}, {2, 3}, {3, 2}}};
  const runtime_test::Boundaries boundaries = {{}, {}, {0, 1}};
  const runtime_test::Dimensions dimensions = {0, 0, 1};
  BOOST_CHECK(source.nondecreasing() == Multi_parameter_filtered_complex(boundaries, dimensions, expected));
}

BOOST_AUTO_TEST_CASE_TEMPLATE(multi_complex_friend, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;

  BC bc = {{2, 6}, {}, {1, 3}, {}, {}, {0}, {1, 4}};
  DC dc = {2, 0, 1, 0, 0, 3, 1};
  FC fc = {ini{3, 4, 5}, ini{0, 1, 2}, ini{0, 2, 2}, ini{0, 2, 1}, ini{1, 2, 3}, ini{6, 4, 5}, ini{1, 3, 3}};

  Multi_parameter_filtered_complex cpx = runtime_test::complex<Fil>(bc, dc, fc);
  BOOST_CHECK(!cpx.is_ordered_by_dimension());

  bc = {{}, {}, {}, {0, 1}, {1, 2}, {3, 4}, {5}};
  dc = {0, 0, 0, 1, 1, 2, 3};
  fc = {ini{0, 2, 1}, ini{0, 1, 2}, ini{1, 2, 3}, ini{0, 2, 2}, ini{1, 3, 3}, ini{3, 4, 5}, ini{6, 4, 5}};

  auto [byDimC, perm] = build_permuted_complex(cpx);
  BOOST_CHECK(byDimC.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(byDimC) == bc);
  BOOST_CHECK(runtime_test::dimensions(byDimC) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(byDimC) == fc);

  Multi_parameter_filtered_complex byDimC2 = build_permuted_complex(cpx, perm);
  BOOST_CHECK(byDimC2.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(byDimC2) == bc);
  BOOST_CHECK(runtime_test::dimensions(byDimC2) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(byDimC2) == fc);

  std::vector<std::vector<double>> grid = {{0, 2, 4, 8}, {0, 3, 6, 9}, {0, 4, 8, 16}};

  auto cpxToGridCoord = byDimC.coarsen(grid);

  using FC2 = std::vector<Fil>;
  using ini2 = std::initializer_list<typename Fil::value_type>;

  FC2 fc2 = {ini2{0, 1, 0}, ini2{0, 0, 1}, ini2{1, 1, 1}, ini2{0, 1, 1}, ini2{1, 1, 1}, ini2{2, 1, 1}, ini2{3, 1, 1}};

  BOOST_CHECK(cpxToGridCoord.is_ordered_by_dimension());
  BOOST_CHECK(runtime_test::boundaries(cpxToGridCoord) == bc);
  BOOST_CHECK(runtime_test::dimensions(cpxToGridCoord) == dc);
  BOOST_CHECK(runtime_test::values<Fil>(cpxToGridCoord) == fc2);
  BOOST_CHECK_EQUAL(cpxToGridCoord.get_max_dimension(), 3);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(multi_complex_serialization, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;

  BC bc = {{2, 6}, {}, {1, 3}, {}, {}, {0}, {1, 4}};
  DC dc = {2, 0, 1, 0, 0, 3, 1};
  FC fc = {ini{3, 4, 5}, ini{0, 1, 2}, ini{0, 2, 2}, ini{0, 2, 1}, ini{1, 2, 3}, ini{6, 4, 5}, ini{1, 3, 3}};

  Multi_parameter_filtered_complex cpx = runtime_test::complex<Fil>(bc, dc, fc);
  char* buffer = new char[1024];
  char* ptr = buffer;

  std::size_t serSize = get_serialization_size_of(cpx);
  ptr = serialize_value_to_char_buffer(cpx, ptr);
  BOOST_CHECK_EQUAL(serSize, ptr - buffer);

  Multi_parameter_filtered_complex copy;
  const char* c_ptr = buffer;
  c_ptr = deserialize_value_from_char_buffer(copy, c_ptr);
  BOOST_CHECK_EQUAL(serSize, c_ptr - buffer);
  BOOST_CHECK(cpx == copy);
  std::vector<char> bytes(buffer, buffer + serSize);
  auto malformed = bytes;
  malformed[0] ^= 1;
  BOOST_CHECK_THROW(deserialize_value_from_char_buffer(copy, std::span<const char>(malformed)), std::invalid_argument);
  BOOST_CHECK_THROW(deserialize_value_from_char_buffer(copy, std::span<const char>(bytes.data(), bytes.size() - 1)),
                    std::invalid_argument);
  auto trailing = bytes;
  trailing.push_back('\0');
  BOOST_CHECK_THROW(deserialize_value_from_char_buffer(copy, std::span<const char>(trailing)), std::invalid_argument);
  BOOST_CHECK(copy == cpx);
  BOOST_CHECK(deserialize_value_from_char_buffer(copy, std::span<const char>(bytes)) == bytes.data() + bytes.size());
  BOOST_CHECK(copy == cpx);

  delete[] buffer;
}

BOOST_AUTO_TEST_CASE_TEMPLATE(packed_scalar_payload_and_retained_views, Fil, list_of_tested_variants) {
  using Scalar = typename Fil::value_type;
  runtime_test::Boundaries boundaries = {{}, {}, {0, 1}};
  runtime_test::Dimensions dimensions = {0, 0, 1};
  std::vector<std::vector<Scalar>> lifetimes = {{0, 1}, {1, 0}, {2, 2}};
  Multi_parameter_filtered_complex complex(boundaries, dimensions, lifetimes);
  const auto snapshot = complex;
  const auto topology = snapshot.topology_view();
  const auto grades = snapshot.grade_view();
  BOOST_CHECK(grades.encoding == Gudhi::multi_persistence::Grade_encoding::Physical);
  BOOST_CHECK(grades.storage == Gudhi::multi_persistence::Lifetime_storage::OneCritical);
  if constexpr (std::is_same_v<Scalar, std::int32_t>)
    BOOST_CHECK(grades.scalar == Gudhi::multi_persistence::Grade_scalar::Int32);
  else if constexpr (std::is_same_v<Scalar, std::int64_t>)
    BOOST_CHECK(grades.scalar == Gudhi::multi_persistence::Grade_scalar::Int64);
  else if constexpr (std::is_same_v<Scalar, float>)
    BOOST_CHECK(grades.scalar == Gudhi::multi_persistence::Grade_scalar::Float32);
  else
    BOOST_CHECK(grades.scalar == Gudhi::multi_persistence::Grade_scalar::Float64);
  BOOST_REQUIRE_EQUAL(grades.value_count, 6);
  const auto payload = static_cast<const Scalar*>(grades.values);
  BOOST_CHECK_EQUAL(payload[1], Scalar{1});
  boundaries[2].clear();
  dimensions[2] = 0;
  lifetimes[0][1] = Scalar{9};
  BOOST_CHECK_EQUAL(topology.boundary(2).size(), 2);
  BOOST_CHECK_EQUAL(topology.dimensions[2], 1);
  BOOST_CHECK_EQUAL(payload[1], Scalar{1});
  complex = Multi_parameter_filtered_complex{};
  complex = complex;
  BOOST_CHECK_EQUAL(snapshot.num_cells(), 3);
  BOOST_CHECK_EQUAL(topology.boundary(2)[1], 1);
  BOOST_CHECK_EQUAL(payload[1], Scalar{1});

  const auto reordered = snapshot.permute(std::vector<I>{1, 0, 2});
  BOOST_CHECK(reordered.new_to_old == (std::vector<I>{1, 0, 2}));
  BOOST_CHECK(reordered.old_to_new == (std::vector<I>{1, 0, 2}));
  BOOST_CHECK_EQUAL(payload[1], Scalar{1});
  BOOST_CHECK_THROW(snapshot.permute(std::vector<I>{0, 0, 2}), std::invalid_argument);
  // A proper subset is a supported structural edit with explicit provenance.
  const auto subset = snapshot.permute(std::vector<I>{0, 1});
  BOOST_CHECK(subset.new_to_old == (std::vector<I>{0, 1}));
  BOOST_CHECK(subset.old_to_new == (std::vector<I>{0, 1, std::numeric_limits<I>::max()}));
  BOOST_CHECK_EQUAL(subset.complex.num_cells(), 2);
  BOOST_CHECK(runtime_test::boundaries(subset.complex) == (runtime_test::Boundaries{{}, {}}));
  BOOST_CHECK(runtime_test::dimensions(subset.complex) == (runtime_test::Dimensions{0, 0}));
  BOOST_CHECK(runtime_test::values<Fil>(subset.complex) == (std::vector<Fil>{Fil({0, 1}), Fil({1, 0})}));
  BOOST_CHECK_THROW(snapshot.permute(std::vector<I>{0, 3}), std::invalid_argument);
  BOOST_CHECK_EQUAL(topology.boundary(2).size(), 2);
  BOOST_CHECK_EQUAL(payload[1], Scalar{1});
}

BOOST_AUTO_TEST_CASE(explicit_indexed_and_degree_rips_owners) {
  using namespace Gudhi::multi_persistence;
  const std::vector<Chain_offset> offsets = {0, 0, 0, 2};
  const std::vector<Cell_id> indices = {0, 1};
  const std::vector<Chain_dimension> dimensions = {0, 0, 1};
  const std::vector<Chain_offset> axes = {4, 5};
  std::vector<Grade_index> codes = {0, 1, 1, 0, 2, 2};
  Multi_parameter_filtered_complex indexed(offsets, indices, dimensions, codes, 3, axes);
  const auto indexedSnapshot = indexed;
  const auto indexedView = indexedSnapshot.grade_view();
  BOOST_CHECK(indexedView.encoding == Grade_encoding::Indexed);
  BOOST_CHECK(indexedView.storage == Lifetime_storage::OneCritical);
  codes[1] = 4;
  BOOST_CHECK_EQUAL(indexedSnapshot.grade(0, 1), 1);

  const std::vector<Grade_index> first = {0, 1, 0, 1, 1, 2};
  const std::vector<Chain_offset> corners = {0, 2, 4, 6};
  const std::vector<Grade_index> starts = {1, 1, 2};
  const std::vector<Grade_index> steps = {-1, -1, -1};
  auto compact = Multi_parameter_filtered_complex::from_degree_rips(offsets, indices, dimensions, first, corners,
                                                                    starts, steps, axes);
  BOOST_CHECK(compact.grade_view().storage == Lifetime_storage::DegreeRips);
  BOOST_CHECK_EQUAL(compact.grade_view().value_count, 6);
  const auto expanded = compact.materialize_corners();
  BOOST_CHECK(expanded.grade_view().storage == Lifetime_storage::MultiCritical);
  for (Cell_id cell = 0; cell < 3; ++cell) {
    const auto [begin, end] = compact.corner_range(cell);
    BOOST_CHECK_EQUAL(end - begin, 2);
    for (Chain_offset corner = begin; corner < end; ++corner)
      for (std::size_t parameter = 0; parameter < 2; ++parameter)
        BOOST_CHECK_EQUAL(compact.grade(corner, parameter), expanded.grade(corner, parameter));
  }
  indexed = compact;
  indexed = indexedSnapshot;
  indexed = indexed;
  BOOST_CHECK(indexed == indexedSnapshot);
  BOOST_CHECK_EQUAL(static_cast<const Grade_index*>(indexedView.values)[1], 1);
}

BOOST_AUTO_TEST_CASE(raw_construction_checks_square_zero_only_on_request) {
  using namespace Gudhi::multi_persistence;
  // Over F2, duplicate terms cancel: the valid triangle keeps all three edges, while the invalid one
  // keeps only e3, giving d^2(t) = v0 + v1 != 0.
  const std::vector<Chain_offset> offsets = {0, 0, 0, 0, 4, 6, 8, 13};
  const std::vector<Cell_id> valid = {0, 1, 2, 2, 1, 2, 0, 2, 3, 4, 5, 4, 4};
  const std::vector<Cell_id> invalid = {0, 1, 2, 2, 1, 2, 0, 2, 3, 4, 4, 5, 5};
  const std::vector<Chain_dimension> dimensions = {0, 0, 0, 1, 1, 1, 2};
  const std::vector<Chain_offset> axes = {3, 3}, corners = {0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<Grade_index> codes = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2};
  const std::vector<Grade_index> first = {0, 0, 0, 1, 1, 1, 2}, steps(7, 1);
  const std::vector<std::vector<double>> lifetimes = {{0, 0}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, {1, 1}, {2, 2}};
  for (const auto* indices : {&valid, &invalid}) {
    runtime_test::Boundaries boundaries(dimensions.size());
    for (std::size_t cell = 0; cell < boundaries.size(); ++cell)
      boundaries[cell].assign(indices->begin() + offsets[cell], indices->begin() + offsets[cell + 1]);
    Packed_grades physical;
    physical.num_parameters = 2;
    physical.cell_count = dimensions.size();
    physical.physical_values = std::vector<double>{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2};
    const Multi_parameter_filtered_complex indexedSource(offsets, *indices, dimensions, codes, 7, axes);
    const Multi_parameter_filtered_complex physicalSource(boundaries, dimensions, lifetimes);
    const std::vector<std::function<Multi_parameter_filtered_complex(bool)>> forms = {
        [&](bool check) {
          return Multi_parameter_filtered_complex(offsets, *indices, dimensions, codes, 7, axes, std::nullopt, 2,
                                                  check);
        },
        [&](bool check) {
          return Multi_parameter_filtered_complex::from_owned(offsets, *indices, dimensions, codes, axes, 2, check);
        },
        [&](bool check) {
          return Multi_parameter_filtered_complex::from_degree_rips(offsets, *indices, dimensions, first, corners,
                                                                    first, steps, axes, 2, check);
        },
        [&](bool check) {
          return Multi_parameter_filtered_complex(indexedSource.topology_view(), indexedSource.grade_view(), 2, check);
        },
        [&](bool check) {
          return Multi_parameter_filtered_complex(boundaries, dimensions, lifetimes, std::nullopt, check);
        },
        [&](bool check) {
          return Multi_parameter_filtered_complex::from_owned(Packed_topology{offsets, *indices, dimensions}, physical,
                                                              2, check);
        },
        [&](bool check) {
          return Multi_parameter_filtered_complex(physicalSource.topology_view(), physicalSource.grade_view(), 2,
                                                  check);
        }};
    runtime_test::Boundaries reduced = {{}, {}, {}, {0, 1}, {1, 2}, {0, 2}, {3}};
    if (indices == &valid) reduced[6] = {3, 4, 5};
    for (const auto& form : forms) {
      // Default construction accepts the precondition without traversing d^2, and so do derived operations.
      const auto accepted = form(false);
      BOOST_CHECK(runtime_test::boundaries(accepted) == reduced);
      BOOST_CHECK_EQUAL(accepted.colex().complex.num_cells(), 7);
      if (indices == &valid)
        BOOST_CHECK(form(true) == accepted);
      else
        BOOST_CHECK_THROW(form(true), std::invalid_argument);
    }
  }
}

BOOST_AUTO_TEST_CASE(complex_serialization_preserves_exact_int64_payload) {
  const std::int64_t big = INT64_C(9007199254740993);
  const std::vector<std::vector<std::int64_t>> grades = {{big, std::numeric_limits<std::int64_t>::lowest()},
                                                         {std::numeric_limits<std::int64_t>::max(), big + 2}};
  const Multi_parameter_filtered_complex source(runtime_test::Boundaries{{}, {}}, runtime_test::Dimensions{0, 0},
                                                grades);
  std::vector<char> bytes(get_serialization_size_of(source));
  BOOST_CHECK(serialize_value_to_char_buffer(source, bytes.data()) == bytes.data() + bytes.size());
  Multi_parameter_filtered_complex restored;
  BOOST_CHECK(deserialize_value_from_char_buffer(restored, std::span<const char>(bytes)) ==
              bytes.data() + bytes.size());
  BOOST_CHECK(restored == source);
  BOOST_CHECK(restored.grade_view().scalar == Gudhi::multi_persistence::Grade_scalar::Int64);
  const auto values = static_cast<const std::int64_t*>(restored.grade_view().values);
  BOOST_CHECK_EQUAL(values[0], big);
  BOOST_CHECK_EQUAL(values[1], std::numeric_limits<std::int64_t>::lowest());
  BOOST_CHECK_EQUAL(values[2], std::numeric_limits<std::int64_t>::max());
  BOOST_CHECK_EQUAL(values[3], big + 2);
}

BOOST_AUTO_TEST_CASE(typed_coarsening_preserves_int64_grid_distinctions) {
  using namespace Gudhi::multi_persistence;
  const std::int64_t base = INT64_C(9007199254740992);
  const std::vector<std::int64_t> axis = {base, base + 1, base + 2};
  const std::array<Numeric_axis_view, 1> grid = {Numeric_axis_view{Grade_scalar::Int64, axis.data(), axis.size()}};
  const Multi_parameter_filtered_complex source(runtime_test::Boundaries{{}, {}, {}}, runtime_test::Dimensions{0, 0, 0},
                                                std::vector<std::vector<std::int64_t>>{{base}, {base + 1}, {base + 2}});
  const auto coordinates = source.coarsen(grid, true);
  const auto codes = static_cast<const std::int32_t*>(coordinates.grade_view().values);
  BOOST_CHECK_EQUAL(codes[0], 0);
  BOOST_CHECK_EQUAL(codes[1], 1);
  BOOST_CHECK_EQUAL(codes[2], 2);
  const auto snapped = source.coarsen(grid, false);
  const auto values = static_cast<const std::int64_t*>(snapped.grade_view().values);
  for (std::size_t i = 0; i < axis.size(); ++i) BOOST_CHECK_EQUAL(values[i], axis[i]);
  BOOST_CHECK(snapped.shares_topology(source));

  const std::array<double, 2> floatingAxis = {static_cast<double>(base), static_cast<double>(base + 2)};
  const std::array<Numeric_axis_view, 1> floatingGrid = {
      Numeric_axis_view{Grade_scalar::Float64, floatingAxis.data(), floatingAxis.size()}};
  const auto tied = source.coarsen(floatingGrid, true);
  BOOST_CHECK_EQUAL(static_cast<const std::int32_t*>(tied.grade_view().values)[1], 1);

  const std::array<std::int64_t, 2> surrounding = {base - 1, base + 1};
  const std::array<Numeric_axis_view, 1> surroundingGrid = {
      Numeric_axis_view{Grade_scalar::Int64, surrounding.data(), surrounding.size()}};
  const Multi_parameter_filtered_complex floatingSource(runtime_test::Boundaries{{}}, runtime_test::Dimensions{0},
                                                        std::vector<std::vector<double>>{{static_cast<double>(base)}});
  const auto floatingTie = floatingSource.coarsen(surroundingGrid, true);
  BOOST_CHECK_EQUAL(static_cast<const std::int32_t*>(floatingTie.grade_view().values)[0], 1);
  BOOST_CHECK_THROW(floatingSource.coarsen(surroundingGrid, false), std::overflow_error);
  BOOST_CHECK_EQUAL(static_cast<const double*>(floatingSource.grade_view().values)[0], static_cast<double>(base));

  const std::int64_t low = std::numeric_limits<std::int64_t>::lowest();
  const std::int64_t high = std::numeric_limits<std::int64_t>::max();
  const std::array<std::int64_t, 5> endpoints = {low, low + 2, base + 1, high - 2, high};
  const std::array<Numeric_axis_view, 1> endpointGrid = {
      Numeric_axis_view{Grade_scalar::Int64, endpoints.data(), endpoints.size()}};
  const Multi_parameter_filtered_complex endpointSource(
      runtime_test::Boundaries{{}, {}, {}, {}, {}}, runtime_test::Dimensions{0, 0, 0, 0, 0},
      std::vector<std::vector<std::int64_t>>{{low}, {low + 2}, {base + 1}, {high - 2}, {high}});
  const auto endpointResult = endpointSource.coarsen(endpointGrid, false);
  const auto endpointValues = static_cast<const std::int64_t*>(endpointResult.grade_view().values);
  for (std::size_t i = 0; i < endpoints.size(); ++i) BOOST_CHECK_EQUAL(endpointValues[i], endpoints[i]);

  const std::array<Numeric_axis_view, 1> emptyGrid = {Numeric_axis_view{Grade_scalar::Int64, nullptr, 0}};
  const auto emptyResult = source.coarsen(emptyGrid, false);
  const auto emptyValues = static_cast<const std::int64_t*>(emptyResult.grade_view().values);
  for (std::size_t i = 0; i < axis.size(); ++i) BOOST_CHECK_EQUAL(emptyValues[i], high);
}

BOOST_AUTO_TEST_CASE(typed_coarsening_uses_nearest_neighbors_without_midpoint_overflow) {
  using namespace Gudhi::multi_persistence;
  const auto coarsened_codes = [](const std::vector<double>& input, const std::array<double, 2>& axis) {
    const Multi_parameter_filtered_complex source(runtime_test::Boundaries(input.size()),
                                                  runtime_test::Dimensions(input.size(), 0), [&] {
                                                    std::vector<std::vector<double>> rows;
                                                    for (double value : input) rows.push_back({value});
                                                    return rows;
                                                  }());
    const std::array<Numeric_axis_view, 1> grid = {Numeric_axis_view{Grade_scalar::Float64, axis.data(), axis.size()}};
    const auto result = source.coarsen(grid, true);
    const auto values = static_cast<const std::int32_t*>(result.grade_view().values);
    return std::vector<std::int32_t>(values, values + input.size());
  };
  BOOST_CHECK(coarsened_codes({2, 5, 8}, {0, 10}) == (std::vector<std::int32_t>{0, 1, 1}));
  BOOST_CHECK(coarsened_codes({1.2e308, 1.4e308}, {1.0e308, 1.6e308}) == (std::vector<std::int32_t>{0, 1}));
  BOOST_CHECK(coarsened_codes({5.0e307}, {std::numeric_limits<double>::denorm_min(), 1.0e308}) ==
              (std::vector<std::int32_t>{0}));
  BOOST_CHECK(coarsened_codes({5.0e307}, {0, 1.0e308}) == (std::vector<std::int32_t>{1}));
}

/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Hannah Schreiber
 *
 *    Copyright (C) 2025 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

#include <array>
#include <atomic>
#include <cstddef>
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
#include <gudhi/Slicer.h>
#include <gudhi/Thread_safe_slicer.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_filtration/Nested_array_filtration.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_persistence/Box.h>
#include <gudhi/Multi_persistence/Line.h>
#include <gudhi/hilbert_signed_measure.h>
#include <gudhi/rank_invariant.h>

#ifdef GUDHI_USE_TBB
#include <oneapi/tbb/global_control.h>
#endif

using Gudhi::multi_filtration::Flat_array_filtration;
using Gudhi::multi_filtration::Multi_parameter_filtration_value;
using Gudhi::multi_filtration::Nested_array_filtration;
using Gudhi::multi_persistence::Line;
using Gudhi::multi_persistence::Multi_parameter_filtered_complex;
using Gudhi::multi_persistence::Slicer;
using Gudhi::multi_persistence::Thread_safe_slicer;

using I = std::uint32_t;
using D = int;
using T = double;
using Bar = Gudhi::persistence_matrix::Persistence_interval<int, T>;
using Barcode = std::vector<Bar>;
using Flat_barcode = std::vector<std::array<T, 2>>;
using Multi_dimensional_barcode = std::vector<Barcode>;
using Multi_dimensional_flat_barcode = std::vector<Flat_barcode>;
using Test_barcode = std::vector<std::pair<T, T>>;
using Test_multi_dimensional_barcode = std::vector<Test_barcode>;

using Flat_MFV = Multi_parameter_filtration_value<Flat_array_filtration<T>>;
using Nested_MFV = Multi_parameter_filtration_value<Nested_array_filtration<T>>;

using list_of_tested_variants =
    boost::mpl::list<runtime_test::Matrix_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::R>,
                     runtime_test::Matrix_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Matrix_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::Chain>,
                     runtime_test::Cohomology_case<Flat_MFV>,
                     runtime_test::Vineyard_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Vineyard_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::Chain>,
                     runtime_test::Matrix_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::R>,
                     runtime_test::Matrix_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Matrix_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::Chain>,
                     runtime_test::Cohomology_case<Nested_MFV>,
                     runtime_test::Vineyard_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Vineyard_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::Chain>>;

template <class Fil>
Multi_parameter_filtered_complex build_rep_cycle_input_complex() {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<T>;

  BC bc = {{}, {}, {}, {}, {}, {0, 4}, {1, 4}, {0, 1}, {2, 4}, {3, 4}, {2, 3}, {1, 3}, {5, 6, 7}, {8, 9, 10}};

  DC dc = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2};

  FC fc = {ini{0, 0},
           ini{1, 1},
           ini{2, 2},
           ini{3, 3},
           ini{4, 4},
           ini{5, 5},
           ini{6, 6},
           ini{7, 7},
           ini{8, 8},
           ini{9, 9},
           ini{10, 10},
           ini{11, 11},
           ini{12, 12},
           ini{13, 13}};

  return runtime_test::complex<Fil>(bc, dc, fc);
}

template <class Fil>
Multi_parameter_filtered_complex build_rep_cycle_input_complex2() {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<T>;

  BC bc = {{},     {},     {},     {},     {},        {0, 4},     {1, 4},    {0, 1},
           {2, 4}, {3, 4}, {2, 3}, {1, 3}, {5, 6, 7}, {6, 9, 11}, {8, 9, 10}};

  DC dc = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2};

  FC fc = {ini{0, 0},
           ini{1, 1},
           ini{2, 2},
           ini{3, 3},
           ini{4, 4},
           ini{5, 5},
           ini{6, 6},
           ini{7, 7},
           ini{8, 8},
           ini{9, 9},
           ini{10, 10},
           ini{11, 11},
           ini{12, 12},
           ini{13, 13},
           ini{14, 14}};

  return runtime_test::complex<Fil>(bc, dc, fc);
}

template <class Fil>
Multi_parameter_filtered_complex build_simple_input_complex() {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<T>;

  BC bc = {{}, {}, {}, {0, 1}, {1, 2}, {0, 2}, {3, 4, 5}, {}, {1, 7}};
  DC dc = {0, 0, 0, 1, 1, 1, 2, 0, 1};
  FC fc = {ini{0, 2, 2},
           ini{0, 2, 1},
           ini{0, 1, 3},
           ini{3, 2, 3},
           ini{3, 4, 5},
           ini{6, 3, 5},
           ini{6, 5, 6},
           ini{5, 6, 8},
           ini{5, 7, 8}};

  return runtime_test::complex<Fil>(bc, dc, fc);
}

template <class Slicer>
void test_slicer_constructors(const Slicer& s) {
  BOOST_CHECK_EQUAL(s.get_number_of_cycle_generators(), 9);
  BOOST_CHECK_EQUAL(s.get_number_of_parameters(), 3);
  BOOST_CHECK_EQUAL(s.get_current_order().size(), 0);
  BOOST_CHECK_EQUAL(s.get_slice().size(), 9);
  BOOST_CHECK(!s.persistence_computation_is_initialized());
}

template <class Slicer>
void test_slicer_constructors_empty(const Slicer& s) {
  BOOST_CHECK_EQUAL(s.get_number_of_cycle_generators(), 0);
  BOOST_CHECK_EQUAL(s.get_number_of_parameters(), 0);
  BOOST_CHECK(s.get_current_order().empty());
  BOOST_CHECK(s.get_slice().empty());
  BOOST_CHECK(!s.persistence_computation_is_initialized());
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_constructors, Config, list_of_tested_variants) {
  using Fil = typename Config::grade_type;
  using OtherSlicer = Slicer;

  Slicer empty({}, Config::factory());
  test_slicer_constructors_empty(empty);
  test_slicer_constructors_empty(empty.fresh_worker());

  auto cpx = build_simple_input_complex<Fil>();

  Slicer s1(cpx, Config::factory());
  test_slicer_constructors(s1);
  test_slicer_constructors(s1.fresh_worker());

  Slicer s2(std::move(cpx), Config::factory());
  test_slicer_constructors(s2);
  test_slicer_constructors(s2.fresh_worker());

  Slicer copy(s1);
  test_slicer_constructors(copy);
  test_slicer_constructors(copy.fresh_worker());

  OtherSlicer copy2(copy.get_filtered_complex().astype(Gudhi::multi_persistence::Grade_scalar::Int64),
                    Gudhi::multi_persistence::make_cohomology_persistence_backend);
  test_slicer_constructors(copy2);
  OtherSlicer copy3 = copy2;
  test_slicer_constructors(copy3);

  Slicer move(std::move(s2));
  test_slicer_constructors_empty(s2);
  test_slicer_constructors_empty(s2.fresh_worker());
  test_slicer_constructors(move);
  test_slicer_constructors(move.fresh_worker());

  Thread_safe_slicer tss(s1);
  test_slicer_constructors(tss);
  Thread_safe_slicer tssCopy(tss);
  test_slicer_constructors(tssCopy);
}

template <class Slicer>
void test_slicer_accessors(const Slicer& s) {
  using Fil = Flat_MFV;
  using B = std::vector<typename Slicer::Index>;

  auto box = s.get_bounding_box();
  const auto& lower = box.get_lower_corner();
  const auto& upper = box.get_upper_corner();
  BOOST_CHECK_EQUAL(lower.size(), 3);
  BOOST_CHECK_EQUAL(lower[0], 0);
  BOOST_CHECK_EQUAL(lower[1], 1);
  BOOST_CHECK_EQUAL(lower[2], 1);
  BOOST_CHECK_EQUAL(upper.size(), 3);
  BOOST_CHECK_EQUAL(upper[0], 6);
  BOOST_CHECK_EQUAL(upper[1], 7);
  BOOST_CHECK_EQUAL(upper[2], 8);
  BOOST_CHECK_EQUAL(s.get_dimension(0), 0);
  BOOST_CHECK_EQUAL(s.get_dimension(1), 0);
  BOOST_CHECK_EQUAL(s.get_dimension(2), 0);
  BOOST_CHECK_EQUAL(s.get_dimension(3), 1);
  BOOST_CHECK_EQUAL(s.get_dimension(4), 1);
  BOOST_CHECK_EQUAL(s.get_dimension(5), 1);
  BOOST_CHECK_EQUAL(s.get_dimension(6), 2);
  BOOST_CHECK_EQUAL(s.get_dimension(7), 0);
  BOOST_CHECK_EQUAL(s.get_dimension(8), 1);
  BOOST_CHECK(runtime_test::values<Fil>(s)[0] == Fil({0, 2, 2}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[1] == Fil({0, 2, 1}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[2] == Fil({0, 1, 3}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[3] == Fil({3, 2, 3}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[4] == Fil({3, 4, 5}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[5] == Fil({6, 3, 5}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[6] == Fil({6, 5, 6}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[7] == Fil({5, 6, 8}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[8] == Fil({5, 7, 8}));
  BOOST_CHECK(runtime_test::boundary(s, 0) == B{});
  BOOST_CHECK(runtime_test::boundary(s, 1) == B{});
  BOOST_CHECK(runtime_test::boundary(s, 2) == B{});
  BOOST_CHECK(runtime_test::boundary(s, 3) == (B{0, 1}));
  BOOST_CHECK(runtime_test::boundary(s, 4) == (B{1, 2}));
  BOOST_CHECK(runtime_test::boundary(s, 5) == (B{0, 2}));
  BOOST_CHECK(runtime_test::boundary(s, 6) == (B{3, 4, 5}));
  BOOST_CHECK(runtime_test::boundary(s, 7) == B{});
  BOOST_CHECK(runtime_test::boundary(s, 8) == (B{1, 7}));
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_accessors, Config, list_of_tested_variants) {
  using Fil = typename Config::grade_type;

  auto cpx = build_simple_input_complex<Fil>();

  Slicer s(cpx, Config::factory());
  test_slicer_accessors(s);
  test_slicer_accessors(s.fresh_worker());
  test_slicer_accessors(Thread_safe_slicer(s));
}

template <class Slicer>
void test_slicer_slice_modifiers(Slicer& s) {
  BOOST_CHECK_EQUAL(s.get_slice().size(), 9);
  s.set_slice({0, 0, 0, 2, 3, 3, 5, 5, 5});
  BOOST_CHECK(s.get_slice() == (std::vector<T>{0, 0, 0, 2, 3, 3, 5, 5, 5}));
  s.push_to(Line<T>({0, 1, 1}));
  BOOST_CHECK(s.get_slice() == (std::vector<T>{1, 1, 2, 3, 4, 6, 6, 7, 7}));
  s.push_to({0, 1, 1});
  BOOST_CHECK(s.get_slice() == (std::vector<T>{1, 1, 2, 3, 4, 6, 6, 7, 7}));
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_modifiers, Config, list_of_tested_variants) {
  using Fil = typename Config::grade_type;

  auto cpx = build_simple_input_complex<Fil>();
  const auto sourceSnapshot = cpx;
  const auto sourceValues = runtime_test::values<Fil>(cpx);
  const auto sourceBoundaries = runtime_test::boundaries(cpx);
  const auto sourceDimensions = runtime_test::dimensions(cpx);

  Slicer s(cpx, Config::factory());
  test_slicer_slice_modifiers(s);
  Thread_safe_slicer wc = s.fresh_worker();
  test_slicer_slice_modifiers(wc);
  Thread_safe_slicer tss(s);
  test_slicer_slice_modifiers(tss);
  s.initialize_persistence_computation();
  auto retainedWorker = s.clone();
  const auto originalSlice = retainedWorker.get_slice();
  const auto originalOrder = retainedWorker.get_current_order();
  const auto originalBarcode = retainedWorker.get_flat_barcode();

  std::vector<std::vector<T>> grid = {{0, 2, 4, 8}, {0, 3, 6, 9}, {0, 4, 8, 16}};
  s.coarsen_on_grid(grid, false);
  BOOST_CHECK(!s.persistence_computation_is_initialized());
  BOOST_CHECK(cpx == sourceSnapshot);
  BOOST_CHECK(runtime_test::values<Fil>(cpx) == sourceValues);
  BOOST_CHECK(retainedWorker.get_filtered_complex() == sourceSnapshot);
  BOOST_CHECK(retainedWorker.get_slice() == originalSlice);
  BOOST_CHECK(retainedWorker.get_current_order() == originalOrder);
  BOOST_CHECK(retainedWorker.get_flat_barcode() == originalBarcode);
  BOOST_CHECK(runtime_test::values<Fil>(wc) == sourceValues);
  BOOST_CHECK(runtime_test::values<Fil>(tss) == sourceValues);

  BOOST_CHECK(runtime_test::values<Fil>(s)[0] == Fil({0, 3, 4}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[1] == Fil({0, 3, 0}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[2] == Fil({0, 0, 4}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[3] == Fil({4, 3, 4}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[4] == Fil({4, 3, 4}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[5] == Fil({8, 3, 4}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[6] == Fil({8, 6, 8}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[7] == Fil({4, 6, 8}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[8] == Fil({4, 6, 8}));
  const auto snappedSnapshot = s.get_filtered_complex();
  const auto snappedValues = runtime_test::values<Fil>(s);

  s.coarsen_on_grid(grid, true);

  BOOST_CHECK(runtime_test::values<Fil>(s)[0] == Fil({0, 1, 1}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[1] == Fil({0, 1, 0}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[2] == Fil({0, 0, 1}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[3] == Fil({2, 1, 1}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[4] == Fil({2, 1, 1}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[5] == Fil({3, 1, 1}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[6] == Fil({3, 2, 2}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[7] == Fil({2, 2, 2}));
  BOOST_CHECK(runtime_test::values<Fil>(s)[8] == Fil({2, 2, 2}));
  BOOST_CHECK(runtime_test::values<Fil>(snappedSnapshot) == snappedValues);
  BOOST_CHECK(cpx == sourceSnapshot);
  BOOST_CHECK(runtime_test::values<Fil>(cpx) == sourceValues);

  Slicer s2(cpx, Config::factory());
  const auto pruned = s2.prune_above_dimension(0);
  // Unordered inputs are pruned in colex order of their unchanged source grades.
  BOOST_CHECK(pruned.new_to_old == (std::vector<I>{1, 0, 2, 7}));
  BOOST_REQUIRE_EQUAL(pruned.old_to_new.size(), sourceValues.size());
  for (I cell = 0; cell < pruned.new_to_old.size(); ++cell)
    BOOST_CHECK_EQUAL(pruned.old_to_new[pruned.new_to_old[cell]], cell);
  for (I cell : {I{3}, I{4}, I{5}, I{6}, I{8}})
    BOOST_CHECK_EQUAL(pruned.old_to_new[cell], std::numeric_limits<I>::max());
  BOOST_CHECK(s2.get_filtered_complex() == pruned.complex);
  BOOST_CHECK_EQUAL(s2.get_number_of_cycle_generators(), 4);
  BOOST_CHECK_EQUAL(s2.get_number_of_parameters(), 3);
  BOOST_CHECK_EQUAL(s2.get_dimension(0), 0);
  BOOST_CHECK_EQUAL(s2.get_dimension(1), 0);
  BOOST_CHECK_EQUAL(s2.get_dimension(2), 0);
  BOOST_CHECK_EQUAL(s2.get_dimension(3), 0);
  const auto prunedValues = runtime_test::values<Fil>(s2);
  BOOST_REQUIRE_EQUAL(prunedValues.size(), pruned.new_to_old.size());
  for (I cell = 0; cell < pruned.new_to_old.size(); ++cell)
    BOOST_CHECK(prunedValues[cell] == sourceValues[pruned.new_to_old[cell]]);
  BOOST_CHECK(s2.get_boundary(0).empty());
  BOOST_CHECK(s2.get_boundary(1).empty());
  BOOST_CHECK(s2.get_boundary(2).empty());
  BOOST_CHECK(s2.get_boundary(3).empty());

  Slicer s3(cpx, Config::factory());
  std::vector<std::vector<T>> real = {{0., 1. / 6., 1. / 7.},      {0., 1. / 6., 0.},           {0., 0., 2. / 7.},
                                      {1. / 2., 1. / 6., 2. / 7.}, {1. / 2., 1. / 2., 4. / 7.}, {1., 1. / 3., 4. / 7.},
                                      {1., 2. / 3., 5. / 7.},      {5. / 6., 5. / 6., 1.},      {5. / 6., 1., 1.}};
  s3.normalize_filtration_values();
  const auto& fils1 = runtime_test::values<Fil>(s3);
  BOOST_CHECK_EQUAL(fils1.size(), real.size());
  for (std::size_t i = 0; i < real.size(); ++i) {
    BOOST_CHECK_EQUAL(fils1[i].num_parameters(), real[i].size());
    for (std::size_t j = 0; j < real[i].size(); ++j) {
      BOOST_CHECK_EQUAL(fils1[i](0, j), real[i][j]);
    }
  }

  Slicer s4(cpx, Config::factory());
  real = {{0., 1. / 2., 1. / 2.},      {0., 1. / 2., 1. / 4.}, {0., 1. / 4., 3. / 4.},
          {3. / 4., 1. / 2., 3. / 4.}, {3. / 4., 1., 5. / 4.}, {3. / 2., 3. / 4., 5. / 4.},
          {3. / 2., 5. / 4., 3. / 2.}, {5. / 4., 3. / 2., 2.}, {5. / 4., 7. / 4., 2.}};
  s4.normalize_filtration_values(Gudhi::multi_persistence::Box<T>({0, 0, 0}, {4, 4, 4}));
  const auto& fils2 = runtime_test::values<Fil>(s4);
  BOOST_CHECK_EQUAL(fils2.size(), real.size());
  for (std::size_t i = 0; i < real.size(); ++i) {
    BOOST_CHECK_EQUAL(fils2[i].num_parameters(), real[i].size());
    for (std::size_t j = 0; j < real[i].size(); ++j) {
      BOOST_CHECK_EQUAL(fils2[i](0, j), real[i][j]);
    }
  }
  BOOST_CHECK(cpx == sourceSnapshot);
  BOOST_CHECK(runtime_test::values<Fil>(cpx) == sourceValues);
  BOOST_CHECK(runtime_test::boundaries(cpx) == sourceBoundaries);
  BOOST_CHECK(runtime_test::dimensions(cpx) == sourceDimensions);
  BOOST_CHECK(retainedWorker.get_filtered_complex() == sourceSnapshot);
  BOOST_CHECK(retainedWorker.get_slice() == originalSlice);
  BOOST_CHECK(retainedWorker.get_current_order() == originalOrder);
  BOOST_CHECK(retainedWorker.get_flat_barcode() == originalBarcode);
}

Test_multi_dimensional_barcode get_barcode(const Barcode& barcode) {
  Test_multi_dimensional_barcode out(3);  // depends on build_simple_input_complex()...
  for (const auto& bar : barcode) {
    out[bar.dim].emplace_back(bar.birth, bar.death);
  }
  for (auto& dgm : out) std::sort(dgm.begin(), dgm.end());
  return out;
}

Test_multi_dimensional_barcode get_barcode(const Multi_dimensional_barcode& barcode) {
  Test_multi_dimensional_barcode out(barcode.size());
  for (unsigned int i = 0; i < barcode.size(); ++i) {
    out[i].resize(barcode[i].size());
    for (unsigned int j = 0; j < barcode[i].size(); ++j) {
      out[i][j].first = barcode[i][j].birth;
      out[i][j].second = barcode[i][j].death;
      BOOST_CHECK_EQUAL(i, barcode[i][j].dim);
    }
  }
  for (auto& dgm : out) std::sort(dgm.begin(), dgm.end());
  return out;
}

Test_multi_dimensional_barcode get_barcode(const Multi_dimensional_flat_barcode& barcode) {
  Test_multi_dimensional_barcode out(barcode.size());
  for (unsigned int i = 0; i < barcode.size(); ++i) {
    out[i].resize(barcode[i].size());
    for (unsigned int j = 0; j < out[i].size(); ++j) {
      out[i][j].first = barcode[i][j][0];
      out[i][j].second = barcode[i][j][1];
    }
  }
  for (auto& dgm : out) std::sort(dgm.begin(), dgm.end());
  return out;
}

Test_barcode get_barcode(const Flat_barcode& barcode) {
  Test_barcode out(barcode.size());
  for (unsigned int i = 0; i < out.size(); ++i) {
    out[i].first = barcode[i][0];
    out[i].second = barcode[i][1];
  }
  std::sort(out.begin(), out.end());
  return out;
}

template <class Barcode>
void test_barcode(const Barcode& barcode) {
  auto inf = std::numeric_limits<T>::infinity();
  Test_multi_dimensional_barcode bc = get_barcode(barcode);
  BOOST_CHECK_EQUAL(bc.size(), 3);
  BOOST_CHECK_EQUAL(bc[0].size(), 4);
  BOOST_CHECK(bc[0][0] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[0][1] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[0][2] == (std::pair<T, T>(2, 4)));
  BOOST_CHECK(bc[0][3] == (std::pair<T, T>(inf, inf)));
  BOOST_CHECK_EQUAL(bc[1].size(), 1);
  BOOST_CHECK(bc[1][0] == (std::pair<T, T>(6, inf)));
  BOOST_CHECK_EQUAL(bc[2].size(), 0);
}

template <>
void test_barcode(const Flat_barcode& barcode) {
  auto inf = std::numeric_limits<T>::infinity();
  Test_barcode bc = get_barcode(barcode);
  BOOST_CHECK_EQUAL(bc.size(), 5);
  BOOST_CHECK(bc[0] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[1] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[2] == (std::pair<T, T>(2, 4)));
  BOOST_CHECK(bc[3] == (std::pair<T, T>(6, inf)));
  BOOST_CHECK(bc[4] == (std::pair<T, T>(inf, inf)));
}

template <class Barcode>
void test_barcode_ignore_inf(const Barcode& barcode) {
  auto inf = std::numeric_limits<T>::infinity();
  Test_multi_dimensional_barcode bc = get_barcode(barcode);
  BOOST_CHECK_EQUAL(bc.size(), 3);
  BOOST_CHECK_EQUAL(bc[0].size(), 3);
  BOOST_CHECK(bc[0][0] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[0][1] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[0][2] == (std::pair<T, T>(2, 4)));
  BOOST_CHECK_EQUAL(bc[1].size(), 1);
  BOOST_CHECK(bc[1][0] == (std::pair<T, T>(6, inf)));
  BOOST_CHECK_EQUAL(bc[2].size(), 0);
}

template <>
void test_barcode_ignore_inf(const Flat_barcode& barcode) {
  auto inf = std::numeric_limits<T>::infinity();
  Test_barcode bc = get_barcode(barcode);
  BOOST_CHECK_EQUAL(bc.size(), 4);
  BOOST_CHECK(bc[0] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[1] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[2] == (std::pair<T, T>(2, 4)));
  BOOST_CHECK(bc[3] == (std::pair<T, T>(6, inf)));
}

template <class Slicer>
void test_slicer_persistence(Slicer& s) {
  using Index = typename Slicer::Index;
  T inf = std::numeric_limits<T>::infinity();

  s.set_slice({1, 2, 1, 6, 4, 3, inf, inf, inf});
  s.initialize_persistence_computation(false);

  BOOST_CHECK(s.persistence_computation_is_initialized());
  BOOST_CHECK(s.get_current_order() == (std::vector<Index>{0, 2, 1, 7, 5, 4, 3, 8, 6}));

  test_barcode(s.template get_barcode<true>());
  test_barcode(s.template get_barcode<false>());
  test_barcode(s.template get_flat_barcode<true>());
  test_barcode(s.template get_flat_barcode<false>());

  if (s.is_vineyard()) {
    // A vineyard update keeps the present basis, +infinity arrivals included, whatever ignore_infinite requests: the
    // same backend updates its barcode slots instead of starting a new lifecycle.
    const auto* backend = &s.get_persistence_algorithm();
    s.set_slice({1, 2, 1, 6, 4, 3, inf, inf, inf});
    s.update_persistence_computation(true);
    BOOST_CHECK(&s.get_persistence_algorithm() == backend);
    BOOST_CHECK(s.get_current_order() == (std::vector<Index>{0, 2, 1, 7, 5, 4, 3, 8, 6}));
    test_barcode(s.template get_barcode<true>());
    test_barcode(s.template get_flat_barcode<false>());
  } else {
    s.initialize_persistence_computation(true);

    BOOST_CHECK(s.persistence_computation_is_initialized());
    BOOST_CHECK(s.get_current_order() == (std::vector<Index>{0, 2, 1, 5, 4, 3}));

    test_barcode_ignore_inf(s.template get_barcode<true>());
    test_barcode_ignore_inf(s.template get_barcode<false>());
    test_barcode_ignore_inf(s.template get_flat_barcode<true>());
    test_barcode_ignore_inf(s.template get_flat_barcode<false>());
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_persistence, Config, list_of_tested_variants) {
  using Fil = typename Config::grade_type;

  auto cpx = build_simple_input_complex<Fil>();

  Slicer s(cpx, Config::factory());
  test_slicer_persistence(s);
  Thread_safe_slicer wc = s.fresh_worker();
  test_slicer_persistence(wc);
  Thread_safe_slicer tss(s);
  test_slicer_persistence(tss);
}

using list_of_tested_variants2 =
    boost::mpl::list<runtime_test::Matrix_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Matrix_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::Chain>,
                     runtime_test::Vineyard_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Vineyard_case<Flat_MFV, Gudhi::multi_persistence::Matrix_form::Chain>,
                     runtime_test::Matrix_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Matrix_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::Chain>,
                     runtime_test::Vineyard_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::RU>,
                     runtime_test::Vineyard_case<Nested_MFV, Gudhi::multi_persistence::Matrix_form::Chain>>;

template <class Slicer>
void test_slicer_vineyard(Slicer& s) {
  auto inf = std::numeric_limits<T>::infinity();

  s.set_slice({1, 2, 1, 6, 4, 3, inf, inf, inf});
  s.initialize_persistence_computation(false);

  Test_multi_dimensional_barcode bc = get_barcode(s.get_barcode());
  BOOST_CHECK_EQUAL(bc.size(), 3);
  BOOST_CHECK_EQUAL(bc[0].size(), 4);
  BOOST_CHECK(bc[0][0] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[0][1] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[0][2] == (std::pair<T, T>(2, 4)));
  BOOST_CHECK(bc[0][3] == (std::pair<T, T>(inf, inf)));
  BOOST_CHECK_EQUAL(bc[1].size(), 1);
  BOOST_CHECK(bc[1][0] == (std::pair<T, T>(6, inf)));
  BOOST_CHECK_EQUAL(bc[2].size(), 0);

  s.push_to(Line<T>({0, 1, 1}));
  s.update_persistence_computation();

  bc = get_barcode(s.get_barcode());
  BOOST_CHECK_EQUAL(bc.size(), 3);
  BOOST_CHECK_EQUAL(bc[0].size(), 4);
  BOOST_CHECK(bc[0][0] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[0][1] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[0][2] == (std::pair<T, T>(2, 4)));
  BOOST_CHECK(bc[0][3] == (std::pair<T, T>(7, 7)));
  BOOST_CHECK_EQUAL(bc[1].size(), 1);
  BOOST_CHECK(bc[1][0] == (std::pair<T, T>(6, 6)));
  BOOST_CHECK_EQUAL(bc[2].size(), 0);

  s.push_to(Line<T>({2, 4, 2}));
  s.update_persistence_computation();

  bc = get_barcode(s.get_barcode());
  BOOST_CHECK_EQUAL(bc.size(), 3);
  BOOST_CHECK_EQUAL(bc[0].size(), 4);
  BOOST_CHECK(bc[0][0] == (std::pair<T, T>(-1, inf)));
  BOOST_CHECK(bc[0][1] == (std::pair<T, T>(0, 1)));
  BOOST_CHECK(bc[0][2] == (std::pair<T, T>(1, 3)));
  BOOST_CHECK(bc[0][3] == (std::pair<T, T>(6, 6)));
  BOOST_CHECK_EQUAL(bc[1].size(), 1);
  BOOST_CHECK(bc[1][0] == (std::pair<T, T>(4, 4)));
  BOOST_CHECK_EQUAL(bc[2].size(), 0);

  s.push_to(Line<T>({2, 1, 0}));
  s.update_persistence_computation();

  bc = get_barcode(s.get_barcode());
  BOOST_CHECK_EQUAL(bc.size(), 3);
  BOOST_CHECK_EQUAL(bc[0].size(), 4);
  BOOST_CHECK(bc[0][0] == (std::pair<T, T>(1, inf)));
  BOOST_CHECK(bc[0][1] == (std::pair<T, T>(2, 3)));
  BOOST_CHECK(bc[0][2] == (std::pair<T, T>(3, 5)));
  BOOST_CHECK(bc[0][3] == (std::pair<T, T>(8, 8)));
  BOOST_CHECK_EQUAL(bc[1].size(), 1);
  BOOST_CHECK(bc[1][0] == (std::pair<T, T>(5, 6)));
  BOOST_CHECK_EQUAL(bc[2].size(), 0);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_vineyard, Config, list_of_tested_variants2) {
  using Fil = typename Config::grade_type;

  auto cpx = build_simple_input_complex<Fil>();

  Slicer s(cpx, Config::factory());
  test_slicer_vineyard(s);
  Thread_safe_slicer wc = s.fresh_worker();
  test_slicer_vineyard(wc);
  Thread_safe_slicer tss(s);
  test_slicer_vineyard(tss);
}

template <class Slicer>
void test_slicer_rep_cycles(Slicer& s) {
  using Cycle = typename Slicer::Cycle;

  s.set_slice({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13});
  s.initialize_persistence_computation(false);

  std::vector<std::vector<Cycle>> cycles = s.get_representative_cycles();

  BOOST_CHECK_EQUAL(cycles.size(), 3);

  BOOST_CHECK_EQUAL(cycles[0].size(), 5);
  BOOST_CHECK(cycles[0][0] == Cycle({0}));
  BOOST_CHECK(cycles[0][1] == Cycle({0, 1}));
  BOOST_CHECK(cycles[0][2] == Cycle({0, 2}));
  BOOST_CHECK(cycles[0][3] == Cycle({0, 3}));
  BOOST_CHECK(cycles[0][4] == Cycle({0, 4}));

  BOOST_CHECK_EQUAL(cycles[1].size(), 3);
  BOOST_CHECK(cycles[1][0] == Cycle({5, 6, 7}));
  BOOST_CHECK(cycles[1][1] == Cycle({8, 9, 10}));
  BOOST_CHECK(cycles[1][2] == Cycle({6, 9, 11}));

  BOOST_CHECK_EQUAL(cycles[2].size(), 0);

  std::vector<Cycle> cyclesDim = s.get_representative_cycles_in_dim(0, false);

  BOOST_CHECK_EQUAL(cyclesDim.size(), 5);
  BOOST_CHECK(cyclesDim[0] == Cycle({0}));
  BOOST_CHECK(cyclesDim[1] == Cycle({0, 1}));
  BOOST_CHECK(cyclesDim[2] == Cycle({0, 2}));
  BOOST_CHECK(cyclesDim[3] == Cycle({0, 3}));
  BOOST_CHECK(cyclesDim[4] == Cycle({0, 4}));

  cyclesDim = s.get_representative_cycles_in_dim(1, false);

  BOOST_CHECK_EQUAL(cyclesDim.size(), 3);
  BOOST_CHECK(cyclesDim[0] == Cycle({5, 6, 7}));
  BOOST_CHECK(cyclesDim[1] == Cycle({8, 9, 10}));
  BOOST_CHECK(cyclesDim[2] == Cycle({6, 9, 11}));

  cyclesDim = s.get_representative_cycles_in_dim(2, false);

  BOOST_CHECK_EQUAL(cyclesDim.size(), 0);

  BOOST_CHECK((s.get_most_persistent_cycle(0, false) == Cycle({0})));
  BOOST_CHECK((s.get_most_persistent_cycle(1, false) == Cycle({6, 9, 11})));
  BOOST_CHECK((s.get_most_persistent_cycle(2, false) == Cycle()));

  BOOST_CHECK((s.get_n_most_persistent_cycles(0, 1, false)[0] == Cycle({0})));
  BOOST_CHECK((s.get_n_most_persistent_cycles(1, 1, false)[0] == Cycle({6, 9, 11})));
  BOOST_CHECK((s.get_n_most_persistent_cycles(2, 1, false).empty()));

  std::vector<Cycle> persCycles = s.get_n_most_persistent_cycles(0, 3, false);
  BOOST_CHECK_EQUAL(persCycles.size(), 3);
  BOOST_CHECK(persCycles[0] == Cycle({0}));
  BOOST_CHECK(persCycles[1] == Cycle({0, 3}) || persCycles[1] == Cycle({0, 2}));  // same length
  BOOST_CHECK((persCycles[2] == Cycle({0, 2}) || persCycles[2] == Cycle({0, 3})) && persCycles[2] != persCycles[1]);

  persCycles = s.get_n_most_persistent_cycles(1, 3, false);
  BOOST_CHECK_EQUAL(persCycles.size(), 3);
  BOOST_CHECK(persCycles[0] == Cycle({6, 9, 11}));
  BOOST_CHECK(persCycles[1] == Cycle({5, 6, 7}));
  BOOST_CHECK(persCycles[2] == Cycle({8, 9, 10}));

  persCycles = s.get_n_most_persistent_cycles(2, 3, false);
  BOOST_CHECK_EQUAL(persCycles.size(), 0);
}

template <class Slicer>
void test_slicer_rep_cycles2(Slicer& s) {
  using Cycle = typename Slicer::Cycle;

  s.set_slice({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14});
  s.initialize_persistence_computation(false);

  BOOST_CHECK((s.get_most_persistent_cycle(0, true) == Cycle({0})));
  BOOST_CHECK((s.get_most_persistent_cycle(1, true) == Cycle({5, 6, 7})));
  BOOST_CHECK((s.get_most_persistent_cycle(2, true) == Cycle()));

  BOOST_CHECK((s.get_n_most_persistent_cycles(0, 1, false)[0] == Cycle({0})));
  BOOST_CHECK((s.get_n_most_persistent_cycles(1, 1, false)[0] == Cycle({5, 6, 7})));
  BOOST_CHECK((s.get_n_most_persistent_cycles(2, 1, false).empty()));

  std::vector<Cycle> persCycles = s.get_n_most_persistent_cycles(0, 3, true);
  BOOST_CHECK_EQUAL(persCycles.size(), 3);
  BOOST_CHECK(persCycles[0] == Cycle({0}));
  BOOST_CHECK(persCycles[1] == Cycle({0, 3}) || persCycles[1] == Cycle({0, 2}));  // same length
  BOOST_CHECK((persCycles[2] == Cycle({0, 2}) || persCycles[2] == Cycle({0, 3})) && persCycles[2] != persCycles[1]);

  persCycles = s.get_n_most_persistent_cycles(1, 3, true);
  BOOST_CHECK_EQUAL(persCycles.size(), 3);
  BOOST_CHECK(persCycles[0] == Cycle({5, 6, 7}));
  BOOST_CHECK(persCycles[1] == Cycle({8, 9, 10}));
  BOOST_CHECK(persCycles[2] == Cycle({6, 9, 11}));

  persCycles = s.get_n_most_persistent_cycles(2, 3, true);
  BOOST_CHECK_EQUAL(persCycles.size(), 0);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_rep_cycles, Config, list_of_tested_variants2) {
  using Fil = typename Config::grade_type;

  auto cpx = build_rep_cycle_input_complex<Fil>();

  Slicer s(cpx, Config::factory());
  test_slicer_rep_cycles(s);
  Thread_safe_slicer wc = s.fresh_worker();
  test_slicer_rep_cycles(wc);
  Thread_safe_slicer tss(s);
  test_slicer_rep_cycles(tss);

  cpx = build_rep_cycle_input_complex2<Fil>();

  Slicer s2(cpx, Config::factory());
  test_slicer_rep_cycles2(s2);
  Thread_safe_slicer wc2 = s2.fresh_worker();
  test_slicer_rep_cycles2(wc2);
  Thread_safe_slicer tss2(s2);
  test_slicer_rep_cycles2(tss2);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_serialization, Config, list_of_tested_variants) {
  using Fil = typename Config::grade_type;

  Slicer s(build_simple_input_complex<Fil>(), Config::factory());
  s.set_slice({0, 1, 2, 3, 4, 5, 6, 7, 8});
  s.initialize_persistence_computation();
  char* buffer = new char[1024];
  char* ptr = buffer;

  std::size_t serSize = get_serialization_size_of(s);
  ptr = serialize_value_to_char_buffer(s, ptr);
  BOOST_CHECK_EQUAL(serSize, ptr - buffer);

  Slicer copy({}, Config::factory());
  const char* c_ptr = buffer;
  c_ptr = deserialize_value_from_char_buffer(copy, c_ptr);
  BOOST_CHECK_EQUAL(serSize, c_ptr - buffer);

  BOOST_CHECK(s == copy);
  BOOST_CHECK(s.get_slice() == copy.get_slice());
  BOOST_CHECK(!copy.persistence_computation_is_initialized());
  const auto barcode = s.get_flat_barcode();
  std::vector<char> bytes(buffer, buffer + serSize);
  auto malformed = bytes;
  malformed[0] ^= 1;
  BOOST_CHECK_THROW(deserialize_value_from_char_buffer(s, std::span<const char>(malformed)), std::invalid_argument);
  BOOST_CHECK_THROW(deserialize_value_from_char_buffer(s, std::span<const char>(bytes.data(), bytes.size() - 1)),
                    std::invalid_argument);
  auto trailing = bytes;
  trailing.push_back('\0');
  BOOST_CHECK_THROW(deserialize_value_from_char_buffer(s, std::span<const char>(trailing)), std::invalid_argument);
  BOOST_CHECK(s.persistence_computation_is_initialized());
  BOOST_CHECK(s.get_flat_barcode() == barcode);
  BOOST_CHECK(s == copy);
  BOOST_CHECK(s.get_slice() == copy.get_slice());
  const auto end = deserialize_value_from_char_buffer(copy, std::span<const char>(bytes));
  BOOST_CHECK(end == bytes.data() + bytes.size());
  BOOST_CHECK(s == copy);
  BOOST_CHECK(s.get_slice() == copy.get_slice());
  BOOST_CHECK(!copy.persistence_computation_is_initialized());

  delete[] buffer;
}

namespace {
bool reject_backend_construction = false;
std::unique_ptr<Gudhi::multi_persistence::Persistence_backend> transactional_test_factory() {
  if (reject_backend_construction) throw std::runtime_error("Injected backend construction failure.");
  return Gudhi::multi_persistence::make_matrix_persistence_backend<
      Gudhi::persistence_matrix::Column_types::UNORDERED_SET, Gudhi::multi_persistence::Matrix_form::RU>();
}
Multi_parameter_filtered_complex lifetime_complex(double second_birth = 1) {
  return runtime_test::complex<Flat_MFV>({{}, {}, {0, 1}}, {0, 0, 1}, {{0, 0}, {second_birth, second_birth}, {2, 2}});
}
}  // namespace

BOOST_AUTO_TEST_CASE_TEMPLATE(owning_worker_lifetimes_and_assignments, Config, list_of_tested_variants) {
  using Fil = typename Config::grade_type;
  auto escaped = [&] {
    Slicer parent(lifetime_complex(), Config::factory());
    parent.set_slice({0, 1, 2});
    parent.initialize_persistence_computation();
    return parent.clone();
  }();
  const auto expected = escaped.template get_flat_barcode<false>();
  BOOST_CHECK(escaped.persistence_computation_is_initialized());
  BOOST_CHECK(escaped.template get_flat_barcode<false>() == expected);

  auto escapedFresh = [&] {
    Slicer parent(lifetime_complex(), Config::factory());
    parent.set_slice({0, 1, 2});
    parent.initialize_persistence_computation();
    return parent.fresh_worker();
  }();
  BOOST_CHECK(!escapedFresh.persistence_computation_is_initialized());
  BOOST_CHECK(escapedFresh.get_slice() == escaped.get_slice());
  escapedFresh.initialize_persistence_computation();
  BOOST_CHECK(escapedFresh.template get_flat_barcode<false>() == expected);

  Slicer parent(lifetime_complex(), Config::factory());
  parent.set_slice({0, 1, 2});
  parent.initialize_persistence_computation();
  auto retainedWorker = parent.clone();
  const auto retainedSnapshot = parent.get_filtered_complex();
  const auto topology = retainedSnapshot.topology_view();
  const auto grades = retainedSnapshot.grade_view();
  Slicer moved(std::move(parent));
  BOOST_CHECK(moved.template get_flat_barcode<false>() == expected);
  BOOST_CHECK_EQUAL(parent.get_number_of_cycle_generators(), 0);
  BOOST_CHECK_EQUAL(parent.get_number_of_parameters(), 0);
  BOOST_CHECK_EQUAL(parent.topology_view().boundary_offsets.size(), 1);
  BOOST_CHECK_EQUAL(parent.topology_view().boundary_offsets[0], 0);
  BOOST_CHECK(parent.get_slice().empty());
  BOOST_CHECK(!parent.persistence_computation_is_initialized());
  moved = Slicer(lifetime_complex(0.5), Config::factory());
  BOOST_CHECK(retainedWorker.template get_flat_barcode<false>() == expected);
  BOOST_CHECK_EQUAL(topology.size(), 3);
  BOOST_CHECK_EQUAL(topology.boundary(2)[0], 0);
  BOOST_CHECK_EQUAL(topology.boundary(2)[1], 1);
  BOOST_CHECK(grades.scalar == Gudhi::multi_persistence::Grade_scalar::Float64);
  BOOST_CHECK_EQUAL(static_cast<const double*>(grades.values)[2], 1);
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(retainedSnapshot)[1](0, 0), 1);

  Slicer copied(retainedSnapshot, Config::factory());
  copied.set_slice({0, 1, 2});
  copied.initialize_persistence_computation();
  Slicer assigned(lifetime_complex(0.5), Config::factory());
  assigned = copied;
  BOOST_CHECK(!assigned.persistence_computation_is_initialized());
  BOOST_CHECK(assigned.get_slice() == copied.get_slice());
  assigned = assigned;
  BOOST_CHECK(assigned.get_filtered_complex() == retainedSnapshot);
  assigned.initialize_persistence_computation();
  BOOST_CHECK(assigned.template get_flat_barcode<false>() == expected);

  auto target = Slicer(lifetime_complex(0.5), Config::factory()).fresh_worker();
  target = retainedWorker;
  target = target;
  BOOST_CHECK(target.persistence_computation_is_initialized());
  BOOST_CHECK(target.get_filtered_complex() == retainedSnapshot);
  BOOST_CHECK(target.template get_flat_barcode<false>() == expected);
  retainedWorker = Slicer(lifetime_complex(0.5), Config::factory()).fresh_worker();
  BOOST_CHECK(target.template get_flat_barcode<false>() == expected);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(initialized_clone_diverges_without_mutating_source, Config, list_of_tested_variants) {
  Slicer parent(lifetime_complex(), Config::factory());
  parent.set_slice({0, 1, 2});
  parent.initialize_persistence_computation();
  const auto original = parent.template get_flat_barcode<false>();
  const auto originalOrder = parent.get_current_order();
  auto clone = parent.clone();
  BOOST_CHECK(clone.persistence_computation_is_initialized());
  BOOST_CHECK(clone.template get_flat_barcode<false>() == original);
  clone.set_slice({5, 3, 7});
  clone.update_persistence_computation();
  auto changed = clone.template get_flat_barcode<false>();
  std::sort(changed.begin(), changed.end());
  const auto inf = std::numeric_limits<double>::infinity();
  const Flat_barcode expected = {{3, inf}, {5, 7}};
  BOOST_CHECK(changed == expected);
  BOOST_CHECK(parent.template get_flat_barcode<false>() == original);
  BOOST_CHECK(parent.get_current_order() == originalOrder);
  BOOST_CHECK(parent.get_slice() == (std::vector<double>{0, 1, 2}));
  auto fresh = clone.fresh();
  BOOST_CHECK(!fresh.persistence_computation_is_initialized());
  BOOST_CHECK(fresh.get_slice() == clone.get_slice());
  fresh.initialize_persistence_computation();
  auto recomputed = fresh.template get_flat_barcode<false>();
  std::sort(recomputed.begin(), recomputed.end());
  BOOST_CHECK(recomputed == changed);
}

BOOST_AUTO_TEST_CASE(transactional_replacement_failure_preserves_initialized_state) {
  Slicer parent(lifetime_complex(), transactional_test_factory);
  parent.set_slice({0, 1, 2});
  parent.initialize_persistence_computation();
  const auto snapshot = parent.get_filtered_complex();
  const auto order = parent.get_current_order();
  const auto barcode = parent.get_flat_barcode();
  auto worker = parent.clone();
  const auto replacement = lifetime_complex(0.5);
  reject_backend_construction = true;
  BOOST_CHECK_THROW(parent.replace_complex(replacement), std::runtime_error);
  reject_backend_construction = false;
  BOOST_CHECK(parent.get_filtered_complex() == snapshot);
  BOOST_CHECK(parent.persistence_computation_is_initialized());
  BOOST_CHECK(parent.get_current_order() == order);
  BOOST_CHECK(parent.get_flat_barcode() == barcode);
  BOOST_CHECK(parent.get_slice() == (std::vector<double>{0, 1, 2}));
  BOOST_CHECK(worker.get_flat_barcode() == barcode);

  BOOST_CHECK_THROW(parent.coarsen_on_grid({{0, 1}}), std::invalid_argument);
  BOOST_CHECK(parent.get_filtered_complex() == snapshot);
  BOOST_CHECK(parent.get_flat_barcode() == barcode);
  parent.replace_complex(replacement);
  BOOST_CHECK(!parent.persistence_computation_is_initialized());
  BOOST_CHECK(parent.get_filtered_complex() == replacement);
  BOOST_CHECK(worker.get_filtered_complex() == snapshot);
  BOOST_CHECK(worker.get_flat_barcode() == barcode);
}

BOOST_AUTO_TEST_CASE(slicer_serialization_preserves_exact_int64_grades) {
  using namespace Gudhi::multi_persistence;
  const std::int64_t big = INT64_C(9007199254740993);
  const auto negativeInfinity = std::numeric_limits<std::int64_t>::lowest();
  const auto positiveInfinity = std::numeric_limits<std::int64_t>::max();
  const std::vector<std::vector<std::int64_t>> grades = {{big, negativeInfinity}, {positiveInfinity, big + 2}};
  Slicer source(
      Multi_parameter_filtered_complex(runtime_test::Boundaries{{}, {}}, runtime_test::Dimensions{0, 0}, grades));
  source.set_slice({1.25, 2.5});
  source.initialize_persistence_computation();
  std::vector<char> bytes(get_serialization_size_of(source));
  BOOST_CHECK(serialize_value_to_char_buffer(source, bytes.data()) == bytes.data() + bytes.size());
  Slicer restored;
  BOOST_CHECK(deserialize_value_from_char_buffer(restored, std::span<const char>(bytes)) ==
              bytes.data() + bytes.size());
  BOOST_CHECK(restored.get_filtered_complex() == source.get_filtered_complex());
  const auto view = restored.grade_view();
  BOOST_CHECK(view.scalar == Grade_scalar::Int64);
  BOOST_REQUIRE_EQUAL(view.value_count, 4);
  const auto values = static_cast<const std::int64_t*>(view.values);
  BOOST_CHECK_EQUAL(values[0], big);
  BOOST_CHECK_EQUAL(values[1], negativeInfinity);
  BOOST_CHECK_EQUAL(values[2], positiveInfinity);
  BOOST_CHECK_EQUAL(values[3], big + 2);
  BOOST_CHECK(restored.get_slice() == (std::vector<double>{1.25, 2.5}));
  BOOST_CHECK(!restored.persistence_computation_is_initialized());
  BOOST_CHECK(source.persistence_computation_is_initialized());
}

BOOST_AUTO_TEST_CASE(slice_sweep_uses_fresh_persistence_per_block) {
  using namespace Gudhi::multi_persistence;
#ifdef GUDHI_USE_TBB
  // Reusing a thread for another block must still start a new vineyard.
  tbb::global_control singleThread(tbb::global_control::max_allowed_parallelism, 1);
#endif
  const Slicer slicer(build_rep_cycle_input_complex<Flat_MFV>(),
                      runtime_test::Vineyard_case<Flat_MFV, Matrix_form::RU>::factory());
  const std::vector<int> degrees{0, 1};
  const detail::Line_family family(std::vector<int>{17, 11}, false);
  for (int jobs : {1, 3, 19}) {
    std::vector<int> visits(family.path_count(), 0);
    std::atomic<int> initializations{0};
    const detail::Slice_sweep sweep(slicer, family, degrees, true, jobs);
    sweep.for_each_path([&](auto& worker, const auto& path) {
      ++visits[path[1]];
      if (!worker.worker.persistence_computation_is_initialized()) ++initializations;
      sweep.for_each_bar(worker, path, [](auto, auto, auto) {});
    });
#ifdef GUDHI_USE_TBB
    BOOST_CHECK_EQUAL(initializations.load(), std::min<int>(jobs, family.path_count()));
#else
    BOOST_CHECK_EQUAL(initializations.load(), 1);
#endif
    for (int count : visits) BOOST_CHECK_EQUAL(count, 1);
  }
  BOOST_CHECK(!slicer.persistence_computation_is_initialized());
}

BOOST_AUTO_TEST_CASE_TEMPLATE(parallel_slice_sweeps_preserve_invariants, Config, list_of_tested_variants) {
  using namespace Gudhi::multi_persistence;
  const Slicer slicer(build_rep_cycle_input_complex<typename Config::grade_type>(), Config::factory());
  const std::vector<int> shape{17, 11}, degrees{0, 1};
  const auto hilbert = compute_sparse_hilbert_signed_measure<int, I>(slicer, shape, degrees, false, true, false, 1);
  const auto rank = compute_rank_invariant<int, I>(slicer, shape, degrees, true, 1);
  for (int jobs : {2, 3, 0, -1}) {
    const auto parallelHilbert =
        compute_sparse_hilbert_signed_measure<int, I>(slicer, shape, degrees, false, true, false, jobs);
    BOOST_CHECK(parallelHilbert.coordinates == hilbert.coordinates);
    BOOST_CHECK(parallelHilbert.values == hilbert.values);
    const auto parallelRank = compute_rank_invariant<int, I>(slicer, shape, degrees, true, jobs);
    BOOST_CHECK(parallelRank == rank);
  }
  BOOST_CHECK(!slicer.persistence_computation_is_initialized());
}

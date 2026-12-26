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
#include <initializer_list>
#include <limits>
#include <vector>

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE "multi_persistence"
#include <boost/test/unit_test.hpp>
#include <boost/mpl/list.hpp>

#include "runtime_test_fixtures.h"
#include <gudhi/Simplex_tree.h>
#include <gudhi/euler_signed_measure.h>
#include <gudhi/multi_simplex_tree_helpers.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_parameter_filtration_value.h>

using Gudhi::multi_filtration::Flat_array_filtration;
using Gudhi::multi_filtration::Multi_parameter_filtration_value;
using Gudhi::multi_persistence::make_multi_dimensional;
using Gudhi::multi_persistence::make_one_dimensional;
using Gudhi::multi_persistence::Simplex_tree_options_multidimensional_filtration;

template <typename T>
using Multi_options =
    Simplex_tree_options_multidimensional_filtration<Multi_parameter_filtration_value<Flat_array_filtration<T>>>;
template <typename T>
using Std_options = Simplex_tree_options_multidimensional_filtration<T>;
template <typename T>
using Multi_tree = Gudhi::Simplex_tree<Multi_options<T>>;
template <typename T>
using Std_tree = Gudhi::Simplex_tree<Std_options<T>>;

template <typename T>
Multi_tree<T> build_multi_simplex_tree() {
  Multi_tree<T> st;
  st.insert_simplex_and_subfaces({0, 1, 2}, std::initializer_list<T>{0, 1, 2});
  st.insert_simplex_and_subfaces({0, 1, 3}, std::initializer_list<T>{3, 4, 5});
  st.insert_simplex_and_subfaces({2, 3, 4}, std::initializer_list<T>{6, 7, 8});
  st.set_num_parameters(3);
  return st;
}

template <typename T>
Std_tree<T> build_std_simplex_tree() {
  Std_tree<T> st;
  st.insert_simplex_and_subfaces({0, 1, 2}, 1);
  st.insert_simplex_and_subfaces({0, 1, 3}, 4);
  st.insert_simplex_and_subfaces({2, 3, 4}, 7);
  return st;
}

template <typename T>
Multi_tree<T> build_proj_multi_simplex_tree() {
  Multi_tree<T> st;
  st.insert_simplex_and_subfaces({0, 1, 2}, std::initializer_list<T>{0, 1, 2});
  st.insert_simplex_and_subfaces({0, 1, 3}, std::initializer_list<T>{0, 4, 2});
  st.insert_simplex_and_subfaces({2, 3, 4}, std::initializer_list<T>{0, 7, 2});
  st.set_num_parameters(3);
  return st;
}

BOOST_AUTO_TEST_CASE(multi_simplex_tree_helpers) {
  Multi_tree<double> multi_st = build_multi_simplex_tree<double>();
  Std_tree<int> std_st = build_std_simplex_tree<int>();
  Multi_tree<float> proj_multi_st = build_proj_multi_simplex_tree<float>();

  Std_tree<int> test1 = make_one_dimensional<Std_options<int>>(multi_st, 1);
  BOOST_CHECK(test1 == std_st);

  Multi_tree<float> test2 =
      make_multi_dimensional<Multi_options<float>>(std_st, std::initializer_list<float>{0, 3, 2}, 1);
  BOOST_CHECK(test2 == proj_multi_st);
}

BOOST_AUTO_TEST_CASE(euler_signed_measure_grid_bounds) {
  Multi_tree<double> st;
  const double inf = std::numeric_limits<double>::infinity();
  st.insert_simplex({0}, std::initializer_list<double>{-inf, 1});
  st.insert_simplex({1}, std::initializer_list<double>{-2, 1});
  st.insert_simplex({2}, std::initializer_list<double>{-inf, 2});
  st.insert_simplex({3}, std::initializer_list<double>{0, inf});
  st.set_num_parameters(2);

  const auto sm = Gudhi::multi_persistence::get_euler_signed_measure<int, int>(st, std::vector<int>{2, 2}, false);
  BOOST_CHECK((sm.coordinates == std::vector<int>{0, 1}));
  BOOST_CHECK((sm.values == std::vector<int>{2}));
}

BOOST_AUTO_TEST_CASE(common_complex_simplex_tree_roundtrip) {
  using Fil = Multi_options<double>::Filtration_value;
  const auto original = build_multi_simplex_tree<double>();
  auto input = original;
  const auto complex = Gudhi::multi_persistence::build_complex_from_simplex_tree<Fil>(input);
  BOOST_CHECK(input == original);
  auto restored = Gudhi::multi_persistence::build_simplex_tree_from_complex<Multi_options<double>>(complex, 2);
  BOOST_CHECK(restored == original);
  const auto restoredComplex = Gudhi::multi_persistence::build_complex_from_simplex_tree<Fil>(restored);
  BOOST_CHECK(restoredComplex == complex);

  auto edges = Gudhi::multi_persistence::build_simplex_tree_from_complex<Multi_options<double>>(complex, 1);
  const auto edgeComplex = Gudhi::multi_persistence::build_complex_from_simplex_tree<Fil>(edges);
  BOOST_CHECK(edgeComplex == complex.prune(1).complex);
}

BOOST_AUTO_TEST_CASE(degree_filtration_of_edgeless_tree) {
  using Fil = Multi_parameter_filtration_value<Gudhi::multi_filtration::Degree_bifiltration<double>>;
  using Degree_tree = Gudhi::Simplex_tree<Simplex_tree_options_multidimensional_filtration<Fil>>;
  Std_tree<double> input;
  input.insert_simplex_and_subfaces({4}, 1.5);
  input.insert_simplex_and_subfaces({927}, 3.0);

  const auto out = Gudhi::multi_persistence::build_degree_filtration<Degree_tree>(input, std::array{0, 1});
  BOOST_CHECK_EQUAL(out.num_vertices(), 2);
  BOOST_CHECK_EQUAL(out.num_parameters(), 2);
  for (int vertex : {4, 927}) {
    const auto cell = out.find(std::array{vertex});
    BOOST_REQUIRE(cell != out.null_simplex());
    const auto& grade = out.filtration(cell);
    BOOST_REQUIRE_EQUAL(grade.num_generators(), 2);
    BOOST_CHECK_EQUAL(grade(0, 0), Fil::T_inf);
    BOOST_CHECK_EQUAL(grade(1, 0), input.filtration(input.find(std::array{vertex})));
  }
}

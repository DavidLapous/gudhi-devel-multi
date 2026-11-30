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
#include <cmath>
#include <cstdint>
#include <limits>
#include <initializer_list>

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE "multi_persistence"
#include <boost/test/unit_test.hpp>
#include <boost/mpl/list.hpp>

#include <gudhi/Simplex_tree.h>
#include "runtime_test_fixtures.h"
#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Multi_filtration/Nested_array_filtration.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/slicer_helpers.h>
#include <gudhi/Slicer.h>
#include <gudhi/multi_simplex_tree_helpers.h>

using Gudhi::multi_filtration::Flat_array_filtration;
using Gudhi::multi_filtration::Multi_parameter_filtration_value;
using Gudhi::multi_filtration::Nested_array_filtration;
using Gudhi::multi_persistence::build_complex_from_bitmap;
using Gudhi::multi_persistence::build_complex_from_scc_file;
using Gudhi::multi_persistence::build_complex_from_simplex_tree;
using Gudhi::multi_persistence::build_slicer_from_bitmap;
using Gudhi::multi_persistence::build_slicer_from_scc_file;
using Gudhi::multi_persistence::build_slicer_from_simplex_tree;
using Gudhi::multi_persistence::Multi_parameter_filtered_complex;
using Gudhi::multi_persistence::Simplex_tree_options_multidimensional_filtration;
using Gudhi::multi_persistence::Slicer;
using Gudhi::multi_persistence::write_complex_to_scc_file;

using list_of_tested_variants = boost::mpl::list<Multi_parameter_filtration_value<Flat_array_filtration<double>>,
                                                 Multi_parameter_filtration_value<Nested_array_filtration<double>>>;

using I = std::uint32_t;
using D = int;

template <class Fil>
Multi_parameter_filtered_complex build_input_complex() {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;

  BC bc = {{}, {}, {}, {}, {}, {0, 4}, {1, 4}, {0, 1}, {2, 4}, {3, 4}, {2, 3}, {1, 3}, {5, 6, 7}, {8, 9, 10}};

  DC dc = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2};

  FC fc = {ini{0.636869, 0.0729406},
           ini{1.27032, 0.0729406},
           ini{0.686347, 0.188994},
           ini{1.27611, 0.188994},
           ini{0.144742, 0.2130470},
           ini{0.287974, 0.2130470},
           ini{0.151118, 0.2130471},
           ini{0.29683, 0.2130471},
           ini{0.232049, 0.226328},
           ini{0.416981, 0.226328},
           ini{0.454557, 0.226328},
           ini{0.635158, 0.226328},
           ini{0.639283, 0.226328},
           ini{0.82801, 0.226328}};

  return runtime_test::complex<Fil>(bc, dc, fc);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_scc_file_io, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;

  const std::string& filePath = "scc_test.txt";
  int degree = 1;
  bool rivetCompatible = false;
  bool ignoreLastGenerators = false;
  bool reverse = false;
  int dimShift = 0;

  Complex in_cpx = build_input_complex<Fil>();
  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  auto out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  write_slicer_to_scc_file(filePath, Slicer(in_cpx), degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  Slicer out_slicer = build_slicer_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(runtime_test::boundaries(out_slicer) == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(runtime_test::dimensions(out_slicer) == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(runtime_test::values<Fil>(out_slicer) == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(out_slicer.get_max_dimension(), out_cpx.get_max_dimension());

  // columns within a same dimension are reversed in order when reverse == false
  BC bc = {{}, {}, {}, {}, {}, {1, 3}, {1, 2}, {0, 1}, {0, 2}, {3, 4}, {0, 3}, {0, 4}, {6, 7, 8}, {9, 10, 11}};
  DC dc = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2};
  FC fc = {ini{0.144742, 0.2130470},
           ini{1.27611, 0.188994},
           ini{0.686347, 0.188994},
           ini{1.27032, 0.0729406},
           ini{0.636869, 0.0729406},
           ini{0.635158, 0.226328},
           ini{0.454557, 0.226328},
           ini{0.416981, 0.226328},
           ini{0.232049, 0.226328},
           ini{0.29683, 0.2130471},
           ini{0.151118, 0.2130471},
           ini{0.287974, 0.2130470},
           ini{0.82801, 0.226328},
           ini{0.639283, 0.226328}};

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  rivetCompatible = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  rivetCompatible = false;
  reverse = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(runtime_test::boundaries(in_cpx) == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(runtime_test::dimensions(in_cpx) == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(runtime_test::values<Fil>(in_cpx) == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  ignoreLastGenerators = true;
  reverse = false;

  bc = {{}, {}, {}, {}, {}, {}, {}, {1, 2, 3}, {4, 5, 6}};
  dc = {1, 1, 1, 1, 1, 1, 1, 2, 2};
  fc = {ini{0.635158, 0.226328},
        ini{0.454557, 0.226328},
        ini{0.416981, 0.226328},
        ini{0.232049, 0.226328},
        ini{0.29683, 0.2130471},
        ini{0.151118, 0.2130471},
        ini{0.287974, 0.2130470},
        ini{0.82801, 0.226328},
        ini{0.639283, 0.226328}};

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(2, out_cpx.get_max_dimension());

  reverse = true;

  bc = {{}, {}, {}, {}, {}, {0, 4}, {1, 4}, {0, 1}, {2, 4}, {3, 4}, {2, 3}, {1, 3}};
  dc = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1};
  fc = {ini{0.636869, 0.0729406},
        ini{1.27032, 0.0729406},
        ini{0.686347, 0.188994},
        ini{1.27611, 0.188994},
        ini{0.144742, 0.2130470},
        ini{0.287974, 0.2130470},
        ini{0.151118, 0.2130471},
        ini{0.29683, 0.2130471},
        ini{0.232049, 0.226328},
        ini{0.416981, 0.226328},
        ini{0.454557, 0.226328},
        ini{0.635158, 0.226328}};

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(1, out_cpx.get_max_dimension());

  ignoreLastGenerators = false;
  reverse = false;
  degree = 0;
  dimShift = -1;

  bc = {{}, {}, {}, {}, {}, {1, 3}, {1, 2}, {0, 1}, {0, 2}, {3, 4}, {0, 3}, {0, 4}, {6, 7, 8}, {9, 10, 11}};
  dc = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2};
  fc = {ini{0.144742, 0.2130470},
        ini{1.27611, 0.188994},
        ini{0.686347, 0.188994},
        ini{1.27032, 0.0729406},
        ini{0.636869, 0.0729406},
        ini{0.635158, 0.226328},
        ini{0.454557, 0.226328},
        ini{0.416981, 0.226328},
        ini{0.232049, 0.226328},
        ini{0.29683, 0.2130471},
        ini{0.151118, 0.2130471},
        ini{0.287974, 0.2130470},
        ini{0.82801, 0.226328},
        ini{0.639283, 0.226328}};

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  reverse = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(runtime_test::boundaries(in_cpx) == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(runtime_test::dimensions(in_cpx) == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(runtime_test::values<Fil>(in_cpx) == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_scc_file_io2, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;

  const std::string& filePath = "scc_test.txt";
  int degree = 1;
  bool rivetCompatible = false;
  bool ignoreLastGenerators = false;
  bool reverse = false;
  int dimShift = 0;

  Complex in_cpx = runtime_test::complex<Fil>({{}, {}, {}}, {0, 0, 0}, {ini{0, 0}, ini{1, 1}, ini{2, 2}});
  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  auto out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  write_slicer_to_scc_file(filePath, Slicer(in_cpx), degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  Slicer out_slicer = build_slicer_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(runtime_test::boundaries(out_slicer) == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(runtime_test::dimensions(out_slicer) == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(runtime_test::values<Fil>(out_slicer) == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(out_slicer.get_max_dimension(), out_cpx.get_max_dimension());

  // columns within a same dimension are reversed in order when reverse == false
  BC bc = {{}, {}, {}};
  DC dc = {0, 0, 0};
  FC fc = {ini{2, 2}, ini{1, 1}, ini{0, 0}};

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  rivetCompatible = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  rivetCompatible = false;
  reverse = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(runtime_test::boundaries(in_cpx) == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(runtime_test::dimensions(in_cpx) == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(runtime_test::values<Fil>(in_cpx) == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  ignoreLastGenerators = true;
  reverse = false;

  bc = {};
  dc = {};
  fc = {};

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(-1, out_cpx.get_max_dimension());

  reverse = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(-1, out_cpx.get_max_dimension());

  ignoreLastGenerators = false;
  reverse = false;
  degree = 0;
  dimShift = -1;

  bc = {{}, {}, {}};
  dc = {0, 0, 0};
  fc = {ini{2, 2}, ini{1, 1}, ini{0, 0}};

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(bc == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());

  reverse = true;

  write_complex_to_scc_file(filePath, in_cpx, degree, rivetCompatible, ignoreLastGenerators, false, reverse);
  out_cpx = build_complex_from_scc_file<Fil>(filePath, rivetCompatible, reverse, dimShift);

  BOOST_CHECK(runtime_test::boundaries(in_cpx) == runtime_test::boundaries(out_cpx));
  BOOST_CHECK(runtime_test::dimensions(in_cpx) == runtime_test::dimensions(out_cpx));
  BOOST_CHECK(runtime_test::values<Fil>(in_cpx) == runtime_test::values<Fil>(out_cpx));
  BOOST_CHECK_EQUAL(in_cpx.get_max_dimension(), out_cpx.get_max_dimension());
}

BOOST_AUTO_TEST_CASE(scc_scalar_parsing) {
  using Gudhi::multi_persistence::detail::scc_io::parse_scalar;
  BOOST_CHECK_EQUAL(parse_scalar<double>("0.1"), 0.1);
  BOOST_CHECK_EQUAL(parse_scalar<float>("0.1"), 0.1f);
  BOOST_CHECK(std::signbit(parse_scalar<double>("-0")));
  BOOST_CHECK_EQUAL(parse_scalar<double>("-Infinity"), -std::numeric_limits<double>::infinity());
  for (const char* token : {"", " 1", "\t1", "+1", "0x1p3", "-0X1", "1e400", "1e-400", "1.5x"})
    BOOST_CHECK_THROW(parse_scalar<double>(token), std::invalid_argument);
  BOOST_CHECK_THROW(parse_scalar<float>("1e39"), std::invalid_argument);
#ifdef __APPLE__  // strto*_l flags subnormals with ERANGE; NaN is rejected while parsing instead of publishing
  BOOST_CHECK_EQUAL(parse_scalar<double>("5e-324"), std::numeric_limits<double>::denorm_min());
  BOOST_CHECK_EQUAL(parse_scalar<float>("1e-45"), std::numeric_limits<float>::denorm_min());
  BOOST_CHECK_THROW(parse_scalar<double>("nan"), std::invalid_argument);
#endif
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_bitmap_io, Fil, list_of_tested_variants) {
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;

  std::vector<Fil> vertexValues = {ini{0.636869, 0.0729406},
                                   ini{1.27032, 0.0729406},
                                   ini{0.686347, 0.188994},
                                   ini{1.27611, 0.188994},
                                   ini{0.144742, 0.2130470},
                                   ini{0.287974, 0.2130470},
                                   ini{0.151118, 0.2130471},
                                   ini{0.29683, 0.2130471},
                                   ini{0.232049, 0.226328}};
  std::vector<unsigned int> shape = {3, 3};

  auto cpx = build_complex_from_bitmap(vertexValues, shape);

  BC bc = {{},
           {},
           {},
           {},
           {},
           {},
           {},
           {},
           {},
           {0, 1},
           {1, 2},
           {0, 3},
           {1, 4},
           {2, 5},
           {3, 4},
           {4, 5},
           {3, 6},
           {4, 7},
           {5, 8},
           {6, 7},
           {7, 8},
           {9, 11, 12, 14},
           {10, 12, 13, 15},
           {14, 16, 17, 19},
           {15, 17, 18, 20}};
  DC dc = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2};
  FC fc = {ini{0.636869, 0.0729406},  // 0
           ini{1.27032, 0.0729406},   // 1
           ini{0.686347, 0.188994},   // 2
           ini{1.27611, 0.188994},    // 3
           ini{0.144742, 0.2130470},  // 4
           ini{0.287974, 0.2130470},  // 5
           ini{0.151118, 0.2130471},  // 6
           ini{0.29683, 0.2130471},   // 7
           ini{0.232049, 0.226328},   // 8
           ini{1.27032, 0.0729406},   // 0 1
           ini{1.27032, 0.188994},    // 1 2
           ini{1.27611, 0.188994},    // 0 3
           ini{1.27032, 0.2130470},   // 1 4
           ini{0.686347, 0.2130470},  // 2 5
           ini{1.27611, 0.2130470},   // 3 4
           ini{0.287974, 0.2130470},  // 4 5
           ini{1.27611, 0.2130471},   // 3 6
           ini{0.29683, 0.2130471},   // 4 7
           ini{0.287974, 0.226328},   // 5 8
           ini{0.29683, 0.2130471},   // 6 7
           ini{0.29683, 0.226328},    // 7 8
           ini{1.27611, 0.2130470},  ini{1.27032, 0.2130470}, ini{1.27611, 0.2130471}, ini{0.29683, 0.226328}};

  BOOST_CHECK(bc == runtime_test::boundaries(cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(cpx));
  BOOST_CHECK_EQUAL(2, cpx.get_max_dimension());

  auto slicer = build_slicer_from_bitmap(vertexValues, shape);

  BOOST_CHECK(bc == runtime_test::boundaries(slicer));
  BOOST_CHECK(dc == runtime_test::dimensions(slicer));
  BOOST_CHECK(fc == runtime_test::values<Fil>(slicer));
  BOOST_CHECK_EQUAL(2, slicer.get_max_dimension());
}

BOOST_AUTO_TEST_CASE_TEMPLATE(slicer_simplex_tree_io, Fil, list_of_tested_variants) {
  using ST = Gudhi::Simplex_tree<Simplex_tree_options_multidimensional_filtration<Fil>>;
  using Complex = Multi_parameter_filtered_complex;
  using FC = std::vector<Fil>;
  using BC = runtime_test::Boundaries;
  using DC = runtime_test::Dimensions;
  using ini = std::initializer_list<typename Fil::value_type>;
  // Will always be different from ST::Filtration_value
  using Fil2 = Multi_parameter_filtration_value<Flat_array_filtration<int>>;

  ST simplexTree;

  simplexTree.insert_simplex_and_subfaces({0, 1, 2}, ini{0, 3});
  simplexTree.insert_simplex_and_subfaces({1, 3}, ini{0, 4});
  simplexTree.insert_simplex_and_subfaces({4, 5}, ini{0, 6});
  simplexTree.insert_simplex_and_subfaces({3, 4, 5, 6}, ini{0, 5});
  simplexTree.insert_simplex_and_subfaces({2, 6}, ini{0, 7});
  simplexTree.insert_simplex_and_subfaces({3, 4}, ini{0, 8});
  simplexTree.insert_simplex_and_subfaces({0, 1, 2}, ini{0, 2});
  simplexTree.insert_simplex_and_subfaces({4, 5, 6}, ini{0, 4});
  simplexTree.insert_simplex_and_subfaces({2, 6}, ini{0, 1});
  simplexTree.insert_simplex_and_subfaces({1, 3}, ini{0, 8});

  auto cpx = build_complex_from_simplex_tree<Fil>(simplexTree);

  BC bc = {{},     {},     {},        {},           {},           {},           {},           {0, 1},
           {0, 2}, {1, 2}, {1, 3},    {2, 6},       {3, 4},       {3, 5},       {3, 6},       {4, 5},
           {4, 6}, {5, 6}, {7, 8, 9}, {12, 13, 15}, {12, 14, 16}, {13, 14, 17}, {15, 16, 17}, {19, 20, 21, 22}};
  DC dc = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3};
  FC fc = {ini{0, 2}, ini{0, 2}, ini{0, 1}, ini{0, 4}, ini{0, 4}, ini{0, 4}, ini{0, 1}, ini{0, 2},
           ini{0, 2}, ini{0, 2}, ini{0, 4}, ini{0, 1}, ini{0, 5}, ini{0, 5}, ini{0, 5}, ini{0, 4},
           ini{0, 4}, ini{0, 4}, ini{0, 2}, ini{0, 5}, ini{0, 5}, ini{0, 5}, ini{0, 4}, ini{0, 5}};

  BOOST_CHECK(bc == runtime_test::boundaries(cpx));
  BOOST_CHECK(dc == runtime_test::dimensions(cpx));
  BOOST_CHECK(fc == runtime_test::values<Fil>(cpx));
  BOOST_CHECK_EQUAL(3, cpx.get_max_dimension());

  auto slicer = build_slicer_from_simplex_tree<Fil>(simplexTree);

  BOOST_CHECK(bc == runtime_test::boundaries(slicer));
  BOOST_CHECK(dc == runtime_test::dimensions(slicer));
  BOOST_CHECK(fc == runtime_test::values<Fil>(slicer));
  BOOST_CHECK_EQUAL(3, slicer.get_max_dimension());

  auto slicer2 = build_slicer_from_simplex_tree<Fil2>(simplexTree);

  BOOST_CHECK(bc == runtime_test::boundaries(slicer2));
  BOOST_CHECK(dc == runtime_test::dimensions(slicer2));
  BOOST_CHECK_EQUAL(runtime_test::values<Fil>(slicer).size(), runtime_test::values<Fil>(slicer2).size());
  BOOST_CHECK_EQUAL(3, slicer2.get_max_dimension());
}

BOOST_AUTO_TEST_CASE(indexed_maximum_code_remains_finite_at_numeric_interchange) {
  using namespace Gudhi::multi_persistence;
  using Wide = Multi_parameter_filtration_value<Flat_array_filtration<std::int64_t>, false, false>;
  using Narrow = Multi_parameter_filtration_value<Flat_array_filtration<std::int32_t>, false, false>;
  using Float = Multi_parameter_filtration_value<Flat_array_filtration<float>, false, false>;
  const std::array<Chain_offset, 4> offsets{0, 0, 0, 0};
  const std::array<Chain_dimension, 3> dimensions{0, 0, 0};
  const std::array<Grade_index, 3> codes{std::numeric_limits<Grade_index>::max(), -1, -2};
  const std::array<Chain_offset, 1> axes{Chain_offset{1} << 31};
  const Multi_parameter_filtered_complex source(offsets, {}, dimensions, codes, 3, axes);
  const auto values = physical_filtration_values<Wide>(source);
  BOOST_CHECK_EQUAL(values[0](0, 0), std::numeric_limits<Grade_index>::max());
  BOOST_CHECK(values[0](0, 0) != Wide::T_inf);
  BOOST_CHECK_EQUAL(values[1](0, 0), Wide::T_m_inf);
  BOOST_CHECK_EQUAL(values[2](0, 0), Wide::T_inf);
  BOOST_CHECK_THROW(physical_filtration_values<Narrow>(source), std::overflow_error);
  BOOST_CHECK_THROW(physical_filtration_values<Float>(source), std::overflow_error);

  // Query the converted physical values; indexed projection requires a real grid.
  const std::vector<std::vector<std::int64_t>> physical_grades{{values[0](0, 0)}, {values[1](0, 0)}, {values[2](0, 0)}};
  Slicer slicer(Multi_parameter_filtered_complex(std::vector<std::vector<Cell_id>>(3),
                                                 std::vector<Chain_dimension>(3, 0), physical_grades));
  slicer.push_to(Line<double>({0}, {1}));
  slicer.initialize_persistence_computation(true);
  const auto bars = slicer.get_flat_barcode<false, double>();
  const std::vector<std::array<double, 2>> expected{
      {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()},
      {double(std::numeric_limits<Grade_index>::max()), std::numeric_limits<double>::infinity()}};
  BOOST_CHECK(bars == expected);
}

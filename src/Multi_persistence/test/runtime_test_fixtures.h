/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file runtime_test_fixtures.h
 * @author David Loiseaux
 * @brief Shared fixtures for packed multi-persistence tests.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_RUNTIME_TEST_FIXTURES_H_
#define GUDHI_MULTI_PERSISTENCE_RUNTIME_TEST_FIXTURES_H_

#include <algorithm>
#include <cstdint>
#include <vector>

#include <gudhi/Slicer.h>
#include <gudhi/slicer_helpers.h>
#include <gudhi/Multi_persistence/Persistence_backend_matrix.h>
#include <gudhi/Multi_persistence/Persistence_backend_vineyard.h>
#include <gudhi/Multi_persistence/Persistence_interface_cohomology.h>

namespace runtime_test {
using namespace Gudhi::multi_persistence;
using Boundaries = std::vector<std::vector<Cell_id>>;
using Dimensions = std::vector<Chain_dimension>;

// Test variants configure the same owner and worker, never a storage/backend type product.
template <class Grade, Backend_kind Kind = Backend_kind::Matrix, Matrix_form Form = Matrix_form::RU,
          bool Vineyard = false>
struct Case {
  using grade_type = Grade;
  static Backend_options options() { return {Kind, Form, Column_policy::IntrusiveSet, Vineyard}; }
  // The typed factory compiling exactly the variant described by options().
  static Backend_factory factory() {
    if constexpr (Kind == Backend_kind::Cohomology)
      return make_cohomology_persistence_backend;
    else if constexpr (Vineyard)
      return make_vineyard_persistence_backend<Column_policy::IntrusiveSet, Form>;
    else
      return make_matrix_persistence_backend<Column_policy::IntrusiveSet, Form>;
  }
};

template <class Fil, class Boundaries, class Dimensions>
Multi_parameter_filtered_complex complex(const Boundaries& boundaries, const Dimensions& dimensions,
                                         const std::vector<Fil>& values) {
  return complex_from_filtration_values(boundaries, dimensions, values);
}
template <class Fil>
Multi_parameter_filtered_complex complex(const Boundaries& boundaries, const Dimensions& dimensions,
                                         const std::vector<Fil>& values) {
  return complex_from_filtration_values(boundaries, dimensions, values);
}
inline Boundaries boundaries(const Multi_parameter_filtered_complex& complex) {
  Boundaries output(complex.num_cells());
  const auto topology = complex.topology_view();
  for (Cell_id cell = 0; cell < output.size(); ++cell) {
    const auto boundary = topology.boundary(cell);
    output[cell].assign(boundary.begin(), boundary.end());
  }
  return output;
}
inline Dimensions dimensions(const Multi_parameter_filtered_complex& complex) {
  const auto values = complex.get_dimensions();
  return {values.begin(), values.end()};
}
template <class Fil>
std::vector<Fil> values(const Multi_parameter_filtered_complex& complex) {
  return physical_filtration_values<Fil>(complex);
}
template <class Owner>
Boundaries boundaries(const Owner& owner) {
  return boundaries(owner.get_filtered_complex());
}
template <class Owner>
Dimensions dimensions(const Owner& owner) {
  return dimensions(owner.get_filtered_complex());
}
template <class Fil, class Owner>
std::vector<Fil> values(const Owner& owner) {
  return values<Fil>(owner.get_filtered_complex());
}
template <class Owner>
std::vector<Cell_id> boundary(const Owner& owner, Cell_id cell) {
  const auto view = owner.get_boundary(cell);
  return {view.begin(), view.end()};
}
}  // namespace runtime_test

#endif  // GUDHI_MULTI_PERSISTENCE_RUNTIME_TEST_FIXTURES_H_

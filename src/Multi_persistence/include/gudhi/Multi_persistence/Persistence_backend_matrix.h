/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Hannah Schreiber
 *
 *    Copyright (C) 2025 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Persistence_backend_matrix.h
 * @author Hannah Schreiber
 * @brief Typed factories of the matrix persistence backends without vineyard updates.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_
#define GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_

#include <memory>
#include <stdexcept>

#include <gudhi/persistence_matrix_options.h>
#include <gudhi/Multi_persistence/Persistence_backend.h>
#include <gudhi/Multi_persistence/Persistence_interface_homology.h>

namespace Gudhi::multi_persistence {

namespace detail {

template <Column_policy Column>
constexpr Gudhi::persistence_matrix::Column_types matrix_column_type() {
  if constexpr (Column == Column_policy::UnorderedSet)
    return Gudhi::persistence_matrix::Column_types::UNORDERED_SET;
  else if constexpr (Column == Column_policy::Vector)
    return Gudhi::persistence_matrix::Column_types::VECTOR;
  else
    return Gudhi::persistence_matrix::Column_types::INTRUSIVE_SET;
}

template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
struct Matrix_options : Gudhi::persistence_matrix::Default_options<Column, true> {
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  static constexpr bool has_column_pairings = true;
  static constexpr bool can_retrieve_representative_cycles = Form != Matrix_form::R;
  static constexpr bool is_of_boundary_type = Form != Matrix_form::Chain;
  static constexpr auto column_indexation_type = Gudhi::persistence_matrix::Column_indexation_types::POSITION;
};

// Invalid forms keep their historical messages; any other mismatch between the runtime metadata carried by a worker
// and the variant compiled by its factory is rejected instead of being silently reinterpreted.
template <Column_policy Column, Matrix_form Form, bool Vineyard>
void check_matrix_factory_options(const Backend_options& options) {
  if (options.kind != Backend_kind::Matrix)
    throw std::invalid_argument("A matrix persistence backend factory requires Matrix backend options.");
  if (options.vineyard && options.matrix == Matrix_form::R)
    throw std::invalid_argument("The R matrix does not support vineyard updates; select RU or Chain.");
  if (options.column != Column || options.matrix != Form || options.vineyard != Vineyard)
    throw std::invalid_argument(
        "Backend options do not match the matrix form, column policy or vineyard mode "
        "compiled by this persistence backend factory.");
}

}  // namespace detail

/**
 * @ingroup multi_persistence
 *
 * @brief Typed @ref Backend_factory of the matrix backend without vineyard updates, with matrix form @p Form and
 * column policy @p Column. Only this variant is compiled. The options passed to it must be
 * `{Backend_kind::Matrix, Form, Column, false}`; otherwise `std::invalid_argument` is thrown.
 *
 * `make_matrix_persistence_backend<Column_policy::UnorderedSet, Matrix_form::RU>` is the factory of
 * `Slicer(complex)` and `Thread_safe_slicer(complex)`. Any other variant is selected explicitly, e.g.
 * `Slicer(complex, {Backend_kind::Matrix, Matrix_form::R, Column_policy::Vector, false},
 * make_matrix_persistence_backend<Column_policy::Vector, Matrix_form::R>)`.
 */
template <Column_policy Column, Matrix_form Form>
std::unique_ptr<Persistence_backend> make_matrix_persistence_backend(const Backend_options& options) {
  detail::check_matrix_factory_options<Column, Form, false>(options);
  return std::make_unique<
      Persistence_interface_homology<detail::Matrix_options<detail::matrix_column_type<Column>(), Form>>>();
}

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_

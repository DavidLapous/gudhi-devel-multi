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

#include <gudhi/persistence_matrix_options.h>
#include <gudhi/Multi_persistence/Persistence_backend.h>
#include <gudhi/Multi_persistence/Persistence_interface_homology.h>

namespace Gudhi::multi_persistence {

/**
 * @ingroup multi_persistence
 *
 * @brief Compile-time form of a persistence matrix backend: a boundary matrix R reduced without its change of basis, a
 * boundary matrix with its change of basis (R = DU), or a chain matrix. Like the column type, it selects which variant
 * a typed factory compiles and is never stored by a worker.
 */
enum class Matrix_form { R, RU, Chain };

namespace detail {

template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
struct Matrix_options : Gudhi::persistence_matrix::Default_options<Column, true> {
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  static constexpr bool has_column_pairings = true;
  static constexpr bool can_retrieve_representative_cycles = Form != Matrix_form::R;
  static constexpr bool is_of_boundary_type = Form != Matrix_form::Chain;
  static constexpr auto column_indexation_type = Gudhi::persistence_matrix::Column_indexation_types::POSITION;
};

}  // namespace detail

/**
 * @ingroup multi_persistence
 *
 * @brief Typed @ref Backend_factory of the matrix backend without vineyard updates, with matrix form @p Form and
 * column type @p Column. Only this variant is compiled. Its backends report `is_vineyard() == false` and provide
 * representative cycles unless @p Form is `Matrix_form::R`.
 *
 * `make_matrix_persistence_backend<Gudhi::persistence_matrix::Column_types::UNORDERED_SET, Matrix_form::RU>` is the
 * factory of `Slicer(complex)` and `Thread_safe_slicer(complex)`. Any other variant is selected explicitly, e.g.
 * `Slicer(complex, make_matrix_persistence_backend<Gudhi::persistence_matrix::Column_types::VECTOR, Matrix_form::R>)`.
 */
template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
std::unique_ptr<Persistence_backend> make_matrix_persistence_backend() {
  return std::make_unique<Persistence_interface_homology<detail::Matrix_options<Column, Form>>>();
}

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_

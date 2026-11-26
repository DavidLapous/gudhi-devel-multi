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
 * @file persistence_backend_matrix.h
 * @author Hannah Schreiber
 * @brief Shared implementation of matrix persistence backend factories.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_
#define GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_

#include <gudhi/Multi_persistence/Persistence_interface_homology.h>
#include <gudhi/Multi_persistence/Persistence_interface_vineyard.h>

namespace Gudhi::multi_persistence::detail {

template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
struct Matrix_options : Gudhi::persistence_matrix::Default_options<Column, true> {
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  static constexpr bool has_column_pairings = true;
  static constexpr bool can_retrieve_representative_cycles = Form != Matrix_form::R;
  static constexpr bool is_of_boundary_type = Form != Matrix_form::Chain;
  static constexpr auto column_indexation_type = Gudhi::persistence_matrix::Column_indexation_types::POSITION;
};

template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
struct Vineyard_options : Gudhi::vineyard::Default_vineyard_options {
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  static constexpr bool is_RU = Form == Matrix_form::RU;
  static constexpr auto column_type = Column;
};

template <Gudhi::persistence_matrix::Column_types Column>
std::unique_ptr<Persistence_backend> select_matrix(const Backend_options& options) {
  if (options.vineyard) {
    switch (options.matrix) {
      case Matrix_form::RU:
        return std::make_unique<Persistence_interface_vineyard<Vineyard_options<Column, Matrix_form::RU>>>();
      case Matrix_form::Chain:
        return std::make_unique<Persistence_interface_vineyard<Vineyard_options<Column, Matrix_form::Chain>>>();
      case Matrix_form::R:
        throw std::invalid_argument("The R matrix does not support vineyard updates; select RU or Chain.");
    }
  } else {
    switch (options.matrix) {
      case Matrix_form::R:
        return std::make_unique<Persistence_interface_homology<Matrix_options<Column, Matrix_form::R>>>();
      case Matrix_form::RU:
        return std::make_unique<Persistence_interface_homology<Matrix_options<Column, Matrix_form::RU>>>();
      case Matrix_form::Chain:
        return std::make_unique<Persistence_interface_homology<Matrix_options<Column, Matrix_form::Chain>>>();
    }
  }
  throw std::invalid_argument("Unknown persistence matrix form.");
}

}  // namespace Gudhi::multi_persistence::detail

#endif  // GUDHI_MULTI_PERSISTENCE_BACKEND_MATRIX_IMPLEMENTATION_H_

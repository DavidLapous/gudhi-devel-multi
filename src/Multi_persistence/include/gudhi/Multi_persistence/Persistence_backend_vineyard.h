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
 * @file Persistence_backend_vineyard.h
 * @author Hannah Schreiber
 * @brief Typed factories of the matrix persistence backends with vineyard updates.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_BACKEND_VINEYARD_IMPLEMENTATION_H_
#define GUDHI_MULTI_PERSISTENCE_BACKEND_VINEYARD_IMPLEMENTATION_H_

#include <memory>

#include <gudhi/Multi_persistence/Persistence_backend_matrix.h>
#include <gudhi/Multi_persistence/Persistence_interface_vineyard.h>

namespace Gudhi::multi_persistence {

namespace detail {

template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
struct Vineyard_options : Gudhi::vineyard::Default_vineyard_options {
  using Index = Cell_id;
  using Dimension = Chain_dimension;
  static constexpr bool is_RU = Form == Matrix_form::RU;
  static constexpr auto column_type = Column;
};

}  // namespace detail

/**
 * @ingroup multi_persistence
 *
 * @brief Typed @ref Backend_factory of the matrix backend with vineyard updates, with matrix form @p Form (RU or
 * Chain) and column type @p Column. Only this variant is compiled. Its backends report `is_vineyard() == true` and
 * provide representative cycles.
 */
template <Gudhi::persistence_matrix::Column_types Column, Matrix_form Form>
std::unique_ptr<Persistence_backend> make_vineyard_persistence_backend() {
  static_assert(Form != Matrix_form::R, "The R matrix does not support vineyard updates; select RU or Chain.");
  return std::make_unique<Persistence_interface_vineyard<detail::Vineyard_options<Column, Form>>>();
}

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_BACKEND_VINEYARD_IMPLEMENTATION_H_

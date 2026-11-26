/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Copyright (C) 2023 Inria
 *
 *    Modification(s):
 *      - 2025/04 Hannah Schreiber: Reorganization + documentation.
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file Projective_cover_kernel.h
 * @author David Loiseaux
 * @brief Contains the @ref Gudhi::multi_persistence::Projective_cover_kernel class.
 */

#ifndef GUDHI_MP_PROJECTIVE_COVER_KERNEL_H_INCLUDED
#define GUDHI_MP_PROJECTIVE_COVER_KERNEL_H_INCLUDED

#include <vector>

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/persistence_matrix_options.h>

namespace Gudhi::multi_persistence {
/** Native two-parameter projective-cover kernel. Numeric dispatch and matrix
 * implementation are compiled out of line, independent of query backends. */
class Projective_cover_kernel {
 public:
  Projective_cover_kernel(const Multi_parameter_filtered_complex& source, Chain_dimension degree,
                          persistence_matrix::Column_types column = persistence_matrix::Column_types::NAIVE_VECTOR);
  std::vector<std::vector<Cell_id>> build_generators() const { return generators_; }
  Multi_parameter_filtered_complex create_complex() const { return result_; }

 private:
  Multi_parameter_filtered_complex result_;
  std::vector<std::vector<Cell_id>> generators_;
};
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MP_PROJECTIVE_COVER_KERNEL_H_INCLUDED

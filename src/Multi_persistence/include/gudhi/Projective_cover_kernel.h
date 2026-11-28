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
#include <gudhi/Multi_persistence/runtime_profile.h>

namespace Gudhi::multi_persistence {
class Slicer;
/** Native two-parameter projective-cover kernel. This header owns the numeric dispatch and the matrix
 * implementation, independently of query backends; they are not part of the gudhi/Slicer.h closure. */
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

/** Slicer on the projective-cover kernel of @p source in @p degree, with the backend options and factory of
 * @p source. */
Slicer build_slicer_from_projective_cover_kernel(const Slicer& source, Chain_dimension degree);
}  // namespace Gudhi::multi_persistence

#if GUDHI_MULTI_PERSISTENCE_DEFINITIONS
#include <gudhi/Multi_persistence/projective_cover_kernel_impl.h>
#endif

#endif  // GUDHI_MP_PROJECTIVE_COVER_KERNEL_H_INCLUDED

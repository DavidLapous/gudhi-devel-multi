/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file persistence_backend_intrusive_set.cpp
 * @author David Loiseaux
 * @brief Persistence backend factory for intrusive-set columns.
 */

#include "persistence_backend_matrix.h"

namespace Gudhi::multi_persistence::detail {
std::unique_ptr<Persistence_backend> make_intrusive_set_backend(const Backend_options& options) {
  return select_matrix<Gudhi::persistence_matrix::Column_types::INTRUSIVE_SET>(options);
}
}  // namespace Gudhi::multi_persistence::detail

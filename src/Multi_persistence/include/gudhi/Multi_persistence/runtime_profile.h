/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file runtime_profile.h
 * @author David Loiseaux
 * @brief Compilation profile of the packed multi-persistence runtime.
 *
 * By default the packed runtime (complexes, workers, slicers and their helpers) is header-only: each header that
 * declares an out-of-line entry point also includes its inline definition, so a program needs no compiled GUDHI
 * component. Within one linked image, snapshot identities and query identifiers are unique.
 *
 * A project that compiles the runtime once, e.g. into one shared library used by several images, defines
 * `GUDHI_MULTI_PERSISTENCE_COMPILED_RUNTIME` for every translation unit that includes these headers. The headers
 * then only declare the out-of-line entry points, and `extern template` declarations replace the visible template
 * definitions. Exactly one translation unit additionally defines `GUDHI_MULTI_PERSISTENCE_RUNTIME_OWNER` before its
 * first GUDHI include and includes every owner header: `gudhi/Slicer.h`, `gudhi/slicer_helpers.h`,
 * `gudhi/Projective_cover_kernel.h` and `gudhi/Multi_persistence/Persistence_interface_cohomology.h`. It emits the
 * definitions and the explicit instantiations with external linkage, and it owns both identifier generators.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_RUNTIME_PROFILE_H_
#define GUDHI_MULTI_PERSISTENCE_RUNTIME_PROFILE_H_

#if defined(GUDHI_MULTI_PERSISTENCE_RUNTIME_OWNER) && !defined(GUDHI_MULTI_PERSISTENCE_COMPILED_RUNTIME)
#error "GUDHI_MULTI_PERSISTENCE_RUNTIME_OWNER requires GUDHI_MULTI_PERSISTENCE_COMPILED_RUNTIME."
#endif

#ifdef GUDHI_MULTI_PERSISTENCE_COMPILED_RUNTIME
#define GUDHI_MULTI_PERSISTENCE_INLINE
#ifdef GUDHI_MULTI_PERSISTENCE_RUNTIME_OWNER
#define GUDHI_MULTI_PERSISTENCE_DEFINITIONS 1
#else
#define GUDHI_MULTI_PERSISTENCE_DEFINITIONS 0
#endif
#else
#define GUDHI_MULTI_PERSISTENCE_INLINE inline
#define GUDHI_MULTI_PERSISTENCE_DEFINITIONS 1
#endif

#endif  // GUDHI_MULTI_PERSISTENCE_RUNTIME_PROFILE_H_

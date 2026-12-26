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
 * @file packed_complex_impl.h
 * @author David Loiseaux
 * @brief Storage owner of @ref Gudhi::multi_persistence::Multi_parameter_filtered_complex. Included by
 * gudhi/Multi_parameter_filtered_complex.h.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_PACKED_COMPLEX_IMPL_H_
#define GUDHI_MULTI_PERSISTENCE_PACKED_COMPLEX_IMPL_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>

#ifdef GUDHI_USE_TBB
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/parallel_for.h>
#endif

#include <gudhi/Multi_parameter_filtered_complex.h>
#include <gudhi/Multi_persistence/grade_access.h>

namespace Gudhi::multi_persistence {
namespace detail::packed_storage {
struct Boundary_rows {
  Topology_view topology;
  std::size_t size() const { return topology.size(); }
  auto operator[](std::size_t cell) const { return topology.boundary(cell); }
};

template <class Boundaries, class FiltrationRange>
Multi_parameter_filtered_complex build_physical_ranges(const Boundaries& boundaries,
                                                       std::span<const Chain_dimension> dimensions,
                                                       const FiltrationRange& lifetimes,
                                                       std::optional<std::size_t> width, bool check_complex = false) {
  if (boundaries.size() != dimensions.size() || boundaries.size() != lifetimes.size())
    throw std::invalid_argument("Boundary, dimension and lifetime counts must agree.");
  using Row = std::remove_cvref_t<decltype(lifetimes[0])>;
  constexpr bool oc = std::is_arithmetic_v<std::remove_cvref_t<decltype(std::declval<Row>()[0])>>;
  using Scalar = typename decltype([] {
    if constexpr (oc)
      return std::type_identity<std::remove_cvref_t<decltype(std::declval<Row>()[0])>>{};
    else
      return std::type_identity<std::remove_cvref_t<decltype(std::declval<Row>()[0][0])>>{};
  }())::type;
  static_assert(std::is_same_v<Scalar, std::int32_t> || std::is_same_v<Scalar, std::int64_t> ||
                    std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>,
                "Unsupported grade scalar.");
  Packed_topology topology;
  topology.boundary_offsets.reserve(boundaries.size() + 1);
  topology.dimensions.reserve(dimensions.size());
  std::size_t incidences = 0;
  for (std::size_t i = 0; i < boundaries.size(); ++i) {
    if (boundaries[i].size() > topology.boundary_indices.max_size() - incidences)
      throw std::overflow_error("Packed boundary payload exceeds vector capacity.");
    incidences += boundaries[i].size();
  }
  topology.boundary_indices.reserve(incidences);
  for (std::size_t i = 0; i < boundaries.size(); ++i) {
    topology.boundary_offsets.push_back(topology.boundary_indices.size());
    for (auto face : boundaries[i]) {
      if (!std::in_range<Cell_id>(face)) throw std::overflow_error("Boundary ID is outside uint32.");
      topology.boundary_indices.push_back(static_cast<Cell_id>(face));
    }
    topology.dimensions.push_back(dimensions[i]);
  }
  topology.boundary_offsets.push_back(topology.boundary_indices.size());
  Packed_grades grades;
  grades.cell_count = lifetimes.size();
  grades.storage = oc ? Lifetime_storage::OneCritical : Lifetime_storage::MultiCritical;
  grades.is_kcritical = !oc;
  if constexpr (std::is_same_v<Scalar, std::int32_t>)
    grades.scalar = Grade_scalar::Int32;
  else if constexpr (std::is_same_v<Scalar, std::int64_t>)
    grades.scalar = Grade_scalar::Int64;
  else if constexpr (std::is_same_v<Scalar, float>)
    grades.scalar = Grade_scalar::Float32;
  else
    grades.scalar = Grade_scalar::Float64;
  if (!lifetimes.size())
    width = 0;  // Legacy empty-container inference, not ambient schema.
  else if constexpr (oc)
    width = lifetimes[0].size();
  else if (!width) {
    for (std::size_t i = 0; i < lifetimes.size(); ++i)
      if (lifetimes[i].size()) {
        width = lifetimes[i][0].size();
        break;
      }
  }
  grades.num_parameters = width.value_or(0);
  std::size_t rows = oc ? lifetimes.size() : 0;
  if constexpr (!oc) {
    grades.cell_corner_offsets.reserve(lifetimes.size() + 1);
    for (std::size_t i = 0; i < lifetimes.size(); ++i) {
      grades.cell_corner_offsets.push_back(rows);
      if (lifetimes[i].size() > std::numeric_limits<std::size_t>::max() - rows)
        throw std::overflow_error("Corner count overflows size_t.");
      rows += lifetimes[i].size();
    }
    grades.cell_corner_offsets.push_back(rows);
  }
  std::vector<Scalar> payload;
  if (grades.num_parameters && rows > payload.max_size() / grades.num_parameters)
    throw std::overflow_error("Grade payload exceeds vector capacity.");
  payload.reserve(rows * grades.num_parameters);
  auto append = [&](const auto& corner) {
    if (corner.size() != grades.num_parameters || (!oc && corner.size() == 0))
      throw std::invalid_argument("All corners must have the inferred nonzero width.");
    payload.insert(payload.end(), corner.begin(), corner.end());
  };
  for (std::size_t i = 0; i < lifetimes.size(); ++i) {
    if constexpr (oc)
      append(lifetimes[i]);
    else
      for (const auto& corner : lifetimes[i]) append(corner);
  }
  grades.physical_values = std::move(payload);
  return Multi_parameter_filtered_complex::from_owned(std::move(topology), std::move(grades), 2, check_complex);
}

template <std::size_t P>
struct Grade_layout {
  std::span<const Grade_index> codes;
  std::size_t runtime;
  Grade_layout(std::span<const Grade_index> c, std::size_t p) : codes(c), runtime(p) {
    if (!p || (P && P != p) || c.size() % p) throw std::invalid_argument("Invalid grade extent.");
  }
  std::size_t extent() const { return P ? P : runtime; }
  std::span<const Grade_index> row(Chain_offset r) const {
    if (r >= codes.size() / extent()) throw std::out_of_range("Grade corner ID is outside packed payload.");
    return codes.subspan(r * extent(), extent());
  }
  Grade_index at(Chain_offset r, std::size_t p) const {
    if (p >= extent()) throw std::out_of_range("Grade parameter is outside extent.");
    return row(r)[p];
  }
};
inline constexpr Cell_id missing_rank = std::numeric_limits<Cell_id>::max();
inline constexpr Chain_offset max_axis_length = static_cast<Chain_offset>(std::numeric_limits<Grade_index>::max()) + 1;
inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("Packed grade allocation size overflows size_t.");
  auto size = a * b;
  if (size > std::vector<Grade_index>().max_size())
    throw std::overflow_error("Packed grade allocation exceeds the native vector size limit.");
  return size;
}

inline void check_axes(std::span<const Chain_offset> axes) {
  if (axes.empty()) throw std::invalid_argument("num_parameters must be positive.");
  for (auto length : axes) {
    if (length > max_axis_length) throw std::overflow_error("Finite axis length exceeds the int32 grade-code range.");
  }
}

inline void check_offsets(std::span<const Chain_offset> offsets, std::size_t rows, std::size_t count,
                          const char* name) {
  if (rows == std::numeric_limits<std::size_t>::max() || offsets.size() != rows + 1)
    throw std::invalid_argument(std::string(name) + " must have one more entry than the cell count.");
  if (offsets.front() != 0 || offsets.back() != count)
    throw std::invalid_argument(std::string(name) + " must start at zero and end at the payload length.");
  // A nondecreasing sequence from zero to `count` stays within the payload.
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    if (offsets[i] < offsets[i - 1])
      throw std::invalid_argument(std::string(name) + " must be nondecreasing and within the payload.");
  }
}

inline void check_code(Grade_index code, Chain_offset axis_length) {
  if (code == -1 || code == -2) return;
  if (code < 0) throw std::invalid_argument("Invalid negative grade code; only -1 and -2 are reserved.");
  if (static_cast<Chain_offset>(code) >= axis_length)
    throw std::invalid_argument("Finite grade code is outside its axis.");
}

inline bool code_less(Grade_index a, Grade_index b) {
  if (a == b) return false;
  if (a == -1 || b == -2) return true;
  if (a == -2 || b == -1) return false;
  return a < b;
}

inline bool code_leq(Grade_index a, Grade_index b) { return a == b || code_less(a, b); }

template <class F>
decltype(auto) visit_layout(std::span<const Grade_index> codes, std::size_t parameters, F&& callback) {
  switch (parameters) {
    case 2:
      return callback(Grade_layout<2>(codes, parameters));
    case 3:
      return callback(Grade_layout<3>(codes, parameters));
    case 4:
      return callback(Grade_layout<4>(codes, parameters));
    default:
      return callback(Grade_layout<0>(codes, parameters));
  }
}

inline std::shared_ptr<const Packed_topology> make_topology(std::vector<Chain_offset> offsets,
                                                            std::vector<Cell_id> indices,
                                                            std::vector<Chain_dimension> dimensions,
                                                            bool strict = true) {
  const auto cells = dimensions.size();
  if (cells > missing_rank)
    throw std::overflow_error("Cell count exceeds uint32 IDs with a reserved missing-rank sentinel.");
  check_offsets(offsets, cells, indices.size(), "boundary_offsets");
  for (auto dimension : dimensions) {
    if (strict && dimension < 0) throw std::invalid_argument("Homological dimensions must be nonnegative.");
  }
  for (auto cell : indices) {
    if (cell >= cells) throw std::invalid_argument("Boundary cell ID is outside the stored basis.");
  }

  auto topology = std::make_shared<Packed_topology>();
  topology->dimensions = std::move(dimensions);
  topology->boundary_offsets = std::move(offsets);
  topology->boundary_indices = std::move(indices);
  std::size_t written = 0;
  for (std::size_t cell = 0; cell < cells; ++cell) {
    auto begin = topology->boundary_indices.begin() + static_cast<std::size_t>(topology->boundary_offsets[cell]);
    auto end = topology->boundary_indices.begin() + static_cast<std::size_t>(topology->boundary_offsets[cell + 1]);
    topology->boundary_offsets[cell] = written;
    std::sort(begin, end);
    for (auto it = begin; it != end;) {
      const Cell_id face = *it;
      bool odd = false;
      for (; it != end && *it == face; ++it) odd = !odd;
      if (odd) {
        if (strict &&
            (topology->dimensions[cell] == 0 || static_cast<std::int64_t>(topology->dimensions[face]) !=
                                                    static_cast<std::int64_t>(topology->dimensions[cell]) - 1))
          throw std::invalid_argument("Every nonzero boundary entry must lower dimension by one.");
        topology->boundary_indices[written++] = face;
      }
    }
  }
  topology->boundary_offsets[cells] = written;
  topology->boundary_indices.resize(written);
  topology->degree_cell_ids.resize(cells);
  std::iota(topology->degree_cell_ids.begin(), topology->degree_cell_ids.end(), Cell_id{0});
  const auto degree_order = [&](Cell_id a, Cell_id b) {
    if (topology->dimensions[a] != topology->dimensions[b]) return topology->dimensions[a] < topology->dimensions[b];
    return a < b;
  };
  if (!std::is_sorted(topology->degree_cell_ids.begin(), topology->degree_cell_ids.end(), degree_order)) {
    std::sort(topology->degree_cell_ids.begin(), topology->degree_cell_ids.end(), degree_order);
  }
  std::size_t degree_count = 0;
  for (std::size_t i = 0; i < cells; ++i)
    if (i == 0 ||
        topology->dimensions[topology->degree_cell_ids[i]] != topology->dimensions[topology->degree_cell_ids[i - 1]])
      ++degree_count;
  topology->degree_values.reserve(degree_count);
  topology->degree_offsets.reserve(degree_count + 1);
  for (std::size_t local = 0; local < cells; ++local) {
    const auto degree = topology->dimensions[topology->degree_cell_ids[local]];
    if (topology->degree_values.empty() || topology->degree_values.back() != degree) {
      topology->degree_values.push_back(degree);
      topology->degree_offsets.push_back(local);
    }
  }
  topology->degree_offsets.push_back(cells);
  return topology;
}

inline std::shared_ptr<const Packed_topology> make_topology(std::span<const Chain_offset> offsets,
                                                            std::span<const Cell_id> indices,
                                                            std::span<const Chain_dimension> dimensions) {
  if (dimensions.size() > missing_rank)
    throw std::overflow_error("Cell count exceeds uint32 IDs with a reserved missing-rank sentinel.");
  check_offsets(offsets, dimensions.size(), indices.size(), "boundary_offsets");
  return make_topology(std::vector<Chain_offset>(offsets.begin(), offsets.end()),
                       std::vector<Cell_id>(indices.begin(), indices.end()),
                       std::vector<Chain_dimension>(dimensions.begin(), dimensions.end()));
}

inline void derive_present_cells(Packed_grades& grades) {
  bool absent = false;
  if (grades.storage != Lifetime_storage::OneCritical) {
    for (std::size_t cell = 0; cell < grades.cell_count; ++cell)
      if (grades.cell_corner_offsets[cell] == grades.cell_corner_offsets[cell + 1]) {
        absent = true;
        break;
      }
  }
  if (!absent) {
    std::vector<std::uint8_t>{}.swap(grades.present_cells);
    return;
  }
  grades.present_cells.resize(grades.cell_count);
  for (std::size_t cell = 0; cell < grades.cell_count; ++cell)
    grades.present_cells[cell] =
        static_cast<std::uint8_t>(grades.cell_corner_offsets[cell] != grades.cell_corner_offsets[cell + 1]);
}

inline std::shared_ptr<const Packed_grades> make_explicit_grades(std::vector<Grade_index> codes, std::size_t rows,
                                                                 std::size_t cells, std::vector<Chain_offset> axes,
                                                                 std::optional<std::span<const Chain_offset>> offsets) {
  check_axes(axes);
  if (codes.size() != checked_product(rows, axes.size()))
    throw std::invalid_argument("grade_indices shape does not match its row count and parameter count.");
  if (!offsets && rows != cells)
    throw std::invalid_argument("One-critical grade_indices must have one row per stored cell.");
  if (offsets) check_offsets(*offsets, cells, rows, "cell_corner_offsets");

  auto grades = std::make_shared<Packed_grades>();
  grades->num_parameters = axes.size();
  grades->cell_count = cells;
  grades->scalar = Grade_scalar::Int32;
  grades->encoding = Grade_encoding::Indexed;
  grades->is_kcritical = offsets.has_value();
  grades->storage = offsets ? Lifetime_storage::MultiCritical : Lifetime_storage::OneCritical;
  visit_layout(std::span<const Grade_index>(codes), axes.size(), [&](auto layout) {
    for (std::size_t row = 0; row < rows; ++row) {
      auto values = layout.row(row);
      for (std::size_t p = 0; p < axes.size(); ++p) check_code(values[p], axes[p]);
    }
  });

  if (offsets) {
    grades->cell_corner_offsets.resize(cells + 1);
    std::size_t max_row = 0;
    for (std::size_t cell = 0; cell < cells; ++cell)
      max_row = std::max(max_row, static_cast<std::size_t>((*offsets)[cell + 1] - (*offsets)[cell]));
    std::vector<Grade_index> scratch;
    scratch.reserve(checked_product(max_row, axes.size()));
    std::vector<Chain_offset> permutation;
    permutation.reserve(max_row);
    std::size_t written = 0;
    for (std::size_t cell = 0; cell < cells; ++cell) {
      const auto first = static_cast<std::size_t>((*offsets)[cell]);
      const auto last = static_cast<std::size_t>((*offsets)[cell + 1]);
      const auto count = last - first;
      const auto start = written;
      grades->cell_corner_offsets[cell] = start;
      scratch.assign(codes.begin() + first * axes.size(), codes.begin() + last * axes.size());
      permutation.resize(count);
      std::iota(permutation.begin(), permutation.end(), 0);
      visit_layout(std::span<const Grade_index>(scratch), axes.size(), [&](auto layout) {
        std::sort(permutation.begin(), permutation.end(), [&](Chain_offset a, Chain_offset b) {
          auto left = layout.row(a);
          auto right = layout.row(b);
          for (std::size_t p = 0; p < axes.size(); ++p) {
            if (left[p] != right[p]) return code_less(left[p], right[p]);
          }
          return a < b;
        });
        for (auto corner : permutation) {
          auto candidate = layout.row(corner);
          bool dominated = false;
          if (axes.size() == 2) {
            // In lexicographic code order every kept corner precedes on the first axis, and kept second codes
            // strictly decrease: only the last kept corner can dominate.
            dominated = written != start && code_leq(codes[(written - 1) * 2 + 1], candidate[1]);
          } else {
            for (std::size_t kept = start; kept < written && !dominated; ++kept) {
              dominated = true;
              for (std::size_t p = 0; p < axes.size(); ++p) {
                if (!code_leq(codes[kept * axes.size() + p], candidate[p])) {
                  dominated = false;
                  break;
                }
              }
            }
          }
          if (!dominated) {
            std::copy(candidate.begin(), candidate.end(), codes.begin() + written * axes.size());
            ++written;
          }
        }
      });
    }
    grades->cell_corner_offsets[cells] = written;
    codes.resize(checked_product(written, axes.size()));
  }
  grades->grade_indices = std::move(codes);
  grades->axis_lengths = std::move(axes);
  derive_present_cells(*grades);
  return grades;
}

inline std::pair<Chain_offset, Chain_offset> range_of(const Packed_grades& grades, Cell_id cell) {
  if (grades.storage == Lifetime_storage::OneCritical) return {cell, static_cast<Chain_offset>(cell) + 1};
  return {grades.cell_corner_offsets[cell], grades.cell_corner_offsets[cell + 1]};
}

inline Grade_index implicit_second(const Packed_grades& grades, Cell_id cell, Chain_offset corner) {
  const auto ordinal = corner - grades.cell_corner_offsets[cell];
  const auto start = static_cast<std::int64_t>(grades.degree_second_starts[cell]);
  const auto step = static_cast<std::int64_t>(grades.degree_second_steps[cell]);
  const auto magnitude = static_cast<Chain_offset>(step < 0 ? -step : step);
  if (ordinal > static_cast<Chain_offset>(std::numeric_limits<std::int64_t>::max()) / magnitude)
    throw std::overflow_error("Implicit degree-axis affine coordinate overflows int64.");
  const auto product = static_cast<std::int64_t>(ordinal) * step;
  if ((product > 0 && start > std::numeric_limits<std::int64_t>::max() - product) ||
      (product < 0 && start < std::numeric_limits<std::int64_t>::min() - product))
    throw std::overflow_error("Implicit degree-axis affine coordinate overflows int64.");
  const auto code = start + product;
  if (code < 0 || static_cast<Chain_offset>(code) >= grades.axis_lengths[1] ||
      code > std::numeric_limits<Grade_index>::max())
    throw std::invalid_argument("Implicit degree-axis coordinate is outside its finite axis.");
  return static_cast<Grade_index>(code);
}

inline Grade_index code_at(const Packed_grades& grades, Cell_id cell, Chain_offset corner, std::size_t p) {
  if (grades.storage == Lifetime_storage::DegreeRips)
    return p == 0 ? grades.degree_first_indices[corner] : implicit_second(grades, cell, corner);
  return visit_layout(std::span<const Grade_index>(grades.grade_indices), grades.num_parameters,
                      [&](auto layout) { return layout.at(corner, p); });
}

inline void check_lifetimes(const Packed_topology& topology, const Packed_grades& grades) {
  auto check = [&](auto value_at) {
    for (std::size_t source = 0; source < topology.dimensions.size(); ++source) {
      const auto source_range = range_of(grades, static_cast<Cell_id>(source));
      for (Chain_offset incidence = topology.boundary_offsets[source];
           incidence < topology.boundary_offsets[source + 1]; ++incidence) {
        Cell_id face = topology.boundary_indices[incidence];
        const auto face_range = range_of(grades, face);
        for (Chain_offset corner = source_range.first; corner < source_range.second; ++corner) {
          bool included = false;
          for (Chain_offset target = face_range.first; target < face_range.second && !included; ++target) {
            included = true;
            for (std::size_t p = 0; p < grades.num_parameters; ++p) {
              if (!code_leq(value_at(face, target, p), value_at(static_cast<Cell_id>(source), corner, p))) {
                included = false;
                break;
              }
            }
          }
          if (!included)
            throw std::invalid_argument("Source cell lifetime is not contained in a boundary face lifetime.");
        }
      }
    }
  };
  if (grades.storage == Lifetime_storage::DegreeRips) {
    check([&](Cell_id cell, Chain_offset corner, std::size_t p) {
      return p == 0 ? grades.degree_first_indices[corner] : implicit_second(grades, cell, corner);
    });
  } else {
    visit_layout(std::span<const Grade_index>(grades.grade_indices), grades.num_parameters, [&](auto layout) {
      check([&](Cell_id, Chain_offset corner, std::size_t p) { return layout.at(corner, p); });
    });
  }
}

template <class T>
constexpr T negative_infinity() {
  if constexpr (std::is_integral_v<T>)
    return std::numeric_limits<T>::lowest();
  else
    return -std::numeric_limits<T>::infinity();
}
template <class T>
constexpr T positive_infinity() {
  if constexpr (std::is_integral_v<T>)
    return std::numeric_limits<T>::max();
  else
    return std::numeric_limits<T>::infinity();
}
template <class T>
void canonicalize_physical(Packed_grades& grades, std::vector<T>& values) {
  const auto p = grades.num_parameters;
  if (grades.storage == Lifetime_storage::DegreeRips) {
    if ((p != 2 && grades.cell_count != 0) || grades.physical_second_starts.index() != grades.physical_values.index() ||
        grades.physical_second_steps.index() != grades.physical_values.index())
      throw std::invalid_argument("Implicit physical payloads must have one common scalar and two parameters.");
    const auto& starts = std::get<std::vector<T>>(grades.physical_second_starts);
    const auto& steps = std::get<std::vector<T>>(grades.physical_second_steps);
    if (starts.size() != grades.cell_count || steps.size() != grades.cell_count)
      throw std::invalid_argument("Implicit starts and steps require one entry per cell.");
    check_offsets(grades.cell_corner_offsets, grades.cell_count, values.size(), "cell_corner_offsets");
    Grade_view view{grades.scalar,
                    grades.encoding,
                    grades.storage,
                    values.data(),
                    values.size(),
                    grades.cell_count,
                    p,
                    grades.cell_corner_offsets,
                    starts.data(),
                    steps.data(),
                    {}};
    if constexpr (std::is_floating_point_v<T>)
      for (auto value : values)
        if (std::isnan(value)) throw std::invalid_argument("Implicit first-axis coordinate cannot be NaN.");
    for (std::size_t cell = 0; cell < grades.cell_count; ++cell) {
      if (!std::isfinite(static_cast<long double>(starts[cell])) ||
          !std::isfinite(static_cast<long double>(steps[cell])) || steps[cell] == 0)
        throw std::invalid_argument("Implicit physical starts/steps must be finite and steps nonzero.");
      auto first = grades.cell_corner_offsets[cell], last = grades.cell_corner_offsets[cell + 1];
      if (first != last) {
        detail::affine_grade<T>(view, cell, first);
        detail::affine_grade<T>(view, cell, last - 1);
      }
    }
    return;
  }
  if (values.size() !=
      checked_product(grades.storage == Lifetime_storage::OneCritical
                          ? grades.cell_count
                          : (grades.cell_corner_offsets.empty() ? 0 : grades.cell_corner_offsets.back()),
                      p))
    throw std::invalid_argument("Physical grade payload does not match its extent.");
  if constexpr (std::is_floating_point_v<T>)
    for (auto value : values)
      if (std::isnan(value)) throw std::invalid_argument("Grade coordinates cannot be NaN.");
  if (grades.storage == Lifetime_storage::OneCritical) return;
  if (grades.storage != Lifetime_storage::MultiCritical)
    throw std::invalid_argument("Physical DegreeRips encoding is not supported.");
  if (grades.cell_corner_offsets.empty())
    throw std::invalid_argument("Multicritical offsets must contain an initial zero.");
  if (!p && grades.cell_corner_offsets.back())
    throw std::invalid_argument("A multicritical corner must have nonzero width.");
  check_offsets(grades.cell_corner_offsets, grades.cell_count, p ? values.size() / p : 0, "cell_corner_offsets");
  std::size_t largest = 0;
  for (std::size_t i = 0; i < grades.cell_count; ++i)
    largest =
        std::max(largest, static_cast<std::size_t>(grades.cell_corner_offsets[i + 1] - grades.cell_corner_offsets[i]));
  std::vector<T> scratch;
  scratch.reserve(checked_product(largest, p));
  std::vector<Chain_offset> order(largest);
  Chain_offset written = 0;
  const auto row_less = [p](const T* a, const T* b) { return std::lexicographical_compare(a, a + p, b, b + p); };
  for (std::size_t cell = 0; cell < grades.cell_count; ++cell) {
    auto first = grades.cell_corner_offsets[cell], last = grades.cell_corner_offsets[cell + 1];
    const auto count = static_cast<std::size_t>(last - first);
    // Strictly increasing rows are already in their unique sorted order and are read in place: every
    // write position is at or before the row being read.
    const T* rows = values.data() + first * p;
    bool sorted = true;
    for (std::size_t i = 1; i < count && sorted; ++i) sorted = row_less(rows + (i - 1) * p, rows + i * p);
    if (!sorted) {
      scratch.assign(values.begin() + first * p, values.begin() + last * p);
      order.resize(count);
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(),
                [&](auto a, auto b) { return row_less(scratch.data() + a * p, scratch.data() + b * p); });
    }
    const auto start = written;
    grades.cell_corner_offsets[cell] = start;
    for (std::size_t i = 0; i < count; ++i) {
      const T* row = sorted ? rows + i * p : scratch.data() + order[i] * p;
      bool dominated = false;
      if (p == 2) {
        // In lexicographic order every kept corner precedes on the first axis, and kept second
        // coordinates strictly decrease: only the last kept corner can dominate.
        dominated = written != start && values[(written - 1) * 2 + 1] <= row[1];
      } else {
        for (auto kept = start; kept < written && !dominated; ++kept) {
          dominated = true;
          for (std::size_t j = 0; j < p; ++j) dominated &= values[kept * p + j] <= row[j];
        }
      }
      if (!dominated) {
        for (std::size_t j = 0; j < p; ++j) values[written * p + j] = row[j];
        ++written;
      }
    }
  }
  grades.cell_corner_offsets[grades.cell_count] = written;
  values.resize(checked_product(written, p));
}

// Corners of the intersection of two lifetimes: the pairwise maxima, up to dominated ones. For p == 2 the inputs must
// be canonical (x strictly increasing, y strictly decreasing) and so is the output, in linear time.
template <class T>
void intersect_corners(std::span<const T> a, std::span<const T> b, std::size_t p, std::vector<T>& out) {
  out.clear();
  if (p != 2) {
    const auto rows = a.size() / p;  // Positive: callers stop on an empty running intersection.
    if (b.size() / p > out.max_size() / p / rows)
      throw std::overflow_error("Lifetime intersection exceeds vector capacity.");
    out.reserve(rows * b.size());
    for (std::size_t i = 0; i < a.size(); i += p)
      for (std::size_t j = 0; j < b.size(); j += p)
        for (std::size_t k = 0; k < p; ++k) out.push_back(std::max(a[i + k], b[j + k]));
    return;
  }
  for (std::size_t i = 0, j = 0; i < a.size() && j < b.size();) {
    const T x = std::max(a[i], b[j]), y = std::max(a[i + 1], b[j + 1]);
    // y strictly decreases between steps, so only an equal x can make the previous corner redundant.
    if (!out.empty() && out[out.size() - 2] == x)
      out.back() = y;
    else
      out.insert(out.end(), {x, y});
    // A corner attaining y yields only dominated maxima with the later corners of the other list.
    if (a[i + 1] == y) i += 2;
    if (b[j + 1] == y) j += 2;
  }
}

inline Packed_grades copy_grades(Grade_view view) {
  Packed_grades g;
  g.scalar = view.scalar;
  g.encoding = view.encoding;
  g.storage = view.storage;
  g.num_parameters = view.num_parameters;
  g.cell_count = view.cell_count;
  g.is_kcritical = view.storage != Lifetime_storage::OneCritical;
  g.axis_lengths.assign(view.axis_lengths.begin(), view.axis_lengths.end());
  g.cell_corner_offsets.assign(view.cell_corner_offsets.begin(), view.cell_corner_offsets.end());
  if (view.value_count && !view.values) throw std::invalid_argument("Null grade payload.");
  auto copy = [&]<class T>() {
    if (!view.value_count) return std::vector<T>{};
    auto data = static_cast<const T*>(view.values);
    return std::vector<T>(data, data + view.value_count);
  };
  if (g.encoding == Grade_encoding::Indexed) {
    if (g.scalar != Grade_scalar::Int32) throw std::invalid_argument("Indexed grades require int32 codes.");
    if (g.storage == Lifetime_storage::DegreeRips) {
      g.degree_first_indices = copy.template operator()<Grade_index>();
      if (g.cell_count && (!view.second_axis_starts || !view.second_axis_steps))
        throw std::invalid_argument("Missing implicit affine payload.");
      if (g.cell_count) {
        auto starts = static_cast<const Grade_index*>(view.second_axis_starts);
        auto steps = static_cast<const Grade_index*>(view.second_axis_steps);
        g.degree_second_starts.assign(starts, starts + g.cell_count);
        g.degree_second_steps.assign(steps, steps + g.cell_count);
      }
    } else
      g.grade_indices = copy.template operator()<Grade_index>();
  } else
    switch (g.scalar) {
      case Grade_scalar::Int32:
        g.physical_values = copy.template operator()<std::int32_t>();
        break;
      case Grade_scalar::Int64:
        g.physical_values = copy.template operator()<std::int64_t>();
        break;
      case Grade_scalar::Float32:
        g.physical_values = copy.template operator()<float>();
        break;
      case Grade_scalar::Float64:
        g.physical_values = copy.template operator()<double>();
        break;
    }
  if (g.encoding == Grade_encoding::Physical && g.storage == Lifetime_storage::DegreeRips) {
    if (g.cell_count && (!view.second_axis_starts || !view.second_axis_steps))
      throw std::invalid_argument("Implicit physical payload is missing starts/steps.");
    std::visit(
        [&](const auto& values) {
          using T = typename std::remove_reference_t<decltype(values)>::value_type;
          std::vector<T> starts, steps;
          if (g.cell_count) {
            const auto a = static_cast<const T*>(view.second_axis_starts);
            const auto b = static_cast<const T*>(view.second_axis_steps);
            starts.assign(a, a + g.cell_count);
            steps.assign(b, b + g.cell_count);
          }
          g.physical_second_starts = std::move(starts);
          g.physical_second_steps = std::move(steps);
        },
        g.physical_values);
  }
  return g;
}

inline void check_strict_topology(const Packed_topology& t) {
  for (auto dimension : t.dimensions)
    if (dimension < 0) throw std::invalid_argument("Indexed homological dimensions must be nonnegative.");
  for (std::size_t source = 0; source < t.dimensions.size(); ++source) {
    for (auto j = t.boundary_offsets[source]; j < t.boundary_offsets[source + 1]; ++j) {
      auto face = t.boundary_indices[j];
      if (static_cast<std::int64_t>(t.dimensions[face]) != static_cast<std::int64_t>(t.dimensions[source]) - 1)
        throw std::invalid_argument("Every indexed boundary entry must lower dimension by one.");
    }
  }
}

// The opt-in `check_complex` of raw construction: d^2 = 0 over F2 on the published boundary, whose duplicate cell
// terms are already reduced by parity. One sparse parity workspace validates all adjacent compositions. Nothing else
// traverses d^2: square-zero validity is otherwise a precondition of the input.
inline void check_square_zero(const Packed_topology& t) {
  const auto cells = t.dimensions.size();
  std::vector<std::uint8_t> parity(cells, 0);
  std::vector<Cell_id> touched;
  touched.reserve(std::min(cells, t.boundary_indices.size()));
  for (std::size_t source = 0; source < cells; ++source) {
    for (auto j = t.boundary_offsets[source]; j < t.boundary_offsets[source + 1]; ++j) {
      auto face = t.boundary_indices[j];
      for (auto k = t.boundary_offsets[face]; k < t.boundary_offsets[face + 1]; ++k) {
        auto entry = t.boundary_indices[k];
        if (!(parity[entry] & 2)) {
          parity[entry] = 2;
          touched.push_back(entry);
        }
        parity[entry] ^= 1;
      }
    }
    for (auto entry : touched) {
      if (parity[entry] & 1) throw std::invalid_argument("Boundary differentials do not satisfy d^2 = 0 over F2.");
      parity[entry] = 0;
    }
    touched.clear();
  }
}
inline std::shared_ptr<const Packed_grades> publish_grades(Packed_grades g, const Packed_topology& topology) {
  if (g.cell_count != topology.dimensions.size()) throw std::invalid_argument("Grade and topology cell counts differ.");
  g.is_kcritical = g.storage != Lifetime_storage::OneCritical;
  if (g.encoding == Grade_encoding::Indexed) {
    if (g.scalar != Grade_scalar::Int32 || g.axis_lengths.size() != g.num_parameters)
      throw std::invalid_argument("Indexed schema does not match grade encoding.");
    if (g.storage != Lifetime_storage::DegreeRips) {
      const auto p = g.num_parameters;
      if (!p) throw std::invalid_argument("Indexed parameter schema must be nonempty.");
      std::optional<std::span<const Chain_offset>> corners;
      if (g.is_kcritical) corners = g.cell_corner_offsets;
      if (g.grade_indices.size() % p) throw std::invalid_argument("Incomplete packed grade row.");
      const auto rows = g.grade_indices.size() / p;
      auto result =
          make_explicit_grades(std::move(g.grade_indices), rows, g.cell_count, std::move(g.axis_lengths), corners);
      check_lifetimes(topology, *result);
      return result;
    }
    check_axes(g.axis_lengths);
    if (g.num_parameters != 2 || g.degree_second_starts.size() != g.cell_count ||
        g.degree_second_steps.size() != g.cell_count)
      throw std::invalid_argument("Invalid implicit DegreeRips schema.");
    check_offsets(g.cell_corner_offsets, g.cell_count, g.degree_first_indices.size(), "cell_corner_offsets");
    for (auto code : g.degree_first_indices) check_code(code, g.axis_lengths[0]);
    for (std::size_t cell = 0; cell < g.cell_count; ++cell) {
      if (!g.degree_second_steps[cell]) throw std::invalid_argument("Implicit affine step cannot be zero.");
      auto [first, last] = range_of(g, static_cast<Cell_id>(cell));
      if (first != last) {
        implicit_second(g, static_cast<Cell_id>(cell), first);
        implicit_second(g, static_cast<Cell_id>(cell), last - 1);
      }
    }
    check_lifetimes(topology, g);
  } else {
    if (!g.cell_count) {
      // Native physical empty containers never retain ambient parameter metadata.
      g.num_parameters = 0;
    }
    const auto expected = static_cast<std::size_t>(g.scalar);
    if (g.physical_values.index() != expected)
      throw std::invalid_argument("Physical scalar tag does not match its payload.");
    std::visit([&](auto& values) { canonicalize_physical(g, values); }, g.physical_values);
  }
  derive_present_cells(g);
  return std::make_shared<const Packed_grades>(std::move(g));
}

// The seeded empty root of Multi_parameter_filtered_complex(): fresh owners on every call.
inline Multi_parameter_filtered_complex seeded_empty() {
  Packed_topology topology;
  topology.boundary_offsets = {0};
  return Multi_parameter_filtered_complex::from_owned(std::move(topology), Packed_grades{});
}
}  // namespace detail::packed_storage

template <class Scalar>
Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(std::span<const std::vector<Cell_id>> boundaries,
                                                                   std::span<const Chain_dimension> dimensions,
                                                                   const std::vector<std::vector<Scalar>>& lifetimes,
                                                                   std::optional<std::size_t> width, bool check_complex)
    : Multi_parameter_filtered_complex(
          detail::packed_storage::build_physical_ranges(boundaries, dimensions, lifetimes, width, check_complex)) {}
template <class Scalar>
Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(
    std::span<const std::vector<Cell_id>> boundaries, std::span<const Chain_dimension> dimensions,
    const std::vector<std::vector<std::vector<Scalar>>>& lifetimes, std::optional<std::size_t> width,
    bool check_complex)
    : Multi_parameter_filtered_complex(
          detail::packed_storage::build_physical_ranges(boundaries, dimensions, lifetimes, width, check_complex)) {}
template <class Scalar>
Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(Topology_view topology,
                                                                   const std::vector<std::vector<Scalar>>& lifetimes,
                                                                   std::optional<std::size_t> width, bool check_complex)
    : Multi_parameter_filtered_complex(detail::packed_storage::build_physical_ranges(
          detail::packed_storage::Boundary_rows{topology}, topology.dimensions, lifetimes, width, check_complex)) {}
template <class Scalar>
Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(
    Topology_view topology, const std::vector<std::vector<std::vector<Scalar>>>& lifetimes,
    std::optional<std::size_t> width, bool check_complex)
    : Multi_parameter_filtered_complex(detail::packed_storage::build_physical_ranges(
          detail::packed_storage::Boundary_rows{topology}, topology.dimensions, lifetimes, width, check_complex)) {}

inline std::span<const Cell_id> Packed_topology::cells_of_degree(Chain_dimension degree) const {
  const auto found = std::lower_bound(degree_values.begin(), degree_values.end(), degree);
  if (found == degree_values.end() || *found != degree) return {};
  const auto local = static_cast<std::size_t>(found - degree_values.begin());
  return std::span<const Cell_id>(degree_cell_ids)
      .subspan(static_cast<std::size_t>(degree_offsets[local]),
               static_cast<std::size_t>(degree_offsets[local + 1] - degree_offsets[local]));
}

inline Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(
    std::span<const Chain_offset> boundary_offsets, std::span<const Cell_id> boundary_indices,
    std::span<const Chain_dimension> dimensions, std::span<const Grade_index> grade_indices, std::size_t grade_rows,
    std::span<const Chain_offset> axis_lengths, std::optional<std::span<const Chain_offset>> cell_corner_offsets,
    int coefficient_field, bool check_complex) {
  if (coefficient_field != 2)
    throw std::invalid_argument("Experimental Filtration supports coefficient field F2 only.");
  detail::packed_storage::check_axes(axis_lengths);
  if (grade_indices.size() != detail::packed_storage::checked_product(grade_rows, axis_lengths.size()))
    throw std::invalid_argument("grade_indices shape does not match its parameter schema.");
  topology_ = detail::packed_storage::make_topology(boundary_offsets, boundary_indices, dimensions);
  if (check_complex) detail::packed_storage::check_square_zero(*topology_);
  grades_ = detail::packed_storage::make_explicit_grades(
      std::vector<Grade_index>(grade_indices.begin(), grade_indices.end()), grade_rows, dimensions.size(),
      std::vector<Chain_offset>(axis_lengths.begin(), axis_lengths.end()), cell_corner_offsets);
  detail::packed_storage::check_lifetimes(*topology_, *grades_);
}

inline Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(
    std::shared_ptr<const Packed_topology> topology, std::shared_ptr<const Packed_grades> grades)
    : topology_(std::move(topology)), grades_(std::move(grades)) {}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::from_owned(
    std::vector<Chain_offset> boundary_offsets, std::vector<Cell_id> boundary_indices,
    std::vector<Chain_dimension> dimensions, std::vector<Grade_index> grade_indices,
    std::vector<Chain_offset> axis_lengths, int coefficient_field, bool check_complex) {
  if (coefficient_field != 2)
    throw std::invalid_argument("Experimental Filtration supports coefficient field F2 only.");
  detail::packed_storage::check_axes(axis_lengths);
  const auto cells = dimensions.size();
  if (grade_indices.size() != detail::packed_storage::checked_product(cells, axis_lengths.size()))
    throw std::invalid_argument("One-critical grade_indices shape does not match its parameter schema.");
  auto topology = detail::packed_storage::make_topology(std::move(boundary_offsets), std::move(boundary_indices),
                                                        std::move(dimensions));
  if (check_complex) detail::packed_storage::check_square_zero(*topology);
  auto grades = detail::packed_storage::make_explicit_grades(std::move(grade_indices), cells, cells,
                                                             std::move(axis_lengths), std::nullopt);
  detail::packed_storage::check_lifetimes(*topology, *grades);
  return Multi_parameter_filtered_complex(std::move(topology), std::move(grades));
}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::from_degree_rips(
    std::span<const Chain_offset> boundary_offsets, std::span<const Cell_id> boundary_indices,
    std::span<const Chain_dimension> dimensions, std::span<const Grade_index> first_axis_indices,
    std::span<const Chain_offset> cell_corner_offsets, std::span<const Grade_index> second_axis_starts,
    std::span<const Grade_index> second_axis_steps, std::span<const Chain_offset> axis_lengths, int coefficient_field,
    bool check_complex) {
  if (coefficient_field != 2)
    throw std::invalid_argument("Experimental Filtration supports coefficient field F2 only.");
  detail::packed_storage::check_axes(axis_lengths);
  if (axis_lengths.size() != 2) throw std::invalid_argument("Implicit DegreeRips storage has exactly two parameters.");
  detail::packed_storage::check_offsets(cell_corner_offsets, dimensions.size(), first_axis_indices.size(),
                                        "cell_corner_offsets");
  if (second_axis_starts.size() != dimensions.size() || second_axis_steps.size() != dimensions.size())
    throw std::invalid_argument("Implicit degree-axis starts and steps must have one entry per cell.");
  auto topology = detail::packed_storage::make_topology(boundary_offsets, boundary_indices, dimensions);
  if (check_complex) detail::packed_storage::check_square_zero(*topology);
  auto grades = std::make_shared<Packed_grades>();
  grades->num_parameters = 2;
  grades->cell_count = dimensions.size();
  grades->scalar = Grade_scalar::Int32;
  grades->encoding = Grade_encoding::Indexed;
  grades->is_kcritical = true;
  grades->storage = Lifetime_storage::DegreeRips;
  grades->axis_lengths.assign(axis_lengths.begin(), axis_lengths.end());
  grades->cell_corner_offsets.assign(cell_corner_offsets.begin(), cell_corner_offsets.end());
  grades->degree_first_indices.assign(first_axis_indices.begin(), first_axis_indices.end());
  grades->degree_second_starts.assign(second_axis_starts.begin(), second_axis_starts.end());
  grades->degree_second_steps.assign(second_axis_steps.begin(), second_axis_steps.end());
  for (auto code : first_axis_indices) detail::packed_storage::check_code(code, axis_lengths[0]);
  for (std::size_t cell = 0; cell < dimensions.size(); ++cell) {
    if (second_axis_steps[cell] == 0) throw std::invalid_argument("Implicit degree-axis step must be nonzero.");
    auto [first, last] = detail::packed_storage::range_of(*grades, static_cast<Cell_id>(cell));
    if (first != last) {
      detail::packed_storage::implicit_second(*grades, static_cast<Cell_id>(cell), first);
      detail::packed_storage::implicit_second(*grades, static_cast<Cell_id>(cell), last - 1);
    }
  }
  detail::packed_storage::check_lifetimes(*topology, *grades);
  detail::packed_storage::derive_present_cells(*grades);
  return Multi_parameter_filtered_complex(std::move(topology), std::move(grades));
}

inline const Packed_topology& Multi_parameter_filtered_complex::topology() const { return *topology_; }

inline const Packed_grades& Multi_parameter_filtered_complex::grades() const { return *grades_; }

inline std::shared_ptr<const Packed_topology> Multi_parameter_filtered_complex::topology_owner() const {
  return topology_;
}

inline std::shared_ptr<const Packed_grades> Multi_parameter_filtered_complex::grade_owner() const { return grades_; }

inline std::size_t Multi_parameter_filtered_complex::num_cells() const { return topology_->dimensions.size(); }

inline std::size_t Multi_parameter_filtered_complex::num_parameters() const { return grades_->num_parameters; }

inline int Multi_parameter_filtered_complex::coefficient_field() const { return 2; }

inline bool Multi_parameter_filtered_complex::is_kcritical() const { return grades_->is_kcritical; }

inline Lifetime_storage Multi_parameter_filtered_complex::storage_kind() const { return grades_->storage; }
inline std::span<const std::uint8_t> Multi_parameter_filtered_complex::present_cells() const {
  return grades_->present_cells;
}

inline bool Multi_parameter_filtered_complex::shares_topology(const Multi_parameter_filtered_complex& other) const {
  return topology_ == other.topology_;
}

inline std::pair<Chain_offset, Chain_offset> Multi_parameter_filtered_complex::corner_range(Cell_id cell) const {
  if (cell >= num_cells()) throw std::out_of_range("Cell ID is outside the stored basis.");
  return detail::packed_storage::range_of(*grades_, cell);
}

inline Grade_index Multi_parameter_filtered_complex::grade(Chain_offset corner, std::size_t parameter) const {
  if (grades_->encoding != Grade_encoding::Indexed)
    throw std::logic_error("grade() addresses indexed codes; physical values require their exact typed view.");
  if (parameter >= num_parameters()) throw std::out_of_range("Grade parameter is outside its extent.");
  if (grades_->storage != Lifetime_storage::DegreeRips)
    return detail::packed_storage::visit_layout(std::span<const Grade_index>(grades_->grade_indices), num_parameters(),
                                                [&](auto layout) { return layout.at(corner, parameter); });
  if (corner >= grades_->degree_first_indices.size())
    throw std::out_of_range("Implicit corner ID is outside the payload.");
  auto next = std::upper_bound(grades_->cell_corner_offsets.begin(), grades_->cell_corner_offsets.end(), corner);
  Cell_id cell = static_cast<Cell_id>(next - grades_->cell_corner_offsets.begin() - 1);
  return detail::packed_storage::code_at(*grades_, cell, corner, parameter);
}

inline bool Multi_parameter_filtered_complex::has_empty_lifetime(Cell_id cell) const {
  auto [first, last] = corner_range(cell);
  return first == last;
}

inline Multi_parameter_filtered_complex::Multi_parameter_filtered_complex()
    : Multi_parameter_filtered_complex(detail::packed_storage::seeded_empty()) {}

namespace detail::packed_storage {
inline Packed_topology copy_topology(Topology_view t) {
  Packed_topology topology;
  topology.boundary_offsets.assign(t.boundary_offsets.begin(), t.boundary_offsets.end());
  topology.boundary_indices.assign(t.boundary_cell_ids.begin(), t.boundary_cell_ids.end());
  topology.dimensions.assign(t.dimensions.begin(), t.dimensions.end());
  return topology;
}
}  // namespace detail::packed_storage

inline Multi_parameter_filtered_complex::Multi_parameter_filtered_complex(Topology_view t, Grade_view g, int field,
                                                                          bool check_complex)
    : Multi_parameter_filtered_complex(from_owned(detail::packed_storage::copy_topology(t),
                                                  detail::packed_storage::copy_grades(g), field, check_complex)) {}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::from_owned(Packed_topology t, Packed_grades g,
                                                                                     int field, bool check_complex) {
  if (field != 2) throw std::invalid_argument("Packed complexes support F2 only.");
  const bool strict = g.encoding == Grade_encoding::Indexed;
  auto topology = detail::packed_storage::make_topology(std::move(t.boundary_offsets), std::move(t.boundary_indices),
                                                        std::move(t.dimensions), strict);
  if (check_complex) detail::packed_storage::check_square_zero(*topology);
  auto grades = detail::packed_storage::publish_grades(std::move(g), *topology);
  return Multi_parameter_filtered_complex(std::move(topology), std::move(grades));
}

inline Topology_view Multi_parameter_filtered_complex::topology_view() const {
  return {topology_->boundary_offsets, topology_->boundary_indices, topology_->dimensions};
}
inline Grade_view Multi_parameter_filtered_complex::grade_view() const {
  Grade_view v{grades_->scalar,
               grades_->encoding,
               grades_->storage,
               nullptr,
               0,
               num_cells(),
               num_parameters(),
               grades_->cell_corner_offsets,
               nullptr,
               nullptr,
               grades_->axis_lengths};
  if (grades_->encoding == Grade_encoding::Physical)
    std::visit(
        [&](const auto& data) {
          v.values = data.data();
          v.value_count = data.size();
        },
        grades_->physical_values);
  else if (grades_->storage == Lifetime_storage::DegreeRips) {
    v.values = grades_->degree_first_indices.data();
    v.value_count = grades_->degree_first_indices.size();
    v.second_axis_starts = grades_->degree_second_starts.data();
    v.second_axis_steps = grades_->degree_second_steps.data();
  } else {
    v.values = grades_->grade_indices.data();
    v.value_count = grades_->grade_indices.size();
  }
  if (grades_->encoding == Grade_encoding::Physical && grades_->storage == Lifetime_storage::DegreeRips) {
    std::visit([&](const auto& data) { v.second_axis_starts = data.data(); }, grades_->physical_second_starts);
    std::visit([&](const auto& data) { v.second_axis_steps = data.data(); }, grades_->physical_second_steps);
  }
  return v;
}
inline std::shared_ptr<const Multi_parameter_filtered_complex> Multi_parameter_filtered_complex::snapshot_owner()
    const {
  return std::make_shared<const Multi_parameter_filtered_complex>(*this);
}
inline std::size_t Multi_parameter_filtered_complex::get_number_of_cycle_generators() const { return num_cells(); }
inline std::size_t Multi_parameter_filtered_complex::get_number_of_parameters() const { return num_parameters(); }
inline Chain_dimension Multi_parameter_filtered_complex::get_max_dimension() const {
  return topology_->degree_values.empty() ? nullDimension : topology_->degree_values.back();
}
inline bool Multi_parameter_filtered_complex::is_ordered_by_dimension() const {
  return std::is_sorted(topology_->dimensions.begin(), topology_->dimensions.end());
}
inline std::span<const Chain_dimension> Multi_parameter_filtered_complex::get_dimensions() const {
  return topology_->dimensions;
}
inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::with_grades(Grade_view replacement) const {
  if (replacement.encoding == Grade_encoding::Indexed && grades_->encoding != Grade_encoding::Indexed)
    detail::packed_storage::check_strict_topology(*topology_);
  auto grades = detail::packed_storage::publish_grades(detail::packed_storage::copy_grades(replacement), *topology_);
  return Multi_parameter_filtered_complex(topology_, std::move(grades));
}
inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::with_grades(
    std::span<const Grade_index> grade_indices, std::size_t grade_rows,
    std::optional<std::span<const Chain_offset>> cell_corner_offsets) const {
  if (grades_->encoding != Grade_encoding::Indexed)
    throw std::invalid_argument("Indexed grade replacement requires an indexed snapshot or a full Grade_view.");
  if (grade_indices.size() != detail::packed_storage::checked_product(grade_rows, num_parameters()))
    throw std::invalid_argument("grade_indices shape does not match its parameter schema.");
  auto grades =
      detail::packed_storage::make_explicit_grades(std::vector<Grade_index>(grade_indices.begin(), grade_indices.end()),
                                                   grade_rows, num_cells(), grades_->axis_lengths, cell_corner_offsets);
  detail::packed_storage::check_lifetimes(*topology_, *grades);
  return Multi_parameter_filtered_complex(topology_, std::move(grades));
}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::remap(
    const std::vector<std::span<const Grade_index>>& axis_maps, std::span<const Chain_offset> new_axis_lengths) const {
  if (grades_->encoding != Grade_encoding::Indexed)
    throw std::invalid_argument("Axis remapping addresses indexed grade codes.");
  detail::packed_storage::check_axes(new_axis_lengths);
  if (axis_maps.size() != num_parameters() || new_axis_lengths.size() != num_parameters())
    throw std::invalid_argument("Axis remapping must provide one map and target length per parameter.");
  for (std::size_t p = 0; p < num_parameters(); ++p) {
    if (axis_maps[p].size() != grades_->axis_lengths[p])
      throw std::invalid_argument("Axis map length does not match the original finite axis.");
    Grade_index previous = 0;
    for (auto code : axis_maps[p]) {
      if (code < 0 || static_cast<Chain_offset>(code) >= new_axis_lengths[p])
        throw std::invalid_argument("Axis map values must be finite indices on the target axis.");
      if (code < previous) throw std::invalid_argument("Separate axis maps must be nondecreasing.");
      previous = code;
    }
  }
  // Each map is nondecreasing on finite codes and fixes the -1/-2 sentinels, hence monotone for code_leq: a face corner
  // below a source corner maps below its image, and re-minimization (or the constant-axis collapse) keeps a corner
  // below every image. The published lifetime inclusion is thus preserved without a recheck.
  if (storage_kind() == Lifetime_storage::DegreeRips) {
    auto grades = std::make_shared<Packed_grades>();
    grades->num_parameters = 2;
    grades->cell_count = num_cells();
    grades->scalar = Grade_scalar::Int32;
    grades->encoding = Grade_encoding::Indexed;
    grades->is_kcritical = true;
    grades->storage = Lifetime_storage::DegreeRips;
    grades->axis_lengths.assign(new_axis_lengths.begin(), new_axis_lengths.end());
    grades->cell_corner_offsets.resize(num_cells() + 1);
    grades->degree_first_indices.reserve(grades_->degree_first_indices.size());
    grades->degree_second_starts.resize(num_cells(), 0);
    grades->degree_second_steps.resize(num_cells(), 1);
    auto remap_first = [&](Chain_offset corner) {
      auto code = grades_->degree_first_indices[corner];
      return code < 0 ? code : axis_maps[0][code];
    };
    for (std::size_t cell = 0; cell < num_cells(); ++cell) {
      grades->cell_corner_offsets[cell] = grades->degree_first_indices.size();
      auto [first, last] = corner_range(static_cast<Cell_id>(cell));
      if (first == last) continue;
      auto mapped_second = [&](Chain_offset corner) {
        return axis_maps[1][detail::packed_storage::implicit_second(*grades_, static_cast<Cell_id>(cell), corner)];
      };
      auto start = mapped_second(first);
      grades->degree_second_starts[cell] = start;
      if (last - first > 1 && mapped_second(last - 1) == start) {
        // A constant second axis leaves one principal corner at the least first-axis code.
        auto minimum = remap_first(first);
        for (Chain_offset corner = first + 1; corner < last; ++corner) {
          auto code = remap_first(corner);
          if (detail::packed_storage::code_less(code, minimum)) minimum = code;
        }
        grades->degree_first_indices.push_back(minimum);
        continue;
      }
      if (last - first > 1) {
        auto previous = start;
        auto step = static_cast<std::int64_t>(mapped_second(first + 1)) - start;
        if (step == 0 || step < std::numeric_limits<Grade_index>::min() ||
            step > std::numeric_limits<Grade_index>::max())
          throw std::invalid_argument(
              "Implicit DegreeRips remapping produces a non-affine or partially collapsed second-axis sequence; "
              "call materialize_corners() before remap().");
        for (Chain_offset corner = first + 1; corner < last; ++corner) {
          auto mapped = mapped_second(corner);
          if (static_cast<std::int64_t>(mapped) - previous != step)
            throw std::invalid_argument(
                "Implicit DegreeRips remapping produces a non-affine or partially collapsed second-axis sequence; "
                "call materialize_corners() before remap().");
          previous = mapped;
        }
        grades->degree_second_steps[cell] = static_cast<Grade_index>(step);
      }
      for (Chain_offset corner = first; corner < last; ++corner)
        grades->degree_first_indices.push_back(remap_first(corner));
    }
    grades->cell_corner_offsets[num_cells()] = grades->degree_first_indices.size();
    detail::packed_storage::derive_present_cells(*grades);
    return Multi_parameter_filtered_complex(topology_, std::move(grades));
  }
  std::vector<Grade_index> codes(grades_->grade_indices.size());
  const auto rows = codes.size() / num_parameters();
  detail::packed_storage::visit_layout(
      std::span<const Grade_index>(grades_->grade_indices), num_parameters(), [&](auto layout) {
        for (std::size_t row = 0; row < rows; ++row) {
          auto old = layout.row(row);
          for (std::size_t p = 0; p < num_parameters(); ++p)
            codes[row * num_parameters() + p] = old[p] < 0 ? old[p] : axis_maps[p][old[p]];
        }
      });
  std::optional<std::span<const Chain_offset>> offsets;
  if (is_kcritical()) offsets = grades_->cell_corner_offsets;
  auto grades = detail::packed_storage::make_explicit_grades(
      std::move(codes), rows, num_cells(), std::vector<Chain_offset>(new_axis_lengths.begin(), new_axis_lengths.end()),
      offsets);
  return Multi_parameter_filtered_complex(topology_, std::move(grades));
}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::materialize_corners() const {
  if (grades_->encoding == Grade_encoding::Physical && grades_->storage == Lifetime_storage::DegreeRips) {
    Packed_grades replacement = *grades_;
    replacement.storage = Lifetime_storage::MultiCritical;
    std::visit(
        [&](const auto& values) {
          using T = typename std::remove_reference_t<decltype(values)>::value_type;
          std::vector<T> output(detail::packed_storage::checked_product(values.size(), 2));
          const auto view = grade_view();
          for (std::size_t cell = 0; cell < num_cells(); ++cell) {
            auto [first, last] = corner_range(static_cast<Cell_id>(cell));
            for (auto corner = first; corner < last; ++corner) {
              output[2 * corner] = values[corner];
              output[2 * corner + 1] = detail::affine_grade<T>(view, cell, corner);
            }
          }
          replacement.physical_values = std::move(output);
        },
        grades_->physical_values);
    replacement.physical_second_starts = std::vector<double>{};
    replacement.physical_second_steps = std::vector<double>{};
    return Multi_parameter_filtered_complex(topology_,
                                            detail::packed_storage::publish_grades(std::move(replacement), *topology_));
  }
  if (storage_kind() != Lifetime_storage::DegreeRips) return *this;
  const auto rows = grades_->degree_first_indices.size();
  std::vector<Grade_index> codes(detail::packed_storage::checked_product(rows, 2));
  for (std::size_t cell = 0; cell < num_cells(); ++cell) {
    auto [first, last] = corner_range(static_cast<Cell_id>(cell));
    for (Chain_offset corner = first; corner < last; ++corner) {
      codes[corner * 2] = grades_->degree_first_indices[corner];
      codes[corner * 2 + 1] = detail::packed_storage::implicit_second(*grades_, static_cast<Cell_id>(cell), corner);
    }
  }
  auto grades =
      detail::packed_storage::make_explicit_grades(std::move(codes), rows, num_cells(), grades_->axis_lengths,
                                                   std::span<const Chain_offset>(grades_->cell_corner_offsets));
  return Multi_parameter_filtered_complex(topology_, std::move(grades));
}

inline std::int64_t Multi_parameter_filtered_complex::euler_at(std::span<const Grade_index> query) const {
  if (grades_->encoding != Grade_encoding::Indexed)
    throw std::invalid_argument("Euler code queries require indexed grades.");
  if (query.size() != num_parameters())
    throw std::invalid_argument("Euler query must contain one grade code per parameter.");
  for (std::size_t p = 0; p < query.size(); ++p) detail::packed_storage::check_code(query[p], grades_->axis_lengths[p]);
  std::int64_t count = 0;
  for (std::size_t cell = 0; cell < num_cells(); ++cell) {
    auto [first, last] = corner_range(static_cast<Cell_id>(cell));
    bool active = false;
    for (Chain_offset corner = first; corner < last && !active; ++corner) {
      active = true;
      for (std::size_t p = 0; p < num_parameters(); ++p) {
        auto value = detail::packed_storage::code_at(*grades_, static_cast<Cell_id>(cell), corner, p);
        if (value == -2 || !detail::packed_storage::code_leq(value, query[p])) {
          active = false;
          break;
        }
      }
    }
    if (active) count += topology_->dimensions[cell] % 2 == 0 ? 1 : -1;
  }
  return count;
}

inline std::vector<std::int64_t> Multi_parameter_filtered_complex::euler_grid(
    const std::vector<std::span<const Grade_index>>& axis_codes) const {
  if (grades_->encoding != Grade_encoding::Indexed)
    throw std::invalid_argument("Euler code grids require indexed grades.");
  if (axis_codes.size() != num_parameters())
    throw std::invalid_argument("Euler grid must provide one axis of grade codes per parameter.");
  std::size_t size = 1;
  for (std::size_t p = 0; p < num_parameters(); ++p) {
    if (axis_codes[p].size() && size > std::vector<std::int64_t>().max_size() / axis_codes[p].size())
      throw std::overflow_error("Euler grid allocation size exceeds the native vector size limit.");
    size *= axis_codes[p].size();
    for (auto code : axis_codes[p]) detail::packed_storage::check_code(code, grades_->axis_lengths[p]);
  }
  std::vector<std::int64_t> out(size);
  std::vector<Grade_index> query(num_parameters());
  for (std::size_t index = 0; index < size; ++index) {
    auto remainder = index;
    for (std::size_t p = num_parameters(); p-- > 0;) {
      query[p] = axis_codes[p][remainder % axis_codes[p].size()];
      remainder /= axis_codes[p].size();
    }
    out[index] = euler_at(query);
  }
  return out;
}

namespace detail::packed_storage {
inline Packed_grades grade_metadata(const Packed_grades& g) {
  Packed_grades result;
  result.scalar = g.scalar;
  result.encoding = g.encoding;
  result.storage = g.storage;
  result.num_parameters = g.num_parameters;
  result.cell_count = g.cell_count;
  result.is_kcritical = g.is_kcritical;
  result.cell_corner_offsets = g.cell_corner_offsets;
  result.axis_lengths = g.axis_lengths;
  return result;
}
template <class T>
T checked_coordinate(long double value) {
  if (std::isnan(value)) throw std::invalid_argument("A transformed grade cannot be NaN.");
  if constexpr (std::is_integral_v<T>) {
    // Explicit conversions: the comparisons are in long double, as before (no -Wimplicit-const-int-float-conversion).
    if (!std::isfinite(value) || value <= static_cast<long double>(std::numeric_limits<T>::lowest()) ||
        value >= static_cast<long double>(std::numeric_limits<T>::max()))
      throw std::overflow_error("Transformed finite grade is outside its scalar range.");
  } else if (std::isfinite(value) && std::abs(value) > std::numeric_limits<T>::max())
    throw std::overflow_error("Transformed grade is outside its scalar range.");
  return static_cast<T>(value);
}
template <class T, class U>
T convert_coordinate(U value) {
  if (value == negative_infinity<U>()) return negative_infinity<T>();
  if (value == positive_infinity<U>()) return positive_infinity<T>();
  if constexpr (std::is_same_v<T, U>)
    return value;
  else if constexpr (std::is_integral_v<T> && std::is_integral_v<U>) {
    const auto exact = static_cast<detail::Wide_integer>(value);
    if (exact <= std::numeric_limits<T>::lowest() || exact >= std::numeric_limits<T>::max())
      throw std::overflow_error("Finite grid coordinate exceeds the target scalar range.");
    return static_cast<T>(value);
  }
  return checked_coordinate<T>(static_cast<long double>(value));
}
}  // namespace detail::packed_storage

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::astype(Grade_scalar scalar) const {
  if (grades_->encoding == Grade_encoding::Indexed) {
    if (scalar != Grade_scalar::Int32) throw std::invalid_argument("Indexed storage always uses int32 codes.");
    return *this;
  }
  if (scalar == grades_->scalar) return *this;
  Packed_grades replacement = detail::packed_storage::grade_metadata(*grades_);
  replacement.scalar = scalar;
  auto convert = [&]<class T>() {
    std::vector<T> output;
    std::visit(
        [&](const auto& input) {
          output.reserve(input.size());
          for (auto value : input) output.push_back(detail::packed_storage::convert_coordinate<T>(value));
        },
        grades_->physical_values);
    replacement.physical_values = std::move(output);
    if (storage_kind() == Lifetime_storage::DegreeRips) {
      auto convert_affine = [&](const auto& source) {
        std::vector<T> out;
        std::visit(
            [&](const auto& values) {
              out.reserve(values.size());
              for (auto value : values) out.push_back(detail::packed_storage::convert_coordinate<T>(value));
            },
            source);
        return out;
      };
      replacement.physical_second_starts = convert_affine(grades_->physical_second_starts);
      replacement.physical_second_steps = convert_affine(grades_->physical_second_steps);
    }
  };
  switch (scalar) {
    case Grade_scalar::Int32:
      convert.template operator()<std::int32_t>();
      break;
    case Grade_scalar::Int64:
      convert.template operator()<std::int64_t>();
      break;
    case Grade_scalar::Float32:
      convert.template operator()<float>();
      break;
    case Grade_scalar::Float64:
      convert.template operator()<double>();
      break;
  }
  return Multi_parameter_filtered_complex(topology_,
                                          detail::packed_storage::publish_grades(std::move(replacement), *topology_));
}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::normalize(
    std::span<const double> translation, std::span<const double> scale) const {
  if (grades_->encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed normalization belongs to the caller-owned coordinate grid.");
  if (storage_kind() == Lifetime_storage::DegreeRips) return materialize_corners().normalize(translation, scale);
  if (translation.size() != num_parameters() || scale.size() != num_parameters())
    throw std::invalid_argument("Normalization extent does not match snapshot.");
  for (std::size_t p = 0; p < num_parameters(); ++p)
    if (!std::isfinite(translation[p]) || !std::isfinite(scale[p]) || scale[p] <= 0)
      throw std::invalid_argument("Normalization requires finite translation and positive finite scales.");
  Packed_grades replacement = *grades_;
  std::visit(
      [&](auto& values) {
        using T = typename std::remove_reference_t<decltype(values)>::value_type;
        std::vector<T> shifts(num_parameters()), divisors(num_parameters());
        for (std::size_t p = 0; p < num_parameters(); ++p) {
          if constexpr (std::is_integral_v<T>) {
            const auto bound = std::ldexp(1.0, std::numeric_limits<T>::digits);
            if (translation[p] <= -bound || translation[p] >= bound || scale[p] >= bound)
              throw std::overflow_error("Normalization parameters exceed the physical scalar range.");
          } else if (std::abs(translation[p]) > std::numeric_limits<T>::max() ||
                     scale[p] > std::numeric_limits<T>::max())
            throw std::overflow_error("Normalization parameters exceed the physical scalar range.");
          shifts[p] = static_cast<T>(translation[p]);
          divisors[p] = static_cast<T>(scale[p]);
          if (divisors[p] == 0)
            throw std::invalid_argument("Normalization scale rounds to zero in physical scalar precision.");
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
          if (values[i] == detail::packed_storage::negative_infinity<T>() ||
              values[i] == detail::packed_storage::positive_infinity<T>())
            continue;
          const auto p = i % num_parameters();
          if constexpr (std::is_integral_v<T>) {
            const detail::Wide_integer result =
                (static_cast<detail::Wide_integer>(values[i]) - shifts[p]) / divisors[p];
            if (result <= std::numeric_limits<T>::lowest() || result >= std::numeric_limits<T>::max())
              throw std::overflow_error("Normalized finite grade exceeds its scalar range.");
            values[i] = static_cast<T>(result);
          } else
            values[i] = static_cast<T>((values[i] - shifts[p]) / divisors[p]);
        }
      },
      replacement.physical_values);
  return Multi_parameter_filtered_complex(topology_,
                                          detail::packed_storage::publish_grades(std::move(replacement), *topology_));
}

namespace detail::packed_storage {
template <class A, class B>
bool numeric_less(A a, B b) {
  if (a == negative_infinity<A>()) return b != negative_infinity<B>();
  if (b == negative_infinity<B>()) return false;
  if (b == positive_infinity<B>()) return a != positive_infinity<A>();
  if (a == positive_infinity<A>()) return false;
  if constexpr (std::is_integral_v<A> && std::is_integral_v<B>)
    return static_cast<detail::Wide_integer>(a) < static_cast<detail::Wide_integer>(b);
  else if constexpr (std::is_floating_point_v<A> && std::is_integral_v<B>) {
    const A bound = std::ldexp(A{1}, std::numeric_limits<B>::digits);
    if (a < -bound) return true;
    if (a >= bound) return false;
    const detail::Wide_integer whole = static_cast<detail::Wide_integer>(a);
    return whole < b || (whole == b && a < static_cast<A>(whole));
  } else if constexpr (std::is_integral_v<A> && std::is_floating_point_v<B>) {
    const B bound = std::ldexp(B{1}, std::numeric_limits<A>::digits);
    if (b >= bound) return true;
    if (b < -bound) return false;
    const detail::Wide_integer whole = static_cast<detail::Wide_integer>(b);
    return a < whole || (a == whole && b > static_cast<B>(whole));
  } else
    return a < b;
}

template <class T, class Axis>
bool nearer_lower(T value, Axis lower, Axis upper) {
  if (value == negative_infinity<T>() || value == positive_infinity<T>()) return false;
  if (upper == positive_infinity<Axis>()) return lower != negative_infinity<Axis>();
  if (lower == negative_infinity<Axis>()) return false;
  double terms[4]{};
  const long double bound = std::ldexp(1.0L, 120);
  if (std::abs(static_cast<long double>(value)) >= bound || std::abs(static_cast<long double>(lower)) >= bound ||
      std::abs(static_cast<long double>(upper)) >= bound) {
    const double v = static_cast<double>(value), a = static_cast<double>(lower), b = static_cast<double>(upper);
    const double midpoint = std::midpoint(a, b);
    if (v < midpoint) return true;
    if (v > midpoint) return false;
    // At the rounded midpoint both differences are finite. Their error-free
    // residuals retain tiny endpoint tails without doubling huge coordinates.
    terms[0] = v - a;
    const double first_rounding = terms[0] - v;
    terms[1] = (v - (terms[0] - first_rounding)) - (a + first_rounding);
    terms[2] = v - b;
    const double second_rounding = terms[2] - v;
    terms[3] = (v - (terms[2] - second_rounding)) - (b + second_rounding);
  } else {
    const detail::Wide_integer v = static_cast<detail::Wide_integer>(value),
                               a = static_cast<detail::Wide_integer>(lower),
                               b = static_cast<detail::Wide_integer>(upper);
    const detail::Wide_integer gap = v * 2 - a - b;
    if (gap >= 4) return false;
    if (gap <= -4) return true;
    auto fraction = [](auto x, const detail::Wide_integer& whole) {
      using U = decltype(x);
      if constexpr (std::is_integral_v<U>)
        return 0.0;
      else
        return static_cast<double>(x - static_cast<U>(whole));
    };
    terms[0] = static_cast<double>(gap);
    terms[1] = 2 * fraction(value, v);
    terms[2] = -fraction(lower, a);
    terms[3] = -fraction(upper, b);
  }
  double expansion[4]{};
  std::size_t count = 0;
  // Exact floating expansion on stack; a strict negative sign chooses the lower
  // neighbor, while an exact tie retains the upper neighbor.
  for (double term : terms) {
    double next[4]{}, q = term;
    std::size_t written = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const double sum = q + expansion[i], z = sum - q;
      const double residual = (q - (sum - z)) + (expansion[i] - z);
      if (residual != 0) next[written++] = residual;
      q = sum;
    }
    if (q != 0 || !written) next[written++] = q;
    std::copy_n(next, written, expansion);
    count = written;
  }
  return expansion[count - 1] < 0;
}

template <class Axis>
Packed_grades coarsen_payload(const Packed_grades& original, std::span<const Numeric_axis_view> views,
                              bool coordinate) {
  const auto parameters = original.num_parameters;
  std::vector<std::span<const Axis>> axes;
  axes.reserve(parameters);
  for (std::size_t p = 0; p < parameters; ++p) {
    if (views[p].size && !views[p].values) throw std::invalid_argument("Coarsening axis has a null payload.");
    const auto data = static_cast<const Axis*>(views[p].values);
    auto axis = std::span<const Axis>(data, views[p].size);
    if (axis.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::overflow_error("Coarsening axis exceeds int32 coordinates.");
    if (!std::is_sorted(axis.begin(), axis.end()))
      throw std::invalid_argument("Coarsening axes must be nondecreasing.");
    if constexpr (std::is_floating_point_v<Axis>)
      for (auto value : axis)
        if (std::isnan(value)) throw std::invalid_argument("Coarsening axes cannot contain NaN.");
    axes.push_back(axis);
  }
  Packed_grades replacement = coordinate ? grade_metadata(original) : original;
  auto nearest = [&](auto value, std::size_t p) {
    const auto axis = axes[p];
    if (axis.empty()) return std::size_t{0};
    const auto it =
        std::lower_bound(axis.begin(), axis.end(), value, [](Axis a, auto b) { return numeric_less(a, b); });
    auto index = static_cast<std::size_t>(it - axis.begin());
    if (it != axis.end() && index && nearer_lower(value, axis[index - 1], *it)) --index;
    return index;
  };
  if (coordinate) {
    replacement.scalar = Grade_scalar::Int32;
    std::vector<std::int32_t> output;
    std::visit(
        [&](const auto& values) {
          output.resize(values.size());
          for (std::size_t i = 0; i < values.size(); ++i)
            output[i] = static_cast<std::int32_t>(nearest(values[i], i % parameters));
        },
        original.physical_values);
    replacement.physical_values = std::move(output);
  } else
    std::visit(
        [&](auto& values) {
          using T = typename std::remove_reference_t<decltype(values)>::value_type;
          for (std::size_t i = 0; i < values.size(); ++i) {
            const auto p = i % parameters, index = nearest(values[i], p);
            if (index == axes[p].size())
              values[i] = positive_infinity<T>();
            else {
              const auto selected = axes[p][index];
              const T converted = convert_coordinate<T>(selected);
              if constexpr (std::is_integral_v<Axis> && std::is_floating_point_v<T>) {
                if (selected != negative_infinity<Axis>() && selected != positive_infinity<Axis>() &&
                    !detail::exactly_representable_as_float<T>(selected))
                  throw std::overflow_error(
                      "Selected finite integer grid coordinate is not exactly representable in physical grade "
                      "precision.");
              }
              values[i] = converted;
            }
          }
        },
        replacement.physical_values);
  return replacement;
}
}  // namespace detail::packed_storage

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::coarsen(
    const std::vector<std::vector<double>>& grid, bool coordinate) const {
  std::vector<Numeric_axis_view> views;
  views.reserve(grid.size());
  for (const auto& axis : grid) views.push_back({Grade_scalar::Float64, axis.data(), axis.size()});
  return coarsen(std::span<const Numeric_axis_view>(views), coordinate);
}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::coarsen(
    std::span<const Numeric_axis_view> grid, bool coordinate) const {
  if (grades_->encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed coarsening uses the named axis remap operation.");
  if (grid.size() < num_parameters()) throw std::invalid_argument("Grid has fewer axes than the snapshot.");
  if (!num_parameters()) return *this;
  const auto scalar = grid[0].scalar;
  for (std::size_t p = 0; p < num_parameters(); ++p)
    if (grid[p].scalar != scalar) throw std::invalid_argument("Coarsening axes must share one scalar tag.");
  if (storage_kind() == Lifetime_storage::DegreeRips) return materialize_corners().coarsen(grid, coordinate);
  Packed_grades replacement;
  switch (scalar) {
    case Grade_scalar::Int32:
      replacement = detail::packed_storage::coarsen_payload<std::int32_t>(*grades_, grid, coordinate);
      break;
    case Grade_scalar::Int64:
      replacement = detail::packed_storage::coarsen_payload<std::int64_t>(*grades_, grid, coordinate);
      break;
    case Grade_scalar::Float32:
      replacement = detail::packed_storage::coarsen_payload<float>(*grades_, grid, coordinate);
      break;
    case Grade_scalar::Float64:
      replacement = detail::packed_storage::coarsen_payload<double>(*grades_, grid, coordinate);
      break;
  }
  return Multi_parameter_filtered_complex(topology_,
                                          detail::packed_storage::publish_grades(std::move(replacement), *topology_));
}

namespace detail::packed_storage {
// Unsigned keys with the order of `<` on the scalar; the two zeros compare equal and share a key.
template <class T>
auto order_key(T value) {
  using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
  constexpr U sign = U{1} << (8 * sizeof(T) - 1);
  if constexpr (std::is_integral_v<T>) {
    return static_cast<U>(static_cast<U>(value) ^ sign);
  } else {
    const U bits = std::bit_cast<U>(value == 0 ? T{0} : value);
    return static_cast<U>(bits & sign ? ~bits : bits | sign);
  }
}

// Radix sort of (key, corner) pairs on the bits below `shift + 8`; equal keys end up adjacent in any order. Large
// ranges are split in place on their top digit, so the stable LSD passes only ever need a bounded scratch.
template <class Key, class Index>
struct Key_sorter {
  static constexpr std::size_t lsd_limit = std::size_t{1} << 20;
  std::vector<Key> key_scratch;
  std::vector<Index> corner_scratch;

  void sort(Key* keys, Index* corners, std::size_t count, int shift) {
    if (count <= lsd_limit) return lsd(keys, corners, count, shift);
    std::array<std::size_t, 256> next{}, end{};
    for (std::size_t i = 0; i < count; ++i) ++end[(keys[i] >> shift) & 0xff];
    if (end[(keys[0] >> shift) & 0xff] == count) {  // a common digit: split on the next one
      if (shift) sort(keys, corners, count, shift - 8);
      return;
    }
    for (std::size_t b = 0, first = 0; b < 256; ++b) {
      next[b] = first;
      first += end[b];
      end[b] = first;
    }
    for (std::size_t b = 0; b < 256; ++b)
      while (next[b] < end[b]) {
        const auto digit = (keys[next[b]] >> shift) & 0xff;
        if (digit == b) {
          ++next[b];
        } else {
          const auto target = next[digit]++;
          std::swap(keys[next[b]], keys[target]);
          std::swap(corners[next[b]], corners[target]);
        }
      }
    if (!shift) return;
    for (std::size_t b = 0, first = 0; b < 256; first = end[b++])
      if (end[b] - first > 1) sort(keys + first, corners + first, end[b] - first, shift - 8);
  }

  void lsd(Key* keys, Index* corners, std::size_t count, int shift) {
    if (count < 2) return;
    const std::size_t digits = static_cast<std::size_t>(shift) / 8 + 1;
    std::array<std::array<std::size_t, 256>, sizeof(Key)> counts{};
    for (std::size_t i = 0; i < count; ++i)
      for (std::size_t d = 0; d < digits; ++d) ++counts[d][(keys[i] >> (8 * d)) & 0xff];
    key_scratch.resize(std::max(key_scratch.size(), count));
    corner_scratch.resize(std::max(corner_scratch.size(), count));
    Key *source = keys, *target = key_scratch.data();
    Index *source_corners = corners, *target_corners = corner_scratch.data();
    for (std::size_t d = 0; d < digits; ++d) {
      auto& slots = counts[d];
      if (slots[(source[0] >> (8 * d)) & 0xff] == count) continue;
      for (std::size_t b = 0, first = 0; b < 256; ++b) first += std::exchange(slots[b], first);
      for (std::size_t i = 0; i < count; ++i) {
        const auto slot = slots[(source[i] >> (8 * d)) & 0xff]++;
        target[slot] = source[i];
        target_corners[slot] = source_corners[i];
      }
      std::swap(source, target);
      std::swap(source_corners, target_corners);
    }
    if (source != keys) {
      std::copy_n(source, count, keys);
      std::copy_n(source_corners, count, corners);
    }
  }
};

// Gives each run of equal keys the next rank, and moves the first corner of run i to corners[i]. Returns the runs.
template <class Key, class Index, class Rank_at>
std::size_t rank_runs(const Key* keys, Index* corners, std::size_t count, std::size_t first_rank, Rank_at rank_at) {
  std::size_t runs = 0;
  for (std::size_t i = 0; i < count; ++runs) {
    const Key key = keys[i];
    const Index corner = corners[i];
    const auto rank = static_cast<std::int32_t>(first_rank + runs);
    for (; i < count && keys[i] == key; ++i) rank_at(corners[i]) = rank;
    corners[runs] = corner;
  }
  return runs;
}

#ifdef GUDHI_USE_TBB
// Sorts the (key, corner) pairs in parallel: sample quantiles cut the keys into buckets, rows are scattered into them,
// and each bucket is sorted alone. Returns the first pair and the first rank of every bucket, then the totals.
// Meanwhile `rank_at` holds the bucket of each row.
template <class Key, class Index, class Key_at, class Rank_at>
std::vector<std::array<std::size_t, 2>> sort_buckets(Key* keys, Index* corners, std::size_t rows, Key_at key_at,
                                                     Rank_at rank_at) {
  const std::size_t buckets = std::bit_floor(std::min<std::size_t>(rows >> 12, 1024)), blocks = 64;
  std::vector<Key> splitters(16 * buckets);
  std::uint64_t state = 0;
  for (auto& key : splitters) key = key_at(((state += 0x9e3779b97f4a7c15) >> 16) % rows);
  std::sort(splitters.begin(), splitters.end());
  for (std::size_t b = 1; b < buckets; ++b) splitters[b - 1] = splitters[16 * b];
  std::vector<std::size_t> slots(blocks * buckets);  // per block: rows of each bucket, then their next slot
  tbb::parallel_for(std::size_t{0}, blocks, [&](std::size_t block) {
    for (auto row = rows * block / blocks, end = rows * (block + 1) / blocks; row < end; ++row) {
      const Key key = key_at(row);
      std::size_t bucket = 0;  // the number of splitters below the key
      for (auto half = buckets / 2; half; half /= 2) bucket += splitters[bucket + half - 1] < key ? half : 0;
      ++slots[block * buckets + bucket];
      rank_at(row) = static_cast<std::int32_t>(bucket);
    }
  });
  std::vector<std::array<std::size_t, 2>> begin(buckets + 1);
  for (std::size_t b = 0, first = 0; b < buckets; ++b) {
    for (std::size_t block = 0; block < blocks; ++block) first += std::exchange(slots[block * buckets + b], first);
    begin[b + 1][0] = first;
  }
  tbb::parallel_for(std::size_t{0}, blocks, [&](std::size_t block) {
    for (auto row = rows * block / blocks, end = rows * (block + 1) / blocks; row < end; ++row) {
      const auto target = slots[block * buckets + rank_at(row)]++;
      keys[target] = key_at(row);
      corners[target] = static_cast<Index>(row);
    }
  });
  tbb::enumerable_thread_specific<Key_sorter<Key, Index>> sorters;
  tbb::parallel_for(std::size_t{0}, buckets, [&](std::size_t b) {
    const auto first = begin[b][0], last = begin[b + 1][0];
    sorters.local().sort(keys + first, corners + first, last - first, 8 * sizeof(Key) - 8);
    std::size_t runs = first < last;
    for (auto i = first + 1; i < last; ++i) runs += keys[i] != keys[i - 1];
    begin[b + 1][1] = runs;
  });
  for (std::size_t b = 0; b < buckets; ++b) begin[b + 1][1] += begin[b][1];
  return begin;
}
#endif

// Exact ranks of one parameter: sort (key, corner) once, then rank the runs of equal keys; the axis is the sorted
// distinct coordinates.
template <class T, class Index>
void exact_axis(const std::vector<T>& values, std::size_t parameters, std::size_t parameter,
                std::vector<std::int32_t>& ranks, std::vector<T>& axis) {
  using Key = decltype(order_key(T{}));
  const std::size_t rows = values.size() / parameters;
  const auto keys = std::make_unique_for_overwrite<Key[]>(rows);
  const auto corners = std::make_unique_for_overwrite<Index[]>(rows);
  const auto coordinate = [=, data = values.data()](std::size_t row) { return data[row * parameters + parameter]; };
  const auto key_at = [=](std::size_t row) { return order_key(coordinate(row)); };
  const auto rank_at = [=, data = ranks.data()](std::size_t row) -> std::int32_t& {
    return data[row * parameters + parameter];
  };
  const auto resize_axis = [&](std::size_t size) {
    if (size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::overflow_error("Coarsening axis exceeds int32 coordinates.");
    axis.resize(size);
  };
#ifdef GUDHI_USE_TBB
  // Four-byte keys and short axes have too few digits or rows to repay the split.
  if constexpr (sizeof(Key) == 8)
    if (rows >= std::size_t{1} << 20) {
      const auto begin = sort_buckets(keys.get(), corners.get(), rows, key_at, rank_at);
      resize_axis(begin.back()[1]);
      tbb::parallel_for(std::size_t{0}, begin.size() - 1, [&](std::size_t b) {
        const auto [first, rank] = begin[b];
        const auto runs = rank_runs(keys.get() + first, corners.get() + first, begin[b + 1][0] - first, rank, rank_at);
        for (std::size_t i = 0; i < runs; ++i) axis[rank + i] = coordinate(corners[first + i]);
      });
      return;
    }
#endif
  for (std::size_t row = 0; row < rows; ++row) {
    keys[row] = key_at(row);
    corners[row] = static_cast<Index>(row);
  }
  Key_sorter<Key, Index>{}.sort(keys.get(), corners.get(), rows, 8 * sizeof(Key) - 8);
  resize_axis(rank_runs(keys.get(), corners.get(), rows, 0, rank_at));
  for (std::size_t i = 0; i < axis.size(); ++i) axis[i] = coordinate(corners[i]);
}
}  // namespace detail::packed_storage

inline std::pair<Multi_parameter_filtered_complex, std::vector<decltype(Packed_grades::physical_values)>>
Multi_parameter_filtered_complex::coarsen_exact() const {
  if (grades_->encoding != Grade_encoding::Physical)
    throw std::invalid_argument("Indexed coarsening uses the named axis remap operation.");
  if (!num_parameters()) return {*this, {}};
  if (storage_kind() == Lifetime_storage::DegreeRips) return materialize_corners().coarsen_exact();
  const auto parameters = num_parameters();
  std::vector<decltype(Packed_grades::physical_values)> axes(parameters);
  Packed_grades replacement = detail::packed_storage::grade_metadata(*grades_);
  replacement.scalar = Grade_scalar::Int32;
  std::visit(
      [&](const auto& values) {
        using T = typename std::remove_cvref_t<decltype(values)>::value_type;
        std::vector<std::int32_t> ranks(values.size());
        for (std::size_t p = 0; p < parameters; ++p) {
          std::vector<T> axis;
          if (values.size() / parameters <= std::numeric_limits<std::uint32_t>::max())
            detail::packed_storage::exact_axis<T, std::uint32_t>(values, parameters, p, ranks, axis);
          else
            detail::packed_storage::exact_axis<T, std::uint64_t>(values, parameters, p, ranks, axis);
          axes[p] = std::move(axis);
        }
        replacement.physical_values = std::move(ranks);
      },
      grades_->physical_values);
  // A strictly increasing map keeps the published (sorted, minimal) corner rows canonical: no re-minimization.
  detail::packed_storage::derive_present_cells(replacement);
  return {Multi_parameter_filtered_complex(topology_, std::make_shared<const Packed_grades>(std::move(replacement))),
          std::move(axes)};
}

inline Multi_parameter_filtered_complex Multi_parameter_filtered_complex::nondecreasing() const {
  if (grades_->encoding == Grade_encoding::Indexed)
    return *this;  // Published indexed lifetimes already satisfy inclusion.
  if (grades_->storage == Lifetime_storage::DegreeRips) return materialize_corners().nondecreasing();
  Packed_grades replacement = *grades_;
  const auto source_topology = topology_view();
  // Process a topological order independent of stable IDs and dimension sign.
  std::vector<std::size_t> indegree(num_cells(), 0);
  std::vector<Cell_id> order;
  order.reserve(num_cells());
  for (std::size_t cell = 0; cell < num_cells(); ++cell)
    indegree[cell] = source_topology.boundary(static_cast<Cell_id>(cell)).size();
  std::vector<Chain_offset> dependent_offsets(num_cells() + 1, 0);
  for (auto face : topology_->boundary_indices) ++dependent_offsets[face + 1];
  std::partial_sum(dependent_offsets.begin(), dependent_offsets.end(), dependent_offsets.begin());
  auto next = dependent_offsets;
  std::vector<Cell_id> dependents(topology_->boundary_indices.size());
  for (std::size_t cell = 0; cell < num_cells(); ++cell)
    for (auto face : source_topology.boundary(static_cast<Cell_id>(cell)))
      dependents[next[face]++] = static_cast<Cell_id>(cell);
  for (std::size_t cell = 0; cell < num_cells(); ++cell)
    if (!indegree[cell]) order.push_back(static_cast<Cell_id>(cell));
  for (std::size_t i = 0; i < order.size(); ++i)
    for (auto j = dependent_offsets[order[i]]; j < dependent_offsets[order[i] + 1]; ++j)
      if (--indegree[dependents[j]] == 0) order.push_back(dependents[j]);
  if (order.size() != num_cells()) throw std::invalid_argument("Cannot repair lifetimes on cyclic incidence.");
  auto repair = [&](auto& values) {
    using T = typename std::remove_reference_t<decltype(values)>::value_type;
    const auto p = num_parameters();
    if (!p) return;  // No corner to repair.
    if (!is_kcritical()) {
      for (auto cell : order)
        for (auto face : source_topology.boundary(cell))
          for (std::size_t j = 0; j < p; ++j)
            values[cell * p + j] = std::max(values[cell * p + j], values[face * p + j]);
      return;
    }
    std::vector<T> scratch, intersection, repaired;
    repaired.reserve(values.size());
    std::vector<std::pair<std::size_t, std::size_t>> ranges(num_cells());
    for (auto cell : order) {
      auto [first, last] = corner_range(cell);
      scratch.assign(values.begin() + first * p, values.begin() + last * p);
      for (auto face : source_topology.boundary(cell)) {
        if (scratch.empty()) break;
        const auto [begin, end] = ranges[face];
        const auto targets = std::span<const T>(repaired).subspan(begin, end - begin);
        detail::packed_storage::intersect_corners<T>(scratch, targets, p, intersection);
        scratch.swap(intersection);
      }
      const auto begin = repaired.size();
      repaired.insert(repaired.end(), scratch.begin(), scratch.end());
      ranges[cell] = {begin, repaired.size()};
    }
    // Repack from topological to stable cell order.
    auto& offsets = replacement.cell_corner_offsets;
    values.clear();
    values.reserve(repaired.size());
    for (std::size_t cell = 0; cell < num_cells(); ++cell) {
      offsets[cell] = values.size() / p;
      const auto [first, last] = ranges[cell];
      values.insert(values.end(), repaired.begin() + first, repaired.begin() + last);
    }
    offsets[num_cells()] = values.size() / p;
  };
  std::visit(repair, replacement.physical_values);
  return Multi_parameter_filtered_complex(topology_,
                                          detail::packed_storage::publish_grades(std::move(replacement), *topology_));
}

inline Chain_edit_result Multi_parameter_filtered_complex::permute(std::span<const Cell_id> permutation) const {
  if (permutation.size() > num_cells()) throw std::invalid_argument("Permutation exceeds the stored basis.");
  Chain_edit_result result{*this, {}, {}};
  result.old_to_new.assign(num_cells(), detail::packed_storage::missing_rank);
  result.new_to_old.assign(permutation.begin(), permutation.end());
  for (std::size_t i = 0; i < permutation.size(); ++i) {
    if (permutation[i] >= num_cells() || result.old_to_new[permutation[i]] != detail::packed_storage::missing_rank)
      throw std::invalid_argument("Permutation contains an invalid or repeated cell ID.");
    result.old_to_new[permutation[i]] = static_cast<Cell_id>(i);
  }
  const auto source_topology = topology_view();
  Packed_topology topology;
  topology.boundary_offsets.reserve(permutation.size() + 1);
  topology.dimensions.reserve(permutation.size());
  for (auto cell : permutation) {
    topology.boundary_offsets.push_back(topology.boundary_indices.size());
    topology.dimensions.push_back(topology_->dimensions[cell]);
    for (auto face : source_topology.boundary(cell))
      if (result.old_to_new[face] != detail::packed_storage::missing_rank)
        topology.boundary_indices.push_back(result.old_to_new[face]);
  }
  topology.boundary_offsets.push_back(topology.boundary_indices.size());
  // Published rows are gathered unchanged: they stay canonical and contained in their retained faces.
  Packed_grades grades;
  grades.scalar = grades_->scalar;
  grades.encoding = grades_->encoding;
  grades.storage = grades_->storage;
  grades.num_parameters = grades_->num_parameters;
  grades.cell_count = permutation.size();
  grades.is_kcritical = grades_->is_kcritical;
  grades.axis_lengths = grades_->axis_lengths;
  if (grades.encoding == Grade_encoding::Physical && permutation.empty()) grades.num_parameters = 0;
  std::vector<Chain_offset> offsets;
  if (is_kcritical()) {
    offsets.reserve(permutation.size() + 1);
    Chain_offset rows = 0;
    for (auto cell : permutation) {
      offsets.push_back(rows);
      auto [first, last] = corner_range(cell);
      rows += last - first;
    }
    offsets.push_back(rows);
  }
  auto gather = [&](const auto& values) {
    using T = typename std::remove_reference_t<decltype(values)>::value_type;
    std::vector<T> out;
    const auto width = storage_kind() == Lifetime_storage::DegreeRips ? 1 : num_parameters();
    std::size_t rows = is_kcritical() ? offsets.back() : permutation.size();
    if (width && rows > out.max_size() / width) throw std::overflow_error("Permuted grades exceed vector capacity.");
    out.reserve(rows * width);
    for (auto cell : permutation) {
      auto [first, last] = corner_range(cell);
      out.insert(out.end(), values.begin() + first * width, values.begin() + last * width);
    }
    return out;
  };
  if (grades.encoding == Grade_encoding::Physical)
    std::visit([&](const auto& values) { grades.physical_values = gather(values); }, grades_->physical_values);
  if (grades.encoding == Grade_encoding::Physical && grades.storage == Lifetime_storage::DegreeRips) {
    auto gather_affine = [&](const auto& source, auto& destination) {
      std::visit(
          [&](const auto& values) {
            using T = typename std::remove_reference_t<decltype(values)>::value_type;
            std::vector<T> out;
            out.reserve(permutation.size());
            for (auto cell : permutation) out.push_back(values[cell]);
            destination = std::move(out);
          },
          source);
    };
    gather_affine(grades_->physical_second_starts, grades.physical_second_starts);
    gather_affine(grades_->physical_second_steps, grades.physical_second_steps);
  } else if (grades.encoding == Grade_encoding::Indexed && grades.storage == Lifetime_storage::DegreeRips) {
    grades.degree_first_indices = gather(grades_->degree_first_indices);
    grades.degree_second_starts.reserve(permutation.size());
    grades.degree_second_steps.reserve(permutation.size());
    for (auto cell : permutation) {
      grades.degree_second_starts.push_back(grades_->degree_second_starts[cell]);
      grades.degree_second_steps.push_back(grades_->degree_second_steps[cell]);
    }
  } else if (grades.encoding == Grade_encoding::Indexed)
    grades.grade_indices = gather(grades_->grade_indices);
  grades.cell_corner_offsets = std::move(offsets);
  detail::packed_storage::derive_present_cells(grades);
  result.complex = Multi_parameter_filtered_complex(
      detail::packed_storage::make_topology(std::move(topology.boundary_offsets), std::move(topology.boundary_indices),
                                            std::move(topology.dimensions), grades.encoding == Grade_encoding::Indexed),
      std::make_shared<const Packed_grades>(std::move(grades)));
  return result;
}

inline std::vector<Cell_id> Multi_parameter_filtered_complex::colex_order() const {
  if (grades_->encoding == Grade_encoding::Physical && storage_kind() == Lifetime_storage::DegreeRips)
    return materialize_corners().colex_order();
  std::vector<Cell_id> permutation(num_cells());
  std::iota(permutation.begin(), permutation.end(), 0);
  auto compare = [&](auto value_at, auto less) {
    std::stable_sort(permutation.begin(), permutation.end(), [&](Cell_id a, Cell_id b) {
      if (topology_->dimensions[a] != topology_->dimensions[b])
        return topology_->dimensions[a] < topology_->dimensions[b];
      auto [af, al] = corner_range(a);
      auto [bf, bl] = corner_range(b);
      // Compare lifetime rows colexicographically, then corner count.
      for (auto ac = af, bc = bf; ac < al && bc < bl; ++ac, ++bc)
        for (std::size_t p = num_parameters(); p-- > 0;) {
          auto av = value_at(ac, p), bv = value_at(bc, p);
          if (less(av, bv)) return true;
          if (less(bv, av)) return false;
        }
      return al - af < bl - bf;
    });
  };
  if (grades_->encoding == Grade_encoding::Indexed)
    compare([&](auto row, auto p) { return grade(row, p); }, detail::packed_storage::code_less);
  else
    std::visit(
        [&](const auto& values) {
          compare([&](auto row, auto p) { return values[row * num_parameters() + p]; },
                  [](auto a, auto b) { return a < b; });
        },
        grades_->physical_values);
  return permutation;
}
inline Chain_edit_result Multi_parameter_filtered_complex::colex() const { return permute(colex_order()); }
inline Chain_edit_result Multi_parameter_filtered_complex::prune(Chain_dimension dimension) const {
  std::vector<Cell_id> retained;
  if (is_ordered_by_dimension()) {
    for (std::size_t cell = 0; cell < num_cells(); ++cell)
      if (topology_->dimensions[cell] <= dimension) retained.push_back(static_cast<Cell_id>(cell));
  } else {
    for (auto old : colex_order())
      if (topology_->dimensions[old] <= dimension) retained.push_back(old);
  }
  return permute(retained);
}
inline bool operator==(const Multi_parameter_filtered_complex& a, const Multi_parameter_filtered_complex& b) {
  const auto& x = a.topology();
  const auto& y = b.topology();
  if (x.boundary_offsets != y.boundary_offsets || x.boundary_indices != y.boundary_indices ||
      x.dimensions != y.dimensions)
    return false;
  const auto& g = a.grades();
  const auto& h = b.grades();
  if (g.scalar != h.scalar || g.encoding != h.encoding || g.storage != h.storage ||
      g.num_parameters != h.num_parameters || g.cell_corner_offsets != h.cell_corner_offsets ||
      g.axis_lengths != h.axis_lengths)
    return false;
  if (g.encoding == Grade_encoding::Physical)
    return g.physical_values == h.physical_values &&
           (g.storage != Lifetime_storage::DegreeRips || (g.physical_second_starts == h.physical_second_starts &&
                                                          g.physical_second_steps == h.physical_second_steps));
  if (g.storage == Lifetime_storage::DegreeRips)
    return g.degree_first_indices == h.degree_first_indices && g.degree_second_starts == h.degree_second_starts &&
           g.degree_second_steps == h.degree_second_steps;
  return g.grade_indices == h.grade_indices;
}

}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_PACKED_COMPLEX_IMPL_H_

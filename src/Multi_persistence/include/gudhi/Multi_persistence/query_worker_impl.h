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
 * @file query_worker_impl.h
 * @author David Loiseaux
 * @brief Owner of the native slice query worker and of the slicer facade, see gudhi/Thread_safe_slicer.h and
 * gudhi/Slicer.h. Included by gudhi/Slicer.h in the header-only profile and by the runtime owner in the compiled
 * profile. Of the persistence backends, only the default factory of `Slicer(complex)` is compiled here.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_QUERY_WORKER_IMPL_H_
#define GUDHI_MULTI_PERSISTENCE_QUERY_WORKER_IMPL_H_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>

#include <gudhi/Slicer.h>
#include <gudhi/Multi_persistence/Persistence_backend_matrix.h>

namespace Gudhi::multi_persistence {
namespace detail::query_worker {
// Query identifiers. Header-only: unique within one linked image. Compiled: owned by the runtime owner.
GUDHI_MULTI_PERSISTENCE_INLINE std::uint64_t next_query_id() {
  static std::atomic<std::uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}
GUDHI_MULTI_PERSISTENCE_INLINE std::unique_ptr<Persistence_backend> construct_backend(Backend_factory factory,
                                                                                      const Backend_options& options) {
  if (!factory) throw std::invalid_argument("Persistence backend factory must not be null.");
  auto backend = factory(options);
  if (!backend) throw std::logic_error("Persistence backend factory returned no algorithm.");
  return backend;
}
GUDHI_MULTI_PERSISTENCE_INLINE bool legacy_ignore_infinite(const Backend_options& options, bool requested) {
  return requested &&
         !(options.kind == Backend_kind::Graph || (options.kind == Backend_kind::Matrix && options.vineyard));
}
GUDHI_MULTI_PERSISTENCE_INLINE const Multi_parameter_filtered_complex& empty_complex() {
  static const Multi_parameter_filtered_complex empty;
  return empty;
}
}  // namespace detail::query_worker

GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Thread_safe_slicer(Complex complex)
    : Thread_safe_slicer(std::move(complex), Backend_options{},
                         make_matrix_persistence_backend<Column_policy::UnorderedSet, Matrix_form::RU>) {}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Thread_safe_slicer(Complex complex, Backend_options options,
                                                                      Backend_factory factory)
    : complex_(std::move(complex)),
      options_(options),
      factory_(factory),
      slice_(complex_.num_cells()),
      persistence_(detail::query_worker::construct_backend(factory_, options_)) {}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Thread_safe_slicer(Complex complex, const std::vector<double>& slice,
                                                                      Backend_options options, Backend_factory factory)
    : complex_(std::move(complex)),
      options_(options),
      factory_(factory),
      slice_(slice),
      persistence_(detail::query_worker::construct_backend(factory_, options_)) {}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Thread_safe_slicer(const Slicer& source)
    : Thread_safe_slicer(source.default_worker()) {}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Thread_safe_slicer(const Thread_safe_slicer& other)
    : complex_(other.complex_),
      options_(other.options_),
      factory_(other.factory_),
      slice_(other.slice_),
      active_basis_(other.active_basis_),
      persistence_(other.persistence_ ? other.persistence_->clone() : nullptr),
      query_id_(other.query_id_) {}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Thread_safe_slicer(Thread_safe_slicer&& other) noexcept
    : complex_(other.complex_),
      options_(other.options_),
      factory_(other.factory_),
      slice_(std::move(other.slice_)),
      active_basis_(std::move(other.active_basis_)),
      persistence_(std::move(other.persistence_)),
      query_id_(std::exchange(other.query_id_, 0)) {
  other.complex_ = detail::query_worker::empty_complex();
  other.slice_.clear();
  other.active_basis_.clear();
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::~Thread_safe_slicer() = default;
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::swap(Thread_safe_slicer& other) noexcept {
  using std::swap;
  swap(complex_, other.complex_);
  swap(options_, other.options_);
  swap(factory_, other.factory_);
  slice_.swap(other.slice_);
  active_basis_.swap(other.active_basis_);
  persistence_.swap(other.persistence_);
  swap(query_id_, other.query_id_);
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer& Thread_safe_slicer::operator=(const Thread_safe_slicer& other) {
  if (this != &other) {
    Thread_safe_slicer replacement(other);
    swap(replacement);
  }
  return *this;
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer& Thread_safe_slicer::operator=(Thread_safe_slicer&& other) noexcept {
  if (this != &other) {
    Thread_safe_slicer replacement(std::move(other));
    swap(replacement);
  }
  return *this;
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer Thread_safe_slicer::clone() const {
  return Thread_safe_slicer(*this);
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer Thread_safe_slicer::fresh() const {
  return Thread_safe_slicer(complex_, slice_, options_, factory_);
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Dimension Thread_safe_slicer::get_dimension(Index cell) const {
  const auto dimensions = get_dimensions();
  if (cell >= dimensions.size()) throw std::out_of_range("Cell ID is outside the stored basis.");
  return dimensions[cell];
}
GUDHI_MULTI_PERSISTENCE_INLINE const Persistence_backend& Thread_safe_slicer::get_persistence_algorithm() const {
  if (!persistence_) throw std::logic_error("Query worker has been moved from.");
  return *persistence_;
}
GUDHI_MULTI_PERSISTENCE_INLINE const std::vector<Cell_id>& Thread_safe_slicer::get_current_order() const {
  if (!persistence_) {
    static const std::vector<Cell_id> empty;
    return empty;
  }
  return get_persistence_algorithm().current_order();
}
GUDHI_MULTI_PERSISTENCE_INLINE bool Thread_safe_slicer::persistence_computation_is_initialized() const noexcept {
  return persistence_ && persistence_->initialized();
}
GUDHI_MULTI_PERSISTENCE_INLINE std::string Thread_safe_slicer::backend() const {
  switch (options_.kind) {
    case Backend_kind::Matrix:
      return "matrix";
    case Backend_kind::Cohomology:
      return "cohomology";
    case Backend_kind::Graph:
      return "graph";
  }
  throw std::logic_error("Unknown persistence backend kind.");
}
GUDHI_MULTI_PERSISTENCE_INLINE Box<double> Thread_safe_slicer::get_bounding_box() const {
  if (!get_number_of_parameters() || !get_number_of_cycle_generators()) return {};
  std::vector<double> lower(get_number_of_parameters()), upper(get_number_of_parameters());
  bounding_box(complex_, lower, upper);
  return {std::move(lower), std::move(upper)};
}
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::set_slice(std::span<const double> values) {
  if (values.size() != slice_.size()) throw std::invalid_argument("Slice size must equal the stored cell count.");
  std::copy(values.begin(), values.end(), slice_.begin());
}
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::push_to(std::span<const double> base,
                                                                std::span<const double> direction) {
  project_to_line(complex_, base, direction, slice_);
}
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::require_initialized() const {
  if (!persistence_computation_is_initialized())
    throw std::logic_error("Persistence must be initialized before this operation.");
}
GUDHI_MULTI_PERSISTENCE_INLINE bool Thread_safe_slicer::same_active_basis(bool ignore_infinite) const {
  if (!persistence_computation_is_initialized() || active_basis_.size() != slice_.size()) return false;
  for (std::size_t cell = 0; cell < slice_.size(); ++cell) {
    const bool active = !complex_.has_empty_lifetime(static_cast<Cell_id>(cell)) &&
                        (!ignore_infinite || slice_[cell] != std::numeric_limits<double>::infinity());
    if (active != static_cast<bool>(active_basis_[cell])) return false;
  }
  return true;
}
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::record_active_basis() {
  // Only vineyard lifecycles compare active bases; order validation and query IDs are mode-independent.
  if (options_.vineyard) active_basis_.assign(slice_.size(), 0);
  for (Cell_id cell : persistence_->current_order()) {
    if (cell >= slice_.size()) throw std::logic_error("Backend returned a cell outside its snapshot.");
    if (options_.vineyard) active_basis_[cell] = 1;
  }
  query_id_ = detail::query_worker::next_query_id();
}
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::initialize_persistence_computation(bool ignore_infinite) {
  auto replacement = detail::query_worker::construct_backend(factory_, options_);
  replacement->initialize(complex_.topology_view(), slice_, ignore_infinite, complex_.present_cells());
  persistence_ = std::move(replacement);
  record_active_basis();
}
GUDHI_MULTI_PERSISTENCE_INLINE void Thread_safe_slicer::update_persistence_computation(bool ignore_infinite) {
  require_initialized();
  if (options_.vineyard &&
      !same_active_basis(detail::query_worker::legacy_ignore_infinite(options_, ignore_infinite))) {
    // This is an explicit activity transition on the same provider, not fallback.
    initialize_persistence_computation(ignore_infinite);
    return;
  }
  persistence_->update(slice_, ignore_infinite, complex_.present_cells());
  record_active_basis();
}
GUDHI_MULTI_PERSISTENCE_INLINE Persistence_pairs Thread_safe_slicer::reduce(std::span<const Cell_id> order,
                                                                            std::span<const Slice_rank> groups) {
  if (order.size() != groups.size()) throw std::invalid_argument("Equality groups must match the active order.");
  bool same_basis =
      options_.vineyard && persistence_computation_is_initialized() && order.size() == get_current_order().size();
  for (Cell_id cell : order) {
    if (cell >= slice_.size()) throw std::out_of_range("Prepared cell ID is outside the stored basis.");
    if (complex_.has_empty_lifetime(cell)) throw std::invalid_argument("An empty lifetime cannot be active.");
    if (same_basis && (active_basis_.size() != slice_.size() || !active_basis_[cell])) same_basis = false;
  }
  if (!persistence_ || (options_.vineyard && !same_basis)) {
    auto replacement = detail::query_worker::construct_backend(factory_, options_);
    replacement->reduce(complex_.topology_view(), {order, groups});
    persistence_ = std::move(replacement);
  } else {
    persistence_->reduce(complex_.topology_view(), {order, groups});
  }
  std::fill(slice_.begin(), slice_.end(), std::numeric_limits<double>::infinity());
  for (std::size_t rank = 0; rank < order.size(); ++rank) slice_[order[rank]] = groups[rank];
  record_active_basis();
  return pairs();
}
GUDHI_MULTI_PERSISTENCE_INLINE Persistence_pairs Thread_safe_slicer::reduce_values(std::span<const double> arrivals) {
  set_slice(arrivals);
  for (std::size_t cell = 0; cell < slice_.size(); ++cell)
    if (slice_[cell] != std::numeric_limits<double>::infinity() &&
        complex_.has_empty_lifetime(static_cast<Cell_id>(cell)))
      throw std::invalid_argument("An empty lifetime cannot be active.");
  if (!persistence_ || (options_.vineyard && !same_active_basis(true))) {
    auto replacement = detail::query_worker::construct_backend(factory_, options_);
    replacement->reduce_values(complex_.topology_view(), slice_);
    persistence_ = std::move(replacement);
  } else {
    persistence_->reduce_values(complex_.topology_view(), slice_);
  }
  record_active_basis();
  return pairs();
}
GUDHI_MULTI_PERSISTENCE_INLINE const std::vector<Endpoint_pair>& Thread_safe_slicer::endpoint_pairs() {
  require_initialized();
  return persistence_->pairs();
}
GUDHI_MULTI_PERSISTENCE_INLINE Persistence_pairs Thread_safe_slicer::pairs() {
  const auto& endpoints = endpoint_pairs();
  Persistence_pairs output;
  output.query_id = query_id_;
  output.birth_cell_ids.reserve(endpoints.size());
  output.death_cell_ids.reserve(endpoints.size());
  output.essential_death_mask.reserve(endpoints.size());
  output.homological_degrees.reserve(endpoints.size());
  output.bar_ids.reserve(endpoints.size());
  for (const auto& pair : endpoints) {
    if (pair.birth >= slice_.size() || (!pair.essential && pair.death >= slice_.size()))
      throw std::logic_error("Backend returned an endpoint outside its snapshot.");
    output.birth_cell_ids.push_back(pair.birth);
    output.death_cell_ids.push_back(pair.essential ? 0 : pair.death);
    output.essential_death_mask.push_back(pair.essential);
    output.homological_degrees.push_back(pair.dimension);
    output.bar_ids.push_back(pair.bar_id);
  }
  return output;
}
GUDHI_MULTI_PERSISTENCE_INLINE std::vector<Thread_safe_slicer::Cycle> Thread_safe_slicer::representative_cycles(
    bool update, std::optional<Dimension> degree) {
  require_initialized();
  return persistence_->representative_cycles(update, degree);
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Cycle Thread_safe_slicer::representative_cycle(std::uint64_t bar_id,
                                                                                                  bool update) {
  require_initialized();
  return persistence_->representative_cycle(bar_id, update);
}
GUDHI_MULTI_PERSISTENCE_INLINE std::vector<std::vector<Thread_safe_slicer::Cycle>>
Thread_safe_slicer::get_representative_cycles(bool update) {
  auto cycles = representative_cycles(update);
  const auto& endpoints = endpoint_pairs();
  if (cycles.size() != endpoints.size()) throw std::logic_error("Representative cycles do not match barcode slots.");
  const auto degree = get_max_dimension();
  std::vector<std::vector<Cycle>> output(degree < 0 ? 0 : static_cast<std::size_t>(degree) + 1);
  for (std::size_t slot = 0; slot < endpoints.size(); ++slot) {
    if (endpoints[slot].dimension < 0)
      throw std::invalid_argument("Dimension-grouped cycles require nonnegative degrees.");
    output[endpoints[slot].dimension].push_back(std::move(cycles[slot]));
  }
  return output;
}
GUDHI_MULTI_PERSISTENCE_INLINE std::vector<Thread_safe_slicer::Cycle>
Thread_safe_slicer::get_representative_cycles_in_dim(Dimension degree, bool update) {
  return representative_cycles(update, degree);
}
GUDHI_MULTI_PERSISTENCE_INLINE Thread_safe_slicer::Cycle Thread_safe_slicer::get_most_persistent_cycle(Dimension degree,
                                                                                                       bool update) {
  require_initialized();
  if (!persistence_->has_representatives())
    throw std::logic_error("This persistence backend does not provide representative cycles.");
  const Endpoint_pair* best = nullptr;
  double length = 0;
  for (const auto& pair : endpoint_pairs()) {
    if (pair.dimension != degree) continue;
    if (pair.essential) {
      if (!best || !best->essential || pair.birth < best->birth) best = &pair;
    } else if (!best || !best->essential) {
      const double candidate = std::abs(slice_[pair.death] - slice_[pair.birth]);
      if (candidate > length) {
        best = &pair;
        length = candidate;
      }
    }
  }
  return best ? representative_cycle(best->bar_id, update) : Cycle{};
}
GUDHI_MULTI_PERSISTENCE_INLINE std::vector<Thread_safe_slicer::Cycle> Thread_safe_slicer::get_n_most_persistent_cycles(
    Dimension degree, Index count, bool update) {
  require_initialized();
  if (!persistence_->has_representatives())
    throw std::logic_error("This persistence backend does not provide representative cycles.");
  if (!count) return {};
  if (count == 1) {
    auto cycle = get_most_persistent_cycle(degree, update);
    if (cycle.empty()) return {};
    return {std::move(cycle)};
  }
  const auto& endpoints = endpoint_pairs();
  std::vector<std::size_t> slots;
  slots.reserve(endpoints.size());
  for (std::size_t slot = 0; slot < endpoints.size(); ++slot)
    if (endpoints[slot].dimension == degree) slots.push_back(slot);
  const std::size_t selected = std::min<std::size_t>(count, slots.size());
  auto compare = [&](std::size_t a, std::size_t b) {
    const auto& left = endpoints[a];
    const auto& right = endpoints[b];
    if (left.essential != right.essential) return left.essential;
    if (left.essential) return left.birth < right.birth;
    const double left_length = std::abs(slice_[left.death] - slice_[left.birth]);
    const double right_length = std::abs(slice_[right.death] - slice_[right.birth]);
    if (left_length != right_length) return left_length > right_length;
    return a < b;
  };
  std::partial_sort(slots.begin(), slots.begin() + selected, slots.end(), compare);
  std::vector<Cycle> output;
  output.reserve(selected);
  for (std::size_t i = 0; i < selected; ++i) output.push_back(representative_cycle(endpoints[slots[i]].bar_id, update));
  return output;
}

GUDHI_MULTI_PERSISTENCE_INLINE Slicer::Slicer(Complex complex) : worker_(std::move(complex)) {}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer::Slicer(Complex complex, Backend_options options, Backend_factory factory)
    : worker_(std::move(complex), options, factory) {}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer::Slicer(const Slicer& other) : worker_(other.worker_.fresh()) {}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer::Slicer(Slicer&& other) noexcept = default;
GUDHI_MULTI_PERSISTENCE_INLINE Slicer::~Slicer() = default;
GUDHI_MULTI_PERSISTENCE_INLINE void Slicer::swap(Slicer& other) noexcept { worker_.swap(other.worker_); }
GUDHI_MULTI_PERSISTENCE_INLINE Slicer& Slicer::operator=(const Slicer& other) {
  if (this != &other) {
    Slicer replacement(other);
    swap(replacement);
  }
  return *this;
}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer& Slicer::operator=(Slicer&& other) noexcept {
  if (this != &other) {
    Slicer replacement(std::move(other));
    swap(replacement);
  }
  return *this;
}
GUDHI_MULTI_PERSISTENCE_INLINE void Slicer::replace_complex(Complex replacement) {
  Thread_safe_slicer worker(std::move(replacement), backend_options(), backend_factory());
  worker_.swap(worker);
}
GUDHI_MULTI_PERSISTENCE_INLINE Chain_edit_result Slicer::prune_above_dimension(Dimension max_dimension) {
  auto edit = get_filtered_complex().prune(max_dimension);
  replace_complex(edit.complex);
  return edit;
}
GUDHI_MULTI_PERSISTENCE_INLINE void Slicer::coarsen_on_grid(const std::vector<std::vector<double>>& grid,
                                                            bool coordinate) {
  replace_complex(get_filtered_complex().coarsen(grid, coordinate));
}
GUDHI_MULTI_PERSISTENCE_INLINE void Slicer::coarsen_on_grid(std::span<const Numeric_axis_view> grid, bool coordinate) {
  replace_complex(get_filtered_complex().coarsen(grid, coordinate));
}
GUDHI_MULTI_PERSISTENCE_INLINE void Slicer::make_filtration_non_decreasing() {
  replace_complex(get_filtered_complex().nondecreasing());
}
GUDHI_MULTI_PERSISTENCE_INLINE void Slicer::normalize_filtration_values(const Box<double>& box) {
  const std::size_t parameters = get_number_of_parameters();
  if (!parameters || !get_number_of_cycle_generators()) return;
  Box<double> bounds = box;
  if (bounds.is_trivial()) {
    bounds = get_bounding_box();
    for (std::size_t parameter = 0; parameter < parameters; ++parameter) {
      if (bounds.get_lower_corner()[parameter] == std::numeric_limits<double>::infinity()) {
        bounds.get_lower_corner()[parameter] = 0;
        bounds.get_upper_corner()[parameter] = 1;
      }
    }
  }
  if (bounds.get_number_of_coordinates() != parameters)
    throw std::invalid_argument("Normalization box must match the grade parameter count.");
  std::vector<double> scale(parameters);
  for (std::size_t parameter = 0; parameter < parameters; ++parameter) {
    const double lower = bounds.get_lower_corner()[parameter], upper = bounds.get_upper_corner()[parameter];
    scale[parameter] = upper > lower ? upper - lower : 1;
  }
  replace_complex(get_filtered_complex().normalize(bounds.get_lower_corner(), scale));
}
GUDHI_MULTI_PERSISTENCE_INLINE std::ostream& operator<<(std::ostream& stream, const Slicer& source) {
  return stream << "Slicer(cells=" << source.get_number_of_cycle_generators()
                << ", parameters=" << source.get_number_of_parameters()
                << ", initialized=" << source.persistence_computation_is_initialized() << ')';
}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer build_permuted_slicer(const Slicer& source, const std::vector<Cell_id>& order) {
  return Slicer(source.get_filtered_complex().permute(order).complex, source.backend_options(),
                source.backend_factory());
}
GUDHI_MULTI_PERSISTENCE_INLINE std::pair<Slicer, std::vector<Cell_id>> build_permuted_slicer(const Slicer& source) {
  auto result = source.get_filtered_complex().colex();
  return {Slicer(std::move(result.complex), source.backend_options(), source.backend_factory()),
          std::move(result.new_to_old)};
}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer build_slicer_coarsen_on_grid(const Slicer& source,
                                                                   const std::vector<std::vector<double>>& grid) {
  return Slicer(source.get_filtered_complex().coarsen(grid), source.backend_options(), source.backend_factory());
}
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_QUERY_WORKER_IMPL_H_

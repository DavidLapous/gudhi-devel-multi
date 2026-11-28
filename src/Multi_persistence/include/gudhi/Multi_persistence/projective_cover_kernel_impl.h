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
 * @file projective_cover_kernel_impl.h
 * @author David Loiseaux
 * @brief Owner of the projective-cover kernel, see gudhi/Projective_cover_kernel.h. Included by that header in the
 * header-only profile and by the runtime owner in the compiled profile.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_PROJECTIVE_COVER_KERNEL_IMPL_H_
#define GUDHI_MULTI_PERSISTENCE_PROJECTIVE_COVER_KERNEL_IMPL_H_

#include <exception>  // before Multi_parameter_filtration_value.h, whose Boost safe_numerics needs std::terminate
#include <memory>
#include <set>
#include <stdexcept>
#include <variant>

#include <gudhi/Projective_cover_kernel.h>
#include <gudhi/Slicer.h>
#include <gudhi/Multi_persistence/filtration_value_conversions.h>
#include <gudhi/Multi_parameter_filtration_value.h>
#include <gudhi/Multi_filtration/Flat_array_filtration.h>
#include <gudhi/Matrix.h>

namespace Gudhi::multi_persistence {
namespace detail::projective_cover {
// Matrix policy dispatch is independent of grade scalar dispatch: there is no
// Numeric_kernel<Scalar,Column> product in the compiled helper.
class Kernel_matrix {
  struct Storage {
    virtual ~Storage() = default;
    virtual void insert(std::span<const Cell_id>) = 0;
    virtual void add(Cell_id, Cell_id) = 0;
    virtual std::int64_t pivot(Cell_id) = 0;
    virtual std::vector<Cell_id> column(Cell_id) = 0;
  };
  template <persistence_matrix::Column_types Column>
  struct Storage_impl : Storage {
    struct Options : persistence_matrix::Default_options<Column, true> {
      using Index = Cell_id;
      using Dimension = Chain_dimension;
    };
    persistence_matrix::Matrix<Options> matrix;
    explicit Storage_impl(std::size_t size) : matrix(size) {}
    void insert(std::span<const Cell_id> values) override { matrix.insert_boundary(values); }
    void add(Cell_id source, Cell_id target) override { matrix.add_to(source, target); }
    std::int64_t pivot(Cell_id cell) override {
      auto &column = matrix.get_column(cell);
      if constexpr (Column == persistence_matrix::Column_types::NAIVE_VECTOR ||
                    Column == persistence_matrix::Column_types::SMALL_VECTOR ||
                    Column == persistence_matrix::Column_types::LIST ||
                    Column == persistence_matrix::Column_types::SET ||
                    Column == persistence_matrix::Column_types::INTRUSIVE_LIST ||
                    Column == persistence_matrix::Column_types::INTRUSIVE_SET) {
        return column.size() ? static_cast<std::int64_t>(column.rbegin()->get_row_index()) : -1;
      } else {
        std::int64_t result = -1;
        for (const auto &entry : column.get_non_zero_content_range())
          result = std::max(result, static_cast<std::int64_t>(entry.get_row_index()));
        return result;
      }
    }
    std::vector<Cell_id> column(Cell_id cell) override {
      auto &source = matrix.get_column(cell);
      const auto &values = source.get_non_zero_content_range();
      std::vector<Cell_id> result;
      result.reserve(source.size());
      for (const auto &entry : values) result.push_back(entry.get_row_index());
      std::sort(result.begin(), result.end());
      return result;
    }
  };
  std::unique_ptr<Storage> storage_;

 public:
  Kernel_matrix(std::size_t size, persistence_matrix::Column_types column) {
    using C = persistence_matrix::Column_types;
    switch (column) {
      case C::LIST:
        storage_ = std::make_unique<Storage_impl<C::LIST>>(size);
        break;
      case C::SET:
        storage_ = std::make_unique<Storage_impl<C::SET>>(size);
        break;
      case C::HEAP:
        storage_ = std::make_unique<Storage_impl<C::HEAP>>(size);
        break;
      case C::VECTOR:
        storage_ = std::make_unique<Storage_impl<C::VECTOR>>(size);
        break;
      case C::NAIVE_VECTOR:
        storage_ = std::make_unique<Storage_impl<C::NAIVE_VECTOR>>(size);
        break;
      case C::SMALL_VECTOR:
        storage_ = std::make_unique<Storage_impl<C::SMALL_VECTOR>>(size);
        break;
      case C::UNORDERED_SET:
        storage_ = std::make_unique<Storage_impl<C::UNORDERED_SET>>(size);
        break;
      case C::INTRUSIVE_LIST:
        storage_ = std::make_unique<Storage_impl<C::INTRUSIVE_LIST>>(size);
        break;
      case C::INTRUSIVE_SET:
        storage_ = std::make_unique<Storage_impl<C::INTRUSIVE_SET>>(size);
        break;
      default:
        throw std::invalid_argument("Invalid projective-cover column policy.");
    }
  }
  void insert_boundary(std::span<const Cell_id> values) { storage_->insert(values); }
  void insert_boundary(std::initializer_list<Cell_id> values) {
    storage_->insert(std::span<const Cell_id>(values.begin(), values.size()));
  }
  void add_to(Cell_id source, Cell_id target) { storage_->add(source, target); }
  std::int64_t pivot(Cell_id cell) { return storage_->pivot(cell); }
  std::vector<Cell_id> get_column(Cell_id cell) { return storage_->column(cell); }
};
template <class Scalar>
using Numeric_filtration =
    multi_filtration::Multi_parameter_filtration_value<multi_filtration::Flat_array_filtration<Scalar>>;
template <class Scalar>
class Numeric_kernel {
 private:
  using Complex = Multi_parameter_filtered_complex;
  using Numeric_value = Numeric_filtration<Scalar>;
  using Matrix = Kernel_matrix;

 public:
  using Index = typename Complex::Index;         /**< Index type. */
  using Dimension = typename Complex::Dimension; /**< Dimension type. */
  using Numeric_value_container = std::vector<Numeric_value>;
  using Boundary_container = std::vector<std::vector<Cell_id>>; /**< Boundary container type. */
  using Dimension_container = std::vector<Chain_dimension>;     /**< Dimension container type. */

  // TODO: this only works for 2 parameter modules. Optimize w.r.t. this.
  /**
   * @brief Constructor.
   *
   * @param complex Complex containing the boundaries, dimensions and 2-parameter filtration values necessary,
   * ordered by dimension and then co-lexicographically with respect to the filtration values.
   * @param dim Dimension for which to compute the kernel.
   */
  Numeric_kernel(const Complex &complex, Dimension dim, persistence_matrix::Column_types column)
      : input_values_(physical_filtration_values<Numeric_value>(complex)) {
    using namespace Gudhi::multi_filtration;

    if (complex.get_number_of_parameters() != 2) throw std::invalid_argument("Only available for 2-parameter modules.");
    if (!complex.is_ordered_by_dimension()) throw std::invalid_argument("Complex has to be ordered by dimension.");
    if (dim == std::numeric_limits<Dimension>::max() ||
        complex.num_cells() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("Projective-cover query exceeds its signed pivot-index range.");

    const auto boundaries = complex.topology_view();
    const auto &filtValues = input_values_;
    const auto &dimensions = complex.get_dimensions();

    for (Index i = 0; i < complex.num_cells(); ++i) {
      if (input_values_[i].num_generators() != 1) throw std::invalid_argument("Only available for 1-critical modules.");
      if (i && dimensions[i] == dimensions[i - 1] &&
          !is_less_or_equal_than_lexicographically<true>(input_values_[i - 1], input_values_[i]))
        throw std::invalid_argument("Cells with same dimension have to be ordered co-lexicographically.");
    }

    Index startDim1, startDim2, end;
    _get_complex_indices(complex, dim, startDim1, startDim2, end);

    Index nberDim = startDim2 - startDim1;
    Index nberDim1 = end - startDim2;
    Index nberGen = nberDim + nberDim1;
    Index shift = startDim1;
    shift_ = shift;

    Matrix M(nberGen, column);
    Matrix N(nberGen, column);  // slave
    std::vector<bool> isReduced(nberGen);
    // TODO : pivot caches are small : maybe use a flat container instead ?
    std::vector<std::set<int>> pivotCache(nberGen);  // this[pivot] = cols of given pivot

    auto get_pivot = [&M, shift](Index i) { return _get_pivot(M, i, shift); };

    _initialize_matrices(startDim1, end, boundaries, M, N);
    _initialize_containers(nberDim, nberGen, shift, filtValues, dimensions, get_pivot, pivotCache, isReduced);
    SmallQueue lexicoIt = _initialize_lex_queue(nberDim, nberGen, shift, filtValues, pivotCache, get_pivot);

    while (!lexicoIt.empty()) {
      Numeric_value gridValue = lexicoIt.pop();
      for (int i : lexicoIt.get_current_cols()) {
        while (_reduce_column(complex, i, isReduced, pivotCache, M, N, gridValue, get_pivot));
        _update_after_new_pivot(i, lexicoIt, pivotCache, filtValues, gridValue, get_pivot, shift);
      }
    }
  }

  /**
   * @brief Returns the kernel generators. (? TODO)
   */
  Boundary_container build_generators() {
    Index start = 0;
    while (start < dimensions_.size() && dimensions_[start] == dimensions_[0]) ++start;
    return Boundary_container(boundaries_.begin() + start, boundaries_.end());
  }

  /**
   * @brief Returns a complex representing the projective cover kernel.
   */
  Complex create_complex() { return complex_from_filtration_values(boundaries_, dimensions_, filtrationValues_); }

 private:
  /**
   * @brief Lexicographically ordered queue. Each filtration value is represented once and contains the list of indices
   * of the columns with this filtration value.
   */
  struct SmallQueue {
    SmallQueue() = default;

    struct MFWrapper {
      MFWrapper(const Numeric_value &g) : g(g) {};

      MFWrapper(const Numeric_value &g, int col) : g(g) { someCols.insert(col); }

      MFWrapper(const Numeric_value &g, std::initializer_list<int> cols) : g(g), someCols(cols.begin(), cols.end()) {}

      void insert(int col) const { someCols.insert(col); }

      bool operator<(const MFWrapper &other) const { return is_strict_less_than_lexicographically(g, other.g); }

     public:
      Numeric_value g;
      mutable std::set<int> someCols;
    };

    void insert(const Numeric_value &g, int col) {
      auto it = queue.find(g);
      if (it != queue.end()) {
        it->insert(col);
      } else {
        queue.emplace(g, col);
      }
    };

    void insert(const Numeric_value &g, const std::initializer_list<int> &cols) {
      auto it = queue.find(g);
      if (it != queue.end()) {
        for (int c : cols) it->insert(c);
      } else {
        queue.emplace(g, cols);
      }
    };

    [[nodiscard]] bool empty() const { return queue.empty(); }

    Numeric_value pop() {
      if (queue.empty()) throw std::runtime_error("Queue is empty");

      auto out = std::move(*queue.begin());
      queue.erase(queue.begin());
      std::swap(lastCols, out.someCols);
      return out.g;
    }

    const auto &get_current_cols() const { return lastCols; }

   private:
    std::set<MFWrapper> queue;
    std::set<int> lastCols;
  };

  Numeric_value_container input_values_;
  Index shift_ = 0;
  Boundary_container boundaries_;  /** Boundary container. */
  Dimension_container dimensions_; /** Dimension container. */
  Numeric_value_container filtrationValues_;

  static void _get_complex_indices(const Complex &complex, Dimension dim, Index &startDim1, Index &startDim2,
                                   Index &end) {
    const auto &dims = complex.get_dimensions();
    startDim1 = 0;
    startDim2 = 0;
    end = 0;

    Index i = 0;
    auto size = complex.get_number_of_cycle_generators();
    for (; i < size && dims[i] < dim; ++i);
    if (i == size) throw std::invalid_argument("Given dimension has no generators.");
    startDim1 = i;
    for (; i < size && dims[i] == dim; ++i);
    if (i == size || dims[i] > dim + 1) throw std::invalid_argument("Given dimension has no generators.");
    startDim2 = i;
    for (; i < size && dims[i] == dim + 1; ++i);
    end = i;
  }

  static int _get_pivot(Matrix &M, Index i, Index shift) {
    const auto pivot = M.pivot(i);
    return pivot < 0 ? -1 : static_cast<int>(pivot - shift);
  }

  static void _initialize_matrices(Index start, Index end, Topology_view boundaries, Matrix &M, Matrix &N) {
    for (Index i = start; i < end; i++) {
      M.insert_boundary(boundaries.boundary(i));
      N.insert_boundary({i - start});
    }
  }

  template <typename F>
  static SmallQueue _initialize_lex_queue(Index nberDim, Index nberGen, Index shift,
                                          const Numeric_value_container &filtValues,
                                          const std::vector<std::set<int>> &pivotCache, F &&get_pivot) {
    SmallQueue lexicoIt;
    for (Index i = nberDim; i < nberGen; ++i) {
      int pivot = std::forward<F>(get_pivot)(i);
      if (pivot >= 0) {
        lexicoIt.insert(filtValues[i + shift], i);
        auto it = pivotCache[pivot].find(i);
        GUDHI_CHECK(it != pivotCache[pivot].end(), std::runtime_error("Column not registered in pivot cache."));
        it++;
        for (; it != pivotCache[pivot].end(); ++it) {
          int colIdx = *it;
          GUDHI_CHECK(static_cast<Index>(colIdx) > i, std::runtime_error("Column not registered in the right order."));
          auto prev = filtValues[colIdx + shift];
          prev.push_to_least_common_upper_bound(filtValues[i + shift]);
          lexicoIt.insert(std::move(prev), colIdx);
        }
      }
    }
    return lexicoIt;
  }

  template <typename F>
  static void _update_after_new_pivot(Index i, SmallQueue &lexicoIt, std::vector<std::set<int>> &pivotCache,
                                      const Numeric_value_container &filtValues, const Numeric_value &gridValue,
                                      F &&get_pivot, Index shift) {
    int pivot = std::forward<F>(get_pivot)(i);

    if (pivot < 0) return;

    auto [it, wasThere] = pivotCache[pivot].insert(i);
    it++;
    for (; it != pivotCache[pivot].end(); ++it) {
      int colIdx = *it;
      GUDHI_CHECK(static_cast<Index>(colIdx) > i,
                  std::runtime_error("(update) Column not registered in the right order."));
      auto prev = filtValues[colIdx + shift];
      if (!(prev >= filtValues[i + shift])) {
        prev.push_to_least_common_upper_bound(filtValues[i + shift]);
        if (is_strict_less_than_lexicographically(gridValue, prev)) {
          lexicoIt.insert(prev, colIdx);
        }
      }
    }
  }

  template <typename F>
  void _initialize_containers(Index nberDim, Index nberGen, Index shift, const Numeric_value_container &filtValues,
                              std::span<const Chain_dimension> dimensions, F &&get_pivot,
                              std::vector<std::set<int>> &pivotCache, std::vector<bool> &isReduced) {
    Index size = (nberGen - nberDim) * 2;
    boundaries_.reserve(size);
    filtrationValues_.reserve(size);
    dimensions_.reserve(size);

    for (Index i = nberDim; i < nberGen; ++i) {
      boundaries_.emplace_back();
      filtrationValues_.push_back(filtValues[i + shift]);
      dimensions_.push_back(dimensions[i + shift]);
      int pivot = std::forward<F>(get_pivot)(i);
      if (pivot < 0) {
        isReduced[i] = true;
      } else {
        auto &currentCache = pivotCache[pivot];
        currentCache.emplace_hint(currentCache.cend(), i);  // j is increasing
      }
    }
  }

  template <typename F>
  bool _reduce_column(const Complex &complex, Index i, std::vector<bool> &isReduced,
                      std::vector<std::set<int>> &pivotCache, Matrix &M, Matrix &N, const Numeric_value &gridValue,
                      F &&get_pivot) {
    int pivot = std::forward<F>(get_pivot)(i);
    if (pivot < 0) {
      if (!isReduced[i]) {
        auto column = N.get_column(i);
        boundaries_.push_back(std::move(column));
        filtrationValues_.emplace_back(gridValue);
        dimensions_.emplace_back(complex.get_dimensions()[i + shift_] + 1);
        isReduced[i] = true;
      }
      return false;
    }
    // WARN : we lazy update variables linked with col i...
    if (pivotCache[pivot].size() == 0) {
      return false;
    }
    const auto &filtValues = input_values_;
    for (Index k : pivotCache[pivot]) {
      if (k >= i) {  // cannot reduce more here. this is a (local) pivot.
        return false;
      }
      if (filtValues[k + shift_] <= gridValue) {
        M.add_to(k, i);
        N.add_to(k, i);
        pivotCache[pivot].erase(i);
        // WARN : we update the pivot cache after the update loop
        GUDHI_CHECK(std::forward<F>(get_pivot)(i) < pivot, std::runtime_error("Column addition failed."));
        return true;  // pivot has changed
      }
    }
    return false;  // for loop exhausted (i may not be there because of lazy)
  }
};

}  // namespace detail::projective_cover
GUDHI_MULTI_PERSISTENCE_INLINE Projective_cover_kernel::Projective_cover_kernel(
    const Multi_parameter_filtered_complex &source, Chain_dimension degree, persistence_matrix::Column_types column) {
  if (source.storage_kind() == Lifetime_storage::DegreeRips)
    throw std::invalid_argument("Projective cover requires explicit corners; call materialize_corners().");
  auto run = [&]<class Scalar>() {
    detail::projective_cover::Numeric_kernel<Scalar> kernel(source, degree, column);
    generators_ = kernel.build_generators();
    result_ = kernel.create_complex();
    if (source.grades().encoding == Grade_encoding::Indexed) {
      auto topology = result_.topology();
      auto grades = result_.grades();
      grades.scalar = Grade_scalar::Int32;
      grades.encoding = Grade_encoding::Indexed;
      grades.axis_lengths = source.grades().axis_lengths;
      std::visit(
          [&](const auto &values) {
            using Value = typename std::remove_cvref_t<decltype(values)>::value_type;
            grades.grade_indices.reserve(values.size());
            for (auto value : values) {
              if (value == multi_filtration::detail::MF_T_inf<Value>)
                grades.grade_indices.push_back(-2);
              else if (value == multi_filtration::detail::MF_T_m_inf<Value>)
                grades.grade_indices.push_back(-1);
              else
                grades.grade_indices.push_back(detail::convert_grade<Grade_index>(value));
            }
          },
          grades.physical_values);
      grades.physical_values = std::vector<Grade_index>{};
      grades.physical_second_starts = std::vector<Grade_index>{};
      grades.physical_second_steps = std::vector<Grade_index>{};
      result_ = Multi_parameter_filtered_complex::from_owned(std::move(topology), std::move(grades),
                                                             source.coefficient_field());
    }
  };
  switch (source.grades().scalar) {
    case Grade_scalar::Int32:
      run.template operator()<std::int32_t>();
      break;
    case Grade_scalar::Int64:
      run.template operator()<std::int64_t>();
      break;
    case Grade_scalar::Float32:
      run.template operator()<float>();
      break;
    case Grade_scalar::Float64:
      run.template operator()<double>();
      break;
    default:
      throw std::invalid_argument("Invalid projective-cover scalar type.");
  }
}
GUDHI_MULTI_PERSISTENCE_INLINE Slicer build_slicer_from_projective_cover_kernel(const Slicer &source,
                                                                                Chain_dimension degree) {
  const auto sorted = source.get_filtered_complex().colex().complex;
  return Slicer(Projective_cover_kernel(sorted, degree).create_complex(), source.backend_options(),
                source.backend_factory());
}
}  // namespace Gudhi::multi_persistence

#endif  // GUDHI_MULTI_PERSISTENCE_PROJECTIVE_COVER_KERNEL_IMPL_H_

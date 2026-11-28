/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Loiseaux, Hannah Schreiber
 *
 *    Copyright (C) 2023 Inria
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */

/**
 * @file slicer_serialization.h
 * @author David Loiseaux, Hannah Schreiber
 * @brief Owner of the raw-buffer serialization of packed complexes and slicers. Reexported by
 * gudhi/slicer_helpers.h. Deserializing a slicer keeps the backend options and factory of the destination.
 */

#ifndef GUDHI_MULTI_PERSISTENCE_SLICER_SERIALIZATION_H_
#define GUDHI_MULTI_PERSISTENCE_SLICER_SERIALIZATION_H_

#include <cstddef>
#include <span>

#include <gudhi/Slicer.h>
#include <gudhi/Multi_persistence/runtime_profile.h>

namespace Gudhi::multi_persistence {
char* serialize_value_to_char_buffer(const Multi_parameter_filtered_complex& source, char* start);
const char* deserialize_value_from_char_buffer(Multi_parameter_filtered_complex& destination, const char* start);
const char* deserialize_value_from_char_buffer(Multi_parameter_filtered_complex& destination,
                                               std::span<const char> bytes);
std::size_t get_serialization_size_of(const Multi_parameter_filtered_complex& source);
char* serialize_value_to_char_buffer(const Slicer& source, char* start);
const char* deserialize_value_from_char_buffer(Slicer& destination, const char* start);
const char* deserialize_value_from_char_buffer(Slicer& destination, std::span<const char> bytes);
std::size_t get_serialization_size_of(const Slicer& source);
}  // namespace Gudhi::multi_persistence

#if GUDHI_MULTI_PERSISTENCE_DEFINITIONS
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Gudhi::multi_persistence {
namespace detail::slicer_serialization {
// Raw-buffer interchange follows the existing caller-provided-capacity convention.
// Payloads are copied byte-for-byte: int64 ranks and integer infinity sentinels
// never pass through double; deserialization validates before publishing.
struct Buffer_writer {
  char* current;
  template <class T>
  void scalar(const T& value) {
    std::memcpy(current, &value, sizeof(T));
    current += sizeof(T);
  }
  template <class T>
  void vector(const std::vector<T>& values) {
    scalar(static_cast<std::uint64_t>(values.size()));
    if (!values.empty()) std::memcpy(current, values.data(), values.size() * sizeof(T));
    current += values.size() * sizeof(T);
  }
};
struct Buffer_reader {
  const char* current;
  const char* end = nullptr;
  bool bounded = false;
  void require(std::size_t count) const {
    if (bounded && count > static_cast<std::size_t>(end - current))
      throw std::invalid_argument("Truncated packed chain serialization payload.");
  }
  template <class T>
  T scalar() {
    require(sizeof(T));
    T value;
    std::memcpy(&value, current, sizeof(T));
    current += sizeof(T);
    return value;
  }
  template <class T>
  std::vector<T> vector() {
    const auto count = scalar<std::uint64_t>();
    std::vector<T> values;
    if (count > values.max_size()) throw std::overflow_error("Serialized vector exceeds native capacity.");
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("Serialized vector byte size overflows size_t.");
    require(static_cast<std::size_t>(count) * sizeof(T));
    values.resize(count);
    if (count) std::memcpy(values.data(), current, count * sizeof(T));
    current += count * sizeof(T);
    return values;
  }
};
struct Buffer_sizer {
  std::size_t size = 0;
  void add(std::size_t amount) {
    if (amount > std::numeric_limits<std::size_t>::max() - size)
      throw std::overflow_error("Serialized chain size overflows size_t.");
    size += amount;
  }
  template <class T>
  void scalar(const T&) {
    add(sizeof(T));
  }
  template <class T>
  void vector(const std::vector<T>& values) {
    add(sizeof(std::uint64_t));
    add(values.size() * sizeof(T));
  }
};
template <class Buffer>
void encode_complex(Buffer& buffer, const Multi_parameter_filtered_complex& source) {
  constexpr std::uint32_t version = 1;
  buffer.scalar(version);
  const auto& topology = source.topology();
  const auto& grades = source.grades();
  buffer.scalar(static_cast<std::int32_t>(source.coefficient_field()));
  buffer.vector(topology.boundary_offsets);
  buffer.vector(topology.boundary_indices);
  buffer.vector(topology.dimensions);
  buffer.scalar(static_cast<std::uint32_t>(grades.scalar));
  buffer.scalar(static_cast<std::uint32_t>(grades.encoding));
  buffer.scalar(static_cast<std::uint32_t>(grades.storage));
  buffer.scalar(static_cast<std::uint64_t>(grades.num_parameters));
  buffer.scalar(static_cast<std::uint64_t>(grades.cell_count));
  buffer.scalar(static_cast<std::uint8_t>(grades.is_kcritical));
  std::visit([&](const auto& values) { buffer.vector(values); }, grades.physical_values);
  std::visit([&](const auto& values) { buffer.vector(values); }, grades.physical_second_starts);
  std::visit([&](const auto& values) { buffer.vector(values); }, grades.physical_second_steps);
  buffer.vector(grades.grade_indices);
  buffer.vector(grades.cell_corner_offsets);
  buffer.vector(grades.axis_lengths);
  buffer.vector(grades.degree_first_indices);
  buffer.vector(grades.degree_second_starts);
  buffer.vector(grades.degree_second_steps);
}
GUDHI_MULTI_PERSISTENCE_INLINE Multi_parameter_filtered_complex decode_complex(Buffer_reader& buffer) {
  if (buffer.scalar<std::uint32_t>() != 1)
    throw std::invalid_argument("Unsupported packed chain serialization version.");
  const auto field = buffer.scalar<std::int32_t>();
  Packed_topology topology;
  topology.boundary_offsets = buffer.vector<Chain_offset>();
  topology.boundary_indices = buffer.vector<Cell_id>();
  topology.dimensions = buffer.vector<Chain_dimension>();
  Packed_grades grades;
  grades.scalar = static_cast<Grade_scalar>(buffer.scalar<std::uint32_t>());
  grades.encoding = static_cast<Grade_encoding>(buffer.scalar<std::uint32_t>());
  grades.storage = static_cast<Lifetime_storage>(buffer.scalar<std::uint32_t>());
  grades.num_parameters = buffer.scalar<std::uint64_t>();
  grades.cell_count = buffer.scalar<std::uint64_t>();
  grades.is_kcritical = buffer.scalar<std::uint8_t>();
  auto read_payloads = [&]<class Scalar>() {
    grades.physical_values = buffer.vector<Scalar>();
    grades.physical_second_starts = buffer.vector<Scalar>();
    grades.physical_second_steps = buffer.vector<Scalar>();
  };
  switch (grades.scalar) {
    case Grade_scalar::Int32:
      read_payloads.template operator()<std::int32_t>();
      break;
    case Grade_scalar::Int64:
      read_payloads.template operator()<std::int64_t>();
      break;
    case Grade_scalar::Float32:
      read_payloads.template operator()<float>();
      break;
    case Grade_scalar::Float64:
      read_payloads.template operator()<double>();
      break;
    default:
      throw std::invalid_argument("Invalid serialized scalar type.");
  }
  grades.grade_indices = buffer.vector<Grade_index>();
  grades.cell_corner_offsets = buffer.vector<Chain_offset>();
  grades.axis_lengths = buffer.vector<Chain_offset>();
  grades.degree_first_indices = buffer.vector<Grade_index>();
  grades.degree_second_starts = buffer.vector<Grade_index>();
  grades.degree_second_steps = buffer.vector<Grade_index>();
  return Multi_parameter_filtered_complex::from_owned(std::move(topology), std::move(grades), field);
}
}  // namespace detail::slicer_serialization
GUDHI_MULTI_PERSISTENCE_INLINE char* serialize_value_to_char_buffer(const Multi_parameter_filtered_complex& source,
                                                                    char* start) {
  detail::slicer_serialization::Buffer_writer buffer{start};
  detail::slicer_serialization::encode_complex(buffer, source);
  return buffer.current;
}
GUDHI_MULTI_PERSISTENCE_INLINE const char* deserialize_value_from_char_buffer(
    Multi_parameter_filtered_complex& destination, const char* start) {
  detail::slicer_serialization::Buffer_reader buffer{start};
  auto replacement = detail::slicer_serialization::decode_complex(buffer);
  destination = std::move(replacement);
  return buffer.current;
}
GUDHI_MULTI_PERSISTENCE_INLINE std::size_t get_serialization_size_of(const Multi_parameter_filtered_complex& source) {
  detail::slicer_serialization::Buffer_sizer buffer;
  detail::slicer_serialization::encode_complex(buffer, source);
  return buffer.size;
}
GUDHI_MULTI_PERSISTENCE_INLINE char* serialize_value_to_char_buffer(const Slicer& source, char* start) {
  detail::slicer_serialization::Buffer_writer buffer{start};
  detail::slicer_serialization::encode_complex(buffer, source.get_filtered_complex());
  buffer.vector(source.get_slice());
  return buffer.current;
}
GUDHI_MULTI_PERSISTENCE_INLINE const char* deserialize_value_from_char_buffer(Slicer& destination, const char* start) {
  detail::slicer_serialization::Buffer_reader buffer{start};
  auto complex = detail::slicer_serialization::decode_complex(buffer);
  auto slice = buffer.vector<double>();
  Slicer replacement(std::move(complex), destination.backend_options(), destination.backend_factory());
  replacement.set_slice(slice);
  destination = std::move(replacement);
  return buffer.current;
}
GUDHI_MULTI_PERSISTENCE_INLINE std::size_t get_serialization_size_of(const Slicer& source) {
  detail::slicer_serialization::Buffer_sizer buffer;
  detail::slicer_serialization::encode_complex(buffer, source.get_filtered_complex());
  buffer.vector(source.get_slice());
  return buffer.size;
}
GUDHI_MULTI_PERSISTENCE_INLINE const char* deserialize_value_from_char_buffer(
    Multi_parameter_filtered_complex& destination, std::span<const char> bytes) {
  if (bytes.empty()) throw std::invalid_argument("Empty packed chain serialization payload.");
  detail::slicer_serialization::Buffer_reader buffer{bytes.data(), bytes.data() + bytes.size(), true};
  auto replacement = detail::slicer_serialization::decode_complex(buffer);
  if (buffer.current != buffer.end) throw std::invalid_argument("Trailing packed chain serialization payload.");
  destination = std::move(replacement);
  return buffer.current;
}
GUDHI_MULTI_PERSISTENCE_INLINE const char* deserialize_value_from_char_buffer(Slicer& destination,
                                                                              std::span<const char> bytes) {
  if (bytes.empty()) throw std::invalid_argument("Empty slicer serialization payload.");
  detail::slicer_serialization::Buffer_reader buffer{bytes.data(), bytes.data() + bytes.size(), true};
  auto complex = detail::slicer_serialization::decode_complex(buffer);
  auto slice = buffer.vector<double>();
  if (buffer.current != buffer.end) throw std::invalid_argument("Trailing slicer serialization payload.");
  Slicer replacement(std::move(complex), destination.backend_options(), destination.backend_factory());
  replacement.set_slice(slice);
  destination = std::move(replacement);
  return buffer.current;
}
}  // namespace Gudhi::multi_persistence
#endif  // GUDHI_MULTI_PERSISTENCE_DEFINITIONS

#endif  // GUDHI_MULTI_PERSISTENCE_SLICER_SERIALIZATION_H_

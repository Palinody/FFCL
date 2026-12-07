#pragma once

#include "ffcl/datastruct/vector/SmallVector.hpp"

#include <array>
#include <cstddef>  // std::size_t
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace ffcl::datastruct {

template <typename ValueType, std::size_t NFeatures>
class FeaturesVector;

// Number of features a runtime-dimension feature vector holds without touching the heap. Every node
// box of a tree is built out of these, so this is what keeps the build from allocating per node.
inline constexpr std::size_t kInlineFeatures = 8;

template <typename Value>
class FeaturesVector<Value, 0> {
  public:
    using NFeaturesSize = std::integral_constant<std::size_t, 0>;

    using ValueType     = Value;
    using ContainerType = SmallVector<ValueType, kInlineFeatures>;
    using Iterator      = typename ContainerType::iterator;
    using ConstIterator = typename ContainerType::const_iterator;

    FeaturesVector(std::initializer_list<ValueType> init_list)
      : values_(init_list) {}

    FeaturesVector(const ContainerType& values)
      : values_{values} {}

    FeaturesVector(ContainerType&& values) noexcept
      : values_{std::move(values)} {}

    FeaturesVector(const std::vector<ValueType>& values)
      : values_{values} {}

    FeaturesVector(std::vector<ValueType>&& values) noexcept
      : values_{std::move(values)} {}

    template <typename IteratorType>
    FeaturesVector(const IteratorType& first, const IteratorType& last)
      : values_{first, last} {}

    ValueType& operator[](std::size_t index) {
        return values_[index];
    }

    const ValueType& operator[](std::size_t index) const {
        return values_[index];
    }

    auto size() const {
        return values_.size();
    }

    auto begin() -> Iterator {
        return values_.begin();
    }

    auto end() -> Iterator {
        return values_.end();
    }

    auto begin() const -> ConstIterator {
        return values_.begin();
    }

    auto end() const -> ConstIterator {
        return values_.end();
    }

    auto cbegin() const -> ConstIterator {
        return values_.cbegin();
    }

    auto cend() const -> ConstIterator {
        return values_.cend();
    }

  private:
    ContainerType values_;
};

template <typename Value>
FeaturesVector(std::initializer_list<Value>) -> FeaturesVector<Value, 0>;

template <typename Value>
FeaturesVector(const std::vector<Value>&) -> FeaturesVector<Value, 0>;

template <typename Value>
FeaturesVector(std::vector<Value>&&) -> FeaturesVector<Value, 0>;

template <typename Iterator>
FeaturesVector(const Iterator&, const Iterator&) -> FeaturesVector<typename Iterator::value_type, 0>;

template <typename Value, std::size_t NFeatures>
class FeaturesVector {
  public:
    using NFeaturesSize = std::integral_constant<std::size_t, NFeatures>;

    using ValueType     = Value;
    using ContainerType = std::array<ValueType, NFeatures>;
    using Iterator      = typename ContainerType::iterator;
    using ConstIterator = typename ContainerType::const_iterator;

    template <typename... Args, std::enable_if_t<sizeof...(Args) == NFeatures, int> = 0>
    constexpr FeaturesVector(Args&&... args)
      : values_{{static_cast<ValueType>(std::forward<Args>(args))...}} {
        static_assert((std::is_convertible_v<Args, ValueType> && ...),
                      "All arguments must be convertible to ValueType.");
    }

    constexpr FeaturesVector(const ContainerType& values)
      : values_{values} {}

    constexpr FeaturesVector(ContainerType&& values) noexcept
      : values_{std::move(values)} {}

    constexpr ValueType& operator[](std::size_t index) {
        return values_[index];
    }

    constexpr const ValueType& operator[](std::size_t index) const {
        return values_[index];
    }

    auto size() const {
        return values_.size();
    }

    auto begin() -> Iterator {
        return values_.begin();
    }

    auto end() -> Iterator {
        return values_.end();
    }

    auto begin() const -> ConstIterator {
        return values_.begin();
    }

    auto end() const -> ConstIterator {
        return values_.end();
    }

    auto cbegin() const -> ConstIterator {
        return values_.cbegin();
    }

    auto cend() const -> ConstIterator {
        return values_.cend();
    }

  private:
    ContainerType values_;
};

// The variadic guide that used to sit here (`FeaturesVector(Args&&...) -> FeaturesVector<Value,
// sizeof...(Args)>`) could never deduce `Value`, so it was dead: g++ accepted it, clang rejects it as a
// deduction guide with a non-deduced parameter. The two array guides below are the ones in use.
template <typename Value, std::size_t NFeatures>
FeaturesVector(const std::array<Value, NFeatures>&) -> FeaturesVector<Value, NFeatures>;

template <typename Value, std::size_t NFeatures>
FeaturesVector(std::array<Value, NFeatures>&&) -> FeaturesVector<Value, NFeatures>;

}  // namespace ffcl::datastruct
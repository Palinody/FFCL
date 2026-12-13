#pragma once

#include <algorithm>
#include <cstddef>  // std::size_t
#include <initializer_list>
#include <iterator>
#include <new>  // ::operator new
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl::datastruct {

// A sequence that keeps its first `N` values inside the object and only allocates once it grows past
// them. The search buffers store their results in one of these, so a query asking for at most `N`
// neighbours never allocates.
//
// The storage is raw bytes and values are never destroyed, so they have to be trivially destructible.
// They do not have to be trivially copyable: the bound segments are not, and a feature vector of
// segments is stored in one of these.
template <typename Value, std::size_t N>
class SmallVector {
  public:
    static_assert(N > 0, "SmallVector needs at least one inline slot.");
    static_assert(std::is_trivially_destructible_v<Value>, "Value must be trivially destructible.");

    using ValueType      = Value;
    using Iterator       = ValueType*;
    using ConstIterator  = const ValueType*;
    using iterator       = Iterator;
    using const_iterator = ConstIterator;

    SmallVector() noexcept = default;

    explicit SmallVector(std::size_t count) {
        resize(count);
    }

    SmallVector(std::initializer_list<ValueType> init_list) {
        assign(init_list.begin(), init_list.end());
    }

    template <typename IteratorType, typename = std::enable_if_t<!std::is_integral_v<IteratorType>>>
    SmallVector(const IteratorType& first, const IteratorType& last) {
        assign(first, last);
    }

    SmallVector(const std::vector<ValueType>& values) {
        assign(values.begin(), values.end());
    }

    SmallVector(std::vector<ValueType>&& values) {
        assign(values.begin(), values.end());
    }

    SmallVector(const SmallVector& other) {
        assign(other.begin(), other.end());
    }

    SmallVector(SmallVector&& other) noexcept {
        move_from(std::move(other));
    }

    SmallVector& operator=(const SmallVector& other) {
        if (this != &other) {
            clear();
            assign(other.begin(), other.end());
        }
        return *this;
    }

    SmallVector& operator=(SmallVector&& other) noexcept {
        if (this != &other) {
            release();
            move_from(std::move(other));
        }
        return *this;
    }

    ~SmallVector() {
        release();
    }

    auto size() const -> std::size_t {
        return size_;
    }

    auto empty() const -> bool {
        return size_ == 0;
    }

    auto capacity() const -> std::size_t {
        return capacity_;
    }

    auto data() -> ValueType* {
        return data_;
    }

    auto data() const -> const ValueType* {
        return data_;
    }

    auto operator[](std::size_t index) -> ValueType& {
        return data_[index];
    }

    auto operator[](std::size_t index) const -> const ValueType& {
        return data_[index];
    }

    auto front() -> ValueType& {
        return data_[0];
    }

    auto front() const -> const ValueType& {
        return data_[0];
    }

    auto back() -> ValueType& {
        return data_[size_ - 1];
    }

    auto back() const -> const ValueType& {
        return data_[size_ - 1];
    }

    auto begin() -> Iterator {
        return data_;
    }

    auto begin() const -> ConstIterator {
        return data_;
    }

    auto end() -> Iterator {
        return data_ + size_;
    }

    auto end() const -> ConstIterator {
        return data_ + size_;
    }

    auto cbegin() const -> ConstIterator {
        return data_;
    }

    auto cend() const -> ConstIterator {
        return data_ + size_;
    }

    void clear() {
        size_ = 0;
    }

    void reserve(std::size_t new_capacity) {
        if (new_capacity > capacity_) {
            grow(new_capacity);
        }
    }

    void resize(std::size_t count) {
        static_assert(std::is_default_constructible_v<ValueType>,
                      "resize value-initialises the new elements, so ValueType must be default constructible.");

        if (count > capacity_) {
            grow(std::max(count, capacity_ * 2));
        }
        if (count > size_) {
            std::fill(data_ + size_, data_ + count, ValueType{});
        }
        size_ = count;
    }

    void push_back(const ValueType& value) {
        emplace_back(value);
    }

    void push_back(ValueType&& value) {
        emplace_back(std::move(value));
    }

    template <typename... Args>
    auto emplace_back(Args&&... args) -> ValueType& {
        if (size_ == capacity_) {
            grow(capacity_ * 2);
        }
        ::new (static_cast<void*>(data_ + size_)) ValueType(std::forward<Args>(args)...);

        return data_[size_++];
    }

    template <typename IteratorType>
    void assign(const IteratorType& first, const IteratorType& last) {
        clear();

        const auto count = static_cast<std::size_t>(std::distance(first, last));

        reserve(count);

        std::copy(first, last, data_);
        size_ = count;
    }

    auto operator==(const SmallVector& other) const -> bool {
        return size_ == other.size_ && std::equal(begin(), end(), other.begin());
    }

    auto operator!=(const SmallVector& other) const -> bool {
        return !(*this == other);
    }

    // Number of values held without touching the heap.
    static constexpr auto inline_capacity() -> std::size_t {
        return N;
    }

  private:
    // `inline_storage_` is declared before the members that describe it, so it is already in place
    // when their default member initialisers run.
    //
    // It is zero-initialised although only [0, size) is ever read: g++ 16 at -O3 cannot see that bound
    // through an unrolled `std::transform_reduce` over a small feature vector and reports the slots past
    // the size as -Wmaybe-uninitialized. Zeroing a few inline slots is cheaper than a diagnostic pragma
    // around every caller.
    alignas(ValueType) unsigned char inline_storage_[sizeof(ValueType) * N] = {};
    ValueType*  data_                                                       = inline_data();
    std::size_t size_                                                       = 0;
    std::size_t capacity_                                                   = N;

    auto inline_data() -> ValueType* {
        return reinterpret_cast<ValueType*>(inline_storage_);
    }

    auto inline_data() const -> const ValueType* {
        return reinterpret_cast<const ValueType*>(inline_storage_);
    }

    auto is_inline() const -> bool {
        return data_ == inline_data();
    }

    void grow(std::size_t new_capacity) {
        // `emplace_back` calls this with `capacity_ * 2` when the vector is full, so the new block always
        // has room for the value about to be added. Stating that here also gives the copy below a size
        // the compiler can see is within the new block: without it, g++ 15 warns about the copy source
        // and destination bounds and the build treats warnings as errors.
        new_capacity = std::max(new_capacity, size_ + 1);

        auto* new_data = static_cast<ValueType*>(::operator new(sizeof(ValueType) * new_capacity));

        // The old elements are trivially destructible, so copying them over and dropping the old block
        // is all there is to do. An empty vector copies nothing, which keeps the source range empty and
        // the destination in bounds even when the two are the same block.
        if (size_ != 0) {
            std::copy_n(data_, size_, new_data);
        }
        if (!is_inline()) {
            ::operator delete(data_);
        }
        data_     = new_data;
        capacity_ = new_capacity;
    }

    void move_from(SmallVector&& other) {
        if (other.is_inline()) {
            std::copy(other.begin(), other.end(), data_);
            size_ = other.size_;
        } else {
            data_     = other.data_;
            size_     = other.size_;
            capacity_ = other.capacity_;

            other.data_     = other.inline_data();
            other.capacity_ = N;
        }
        other.size_ = 0;
    }

    // Give up the heap block, if there is one, and go back to the inline storage. The values are
    // trivially destructible, so nothing has to be destroyed first. `clear()` only resets the size, the
    // way `std::vector::clear` does; this is the one that frees, and the destructor has to call it or a
    // spilled vector leaks its block.
    void release() {
        if (!is_inline()) {
            ::operator delete(data_);
        }
        data_     = inline_data();
        size_     = 0;
        capacity_ = N;
    }
};

}  // namespace ffcl::datastruct

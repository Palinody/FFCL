#pragma once

#include "ffcl/common/Views.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

// Helpers for the tests that work on a flat row-major dataset of `DataType`.
template <typename DataType>
class Range2DBaseFixture : public ::testing::Test {
  protected:
    std::vector<DataType> generate_random_uniform_vector(std::size_t n_rows,
                                                         std::size_t n_cols,
                                                         DataType    lower_bound,
                                                         DataType    upper_bound) {
        using UniformDistributionType = std::conditional_t<std::is_integral_v<DataType>,
                                                           std::uniform_int_distribution<DataType>,
                                                           std::uniform_real_distribution<DataType>>;
        std::random_device      rnd_device;
        std::mt19937            mersenne_engine{rnd_device()};
        UniformDistributionType dist{lower_bound, upper_bound};

        auto result = std::vector<DataType>(n_rows * n_cols);
        std::ranges::generate(result, [&dist, &mersenne_engine]() { return dist(mersenne_engine); });
        return result;
    }

    std::vector<std::size_t> generate_indices(std::size_t n_samples) {
        auto elements = std::vector<std::size_t>(n_samples);
        std::iota(elements.begin(), elements.end(), static_cast<std::size_t>(0));
        return elements;
    }

    std::vector<DataType> generate_ascending_elements_array(std::size_t n_samples) {
        auto elements = std::vector<DataType>(n_samples);
        std::iota(elements.begin(), elements.end(), static_cast<DataType>(0));
        return elements;
    }

    std::vector<DataType> generate_descending_elements_array(std::size_t n_samples) {
        auto elements = std::vector<DataType>(n_samples);
        std::iota(elements.rbegin(), elements.rend(), static_cast<DataType>(0));
        return elements;
    }

    // Column `target_column` of a samples view.
    template <ffcl::samples_view Samples>
    std::vector<ffcl::feature_type_t<Samples>> get_column(const Samples& samples, std::size_t target_column) {
        auto column = std::vector<ffcl::feature_type_t<Samples>>(ffcl::n_samples(samples));
        for (std::size_t sample_index = 0; sample_index < column.size(); ++sample_index) {
            column[sample_index] = ffcl::element(samples, sample_index, target_column);
        }
        return column;
    }

    // The first position that breaks "everything before the pivot is smaller, everything after is not" along
    // `feature_index`, with its value; nothing when the partition is correct.
    template <ffcl::samples_view Samples>
    std::optional<std::pair<std::size_t, ffcl::feature_type_t<Samples>>> is_pivot_faulty(const Samples& samples,
                                                                                         std::size_t    pivot_index,
                                                                                         std::size_t    feature_index) {
        auto indices = generate_indices(ffcl::n_samples(samples));
        return is_pivot_faulty(std::span<const std::size_t>(indices), samples, pivot_index, feature_index);
    }

    // The same through the positions an index span lists. The faulty sample is reported by its sample index.
    template <ffcl::indices_span Indices, ffcl::samples_view Samples>
    std::optional<std::pair<std::size_t, ffcl::feature_type_t<Samples>>> is_pivot_faulty(const Indices& indices,
                                                                                         const Samples& samples,
                                                                                         std::size_t    pivot_index,
                                                                                         std::size_t    feature_index) {
        const std::size_t n_samples = indices.size();

        if (pivot_index == 0 && n_samples == 1) {
            return std::nullopt;
        }
        const auto value_at = [&](std::size_t position) {
            return ffcl::element(samples, static_cast<std::size_t>(indices[position]), feature_index);
        };
        const auto pivot_value = value_at(pivot_index);

        for (std::size_t before_pivot_index = 0; before_pivot_index < pivot_index; ++before_pivot_index) {
            if (value_at(before_pivot_index) >= pivot_value) {
                return std::make_pair(static_cast<std::size_t>(indices[before_pivot_index]),
                                      value_at(before_pivot_index));
            }
        }
        for (std::size_t after_pivot_index = pivot_index + 1; after_pivot_index < n_samples; ++after_pivot_index) {
            if (value_at(after_pivot_index) < pivot_value) {
                return std::make_pair(static_cast<std::size_t>(indices[after_pivot_index]),
                                      value_at(after_pivot_index));
            }
        }
        return std::nullopt;
    }

    // The rows of `data` (row-major, `n_features` columns) in a random order.
    std::vector<DataType> shuffle_by_row(const std::vector<DataType>& data, std::size_t n_features) {
        auto indices = generate_indices(data.size() / n_features);
        std::ranges::shuffle(indices, std::mt19937{std::random_device{}()});

        auto shuffled = std::vector<DataType>();
        shuffled.reserve(data.size());
        for (const auto index : indices) {
            shuffled.insert(shuffled.end(), data.begin() + index * n_features, data.begin() + (index + 1) * n_features);
        }
        return shuffled;
    }

    template <typename Type = DataType>
    void print_data(const std::vector<Type>& data, std::size_t n_features) {
        for (std::size_t sample_index = 0; sample_index < data.size() / n_features; ++sample_index) {
            for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
                std::cout << data[sample_index * n_features + feature_index] << " ";
            }
            std::cout << "\n";
        }
    }
};

#pragma once

#include "ffcl/common/math/random/Engine.hpp"

#include <random>
#include <type_traits>

// for a list of pseudo-random number generation: https://en.cppreference.com/w/cpp/numeric/random

namespace ffcl::common::math::random {

// Uniform draws: an integer of [lower_bound, upper_bound], a floating point value of [lower_bound, upper_bound).
template <typename DataType>
class uniform_distribution {
  public:
    uniform_distribution(DataType lower_bound, DataType upper_bound)
      : distribution_(lower_bound, upper_bound) {}

    // One draw from `engine`, the calling thread's engine by default.
    inline DataType operator()(EngineType& engine = thread_local_engine()) {
        return distribution_(engine);
    }

  private:
    using UniformDistributionType = std::conditional_t<std::is_integral_v<DataType>,
                                                       std::uniform_int_distribution<DataType>,
                                                       std::uniform_real_distribution<DataType>>;
    UniformDistributionType distribution_;
};
/**
 * @brief
 * std::uniform_int_distribution<> d(n, p)
 * n: number of trials
 * p: success rate (e.g.: 0.5)
 *
 * std::normal_distribution<> d(mu, sd)
 * mu: mean of the distr.
 * sd: variance of the distr.
 * @tparam DataType
 */
template <typename DataType>
class normal_distribution {
  public:
    normal_distribution(DataType mean, DataType sd)
      : distribution_(mean, sd) {}

    normal_distribution(DataType n_trials, double success_rate)
      : distribution_(n_trials, success_rate) {}

    // One draw from `engine`, the calling thread's engine by default.
    inline DataType operator()(EngineType& engine = thread_local_engine()) {
        return distribution_(engine);
    }

  private:
    using NormalDistributionType = std::conditional_t<std::is_integral_v<DataType>,
                                                      std::binomial_distribution<DataType>,
                                                      std::normal_distribution<DataType>>;

    NormalDistributionType distribution_;
};

}  // namespace ffcl::common::math::random
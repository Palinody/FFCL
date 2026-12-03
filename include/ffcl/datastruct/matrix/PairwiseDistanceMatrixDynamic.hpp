#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include <cstddef>

namespace ffcl::datastruct {

// The same interface as `PairwiseDistanceMatrix`, but every distance is computed when it is asked for, from the
// caller's samples view. Nothing is stored but the view.
template <samples_view Samples>
class PairwiseDistanceMatrixDynamic {
  public:
    using SamplesViewType = Samples;
    using ValueType       = feature_type_t<Samples>;

    explicit PairwiseDistanceMatrixDynamic(const Samples& samples)
      : samples_{samples} {}

    auto operator()(std::size_t row_index, std::size_t column_index) const -> ValueType {
        return common::math::heuristics::auto_distance(row(samples_, row_index), row(samples_, column_index));
    }

    std::size_t n_rows() const {
        return ffcl::n_samples(samples_);
    }

    std::size_t n_columns() const {
        return n_rows();
    }

  private:
    Samples samples_;
};

template <samples_view Samples>
PairwiseDistanceMatrixDynamic(const Samples&) -> PairwiseDistanceMatrixDynamic<Samples>;

}  // namespace ffcl::datastruct

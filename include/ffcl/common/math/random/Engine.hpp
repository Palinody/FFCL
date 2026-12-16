#pragma once

#include <cstdint>
#include <optional>
#include <random>

// The pseudo-random engine behind every draw of the library, and how it is seeded.
//
// A function that draws takes the engine as its last parameter, which defaults to the engine of the calling
// thread. A caller that wants reproducible draws makes an engine with `make_engine(seed)` and passes it down; a
// class with random starts (`KMeans`, `KMedoids`) does so itself from its `Options::seed`.
//
// The same seed gives the same draws with the same standard library. The standard distributions are
// implementation-defined, so libstdc++ and libc++ turn the same engine sequence into different values.

namespace ffcl::common::math::random {

using EngineType = std::mt19937;

// An engine seeded with `seed`. Both halves of the 64-bit seed reach the engine's state.
inline auto make_engine(std::uint64_t seed) -> EngineType {
    auto sequence = std::seed_seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32U)};
    return EngineType(sequence);
}

// An engine seeded with `seed` when there is one, from `std::random_device` otherwise.
inline auto make_engine(const std::optional<std::uint64_t>& seed) -> EngineType {
    if (seed.has_value()) {
        return make_engine(*seed);
    }
    auto device = std::random_device{};

    return make_engine((std::uint64_t{device()} << 32U) | std::uint64_t{device()});
}

// The engine of the calling thread, seeded once from `std::random_device`: the engine of a draw given none.
inline auto thread_local_engine() -> EngineType& {
    static thread_local auto engine = make_engine(std::nullopt);

    return engine;
}

}  // namespace ffcl::common::math::random

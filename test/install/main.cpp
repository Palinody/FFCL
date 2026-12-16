// The consumer InstallTest builds against an installed FFCL. It includes the umbrella header (which reaches
// rapidjson through the KD-tree's serialization), checks that the package defined the configuration macros, and
// clusters two blobs. Exits non-zero on a wrong answer.

#include <ffcl.hpp>

#include <cstddef>
#include <cstdio>
#include <vector>

#if !defined(FFCL_VALIDATE_INPUT) || !defined(THREADS_ENABLED) || !defined(VERBOSE)
#error "the ffcl package must define FFCL_VALIDATE_INPUT, THREADS_ENABLED and VERBOSE"
#endif

int main() {
    const std::size_t n_features = 2;
    // two blobs of four samples, then one isolated sample: noise
    std::vector<float> data =
        {0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f, 5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f, 20.0f, 20.0f};

    auto dbscan = ffcl::DBSCAN<>();
    dbscan.set_options(ffcl::DBSCAN<>::Options().radius(1.0f).min_samples(2));

    const auto labels = dbscan.predict(ffcl::make_samples_view(data, n_features));

    if (labels.size() != 9) {
        std::fprintf(stderr, "ffcl_install_consumer: %zu labels for 9 samples\n", labels.size());
        return 1;
    }
    const bool first_blob =
        labels[0] != 0 && labels[1] == labels[0] && labels[2] == labels[0] && labels[3] == labels[0];
    const bool second_blob =
        labels[4] != 0 && labels[5] == labels[4] && labels[6] == labels[4] && labels[7] == labels[4];

    if (!first_blob || !second_blob || labels[0] == labels[4] || labels[8] != 0) {
        std::fprintf(stderr, "ffcl_install_consumer: unexpected DBSCAN labels\n");
        return 1;
    }
    std::puts("ffcl_install_consumer: ok");
    return 0;
}

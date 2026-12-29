#include "arkuna/models/registry.hpp"

#include <sstream>
#include <stdexcept>

#include "arkuna/models/muse_glimmer/engine.hpp"

namespace arkuna {
namespace models {

std::unique_ptr<runtime::IInferenceEngine> create_engine(const std::string& arch) {
    if (arch == "muse_glimmer" || arch == "muse-glimmer" || arch == "muse_glimmer_15_30b") {
        return std::make_unique<muse_glimmer::MuseGlimmerEngine>();
    }

    std::ostringstream oss;
    oss << "Unknown model architecture '" << arch << "'. Registered architectures: ";
    const auto archs = registered_model_archs();
    for (size_t i = 0; i < archs.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << archs[i];
    }
    throw std::invalid_argument(oss.str());
}

std::vector<std::string> registered_model_archs() {
    return {
        "muse_glimmer",
    };
}

} // namespace models
} // namespace arkuna

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "arkuna/runtime/engine_interface.hpp"

namespace arkuna {
namespace models {

/**
 * @brief Create a concrete IInferenceEngine by architecture name.
 *
 * Supported architecture IDs:
 *   - "muse_glimmer" : Muse-Glimmer-1.5-30B
 */
std::unique_ptr<runtime::IInferenceEngine> create_engine(const std::string& arch);

/**
 * @brief Return the list of registered model architecture IDs.
 */
std::vector<std::string> registered_model_archs();

} // namespace models
} // namespace arkuna

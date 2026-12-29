#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace arkuna {
namespace hardware {

// ============================================================================
// Target Hardware Specification: AMD Radeon(TM) AI PRO R9700 (RDNA 4 / gfx1201)
// ============================================================================
inline constexpr const char* TARGET_ARCH = "gfx1201";
inline constexpr size_t WAVE_SIZE = 32;                                            // RDNA 4 Wave32 native
inline constexpr size_t CU_COUNT = 64;                                             // Compute Units
inline constexpr size_t AI_ACCELERATORS = 128;
inline constexpr size_t VRAM_CAPACITY_BYTES = 32ULL * 1024ULL * 1024ULL * 1024ULL; // 32 GB
inline constexpr size_t INFINITY_CACHE_BYTES = 64ULL * 1024ULL * 1024ULL;          // 64 MB
inline constexpr size_t MEMORY_BUS_WIDTH_BITS = 256;
inline constexpr size_t MEMORY_BANDWIDTH_GB_S = 640;
inline constexpr size_t MEMORY_ALIGNMENT_BYTES = 256;                              // 256-bit bus & cache line

// ============================================================================
// ROCm FP4 (E2M1) Quantization Format Constants (Model-Agnostic)
// ============================================================================
inline constexpr size_t FP4_BLOCK_SIZE = 32;      // 32 weights share 1 scale
inline constexpr size_t FP4_VALUES_PER_BYTE = 2;  // 4-bit elements packed 2 per byte

// ============================================================================
// Linux amdgpu sysfs Startup Telemetry (Zero Runtime Overhead, Non-Root Read)
// ============================================================================
struct GpuSysfsTelemetry {
    std::string pci_bdf;
    std::string dpm_level;         // e.g. "auto", "manual", "high"
    std::string active_sclk;       // e.g. "1328Mhz", "0Mhz"
    int power_cap_w = 0;           // Current power1_cap in Watts (0 if unavailable)
    int power_cap_default_w = 0;   // Default VBIOS power1_cap_default in Watts
};

inline std::string normalize_pci_bdf(std::string bdf) {
    // Trim whitespace
    while (!bdf.empty() && std::isspace(static_cast<unsigned char>(bdf.back()))) bdf.pop_back();
    size_t start = 0;
    while (start < bdf.size() && std::isspace(static_cast<unsigned char>(bdf[start]))) ++start;
    bdf = bdf.substr(start);
    for (char& ch : bdf) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    // hipDeviceGetPCIBusId returns "0000:07:00.0" or "07:00.0" depending on ROCm version
    if (std::count(bdf.begin(), bdf.end(), ':') == 1) {
        bdf = "0000:" + bdf;
    }
    return bdf;
}

inline GpuSysfsTelemetry probe_gpu_sysfs(const std::string& raw_pci_bus_id) {
    GpuSysfsTelemetry out;
    out.pci_bdf = normalize_pci_bdf(raw_pci_bus_id);
    if (out.pci_bdf.empty()) return out;

    namespace fs = std::filesystem;
    const fs::path base = fs::path("/sys/bus/pci/devices") / out.pci_bdf;
    std::error_code ec;
    if (!fs::is_directory(base, ec)) return out;

    auto read_first_line = [](const fs::path& p) -> std::string {
        std::ifstream f(p);
        std::string line;
        if (f && std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            return line;
        }
        return {};
    };

    out.dpm_level = read_first_line(base / "power_dpm_force_performance_level");

    {
        std::ifstream f(base / "pp_dpm_sclk");
        std::string line;
        while (f && std::getline(f, line)) {
            if (line.find('*') != std::string::npos) {
                std::istringstream iss(line);
                std::string idx, freq;
                if (iss >> idx >> freq) {
                    out.active_sclk = freq;
                }
                break;
            }
        }
    }

    const fs::path hwmon_root = base / "hwmon";
    if (fs::is_directory(hwmon_root, ec)) {
        for (const auto& entry : fs::directory_iterator(hwmon_root, ec)) {
            const fs::path cap_path = entry.path() / "power1_cap";
            if (!fs::is_regular_file(cap_path, ec)) continue;
            const std::string cap_str = read_first_line(cap_path);
            if (!cap_str.empty()) {
                try {
                    out.power_cap_w = static_cast<int>(std::stoll(cap_str) / 1000000LL);
                } catch (...) {}
            }
            const std::string def_str = read_first_line(entry.path() / "power1_cap_default");
            if (!def_str.empty()) {
                try {
                    out.power_cap_default_w = static_cast<int>(std::stoll(def_str) / 1000000LL);
                } catch (...) {}
            }
            break;
        }
    }
    return out;
}

} // namespace hardware
} // namespace arkuna

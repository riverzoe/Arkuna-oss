#include <iostream>
#include <iomanip>
#include <hip/hip_runtime.h>
#include "arkuna/core/hardware.hpp"

int main() {
    std::cout << "====================================================\n";
    std::cout << " Arkuna Environment & Hardware Verification\n";
    std::cout << "====================================================\n";
    std::cout << "Target Arch  : " << arkuna::hardware::TARGET_ARCH << "\n";
    std::cout << "Wavefront    : " << arkuna::hardware::WAVE_SIZE << "\n";
    std::cout << "Alignment    : " << arkuna::hardware::MEMORY_ALIGNMENT_BYTES << " bytes\n";
    std::cout << "----------------------------------------------------\n";

    int deviceCount = 0;
    hipError_t err = hipGetDeviceCount(&deviceCount);
    if (err != hipSuccess) {
        std::cerr << "hipGetDeviceCount failed: " << hipGetErrorString(err) << "\n";
        return 1;
    }

    std::cout << "Detected HIP Devices: " << deviceCount << "\n";

    for (int i = 0; i < deviceCount; ++i) {
        hipDeviceProp_t prop;
        err = hipGetDeviceProperties(&prop, i);
        if (err != hipSuccess) {
            std::cerr << "Failed to get properties for device " << i << ": " << hipGetErrorString(err) << "\n";
            continue;
        }

        std::cout << "\n[Device " << i << "] " << prop.name << "\n";
        std::cout << "  GCN Architecture Name : " << prop.gcnArchName << "\n";
        std::cout << "  Compute Units (CUs)   : " << prop.multiProcessorCount << "\n";
        std::cout << "  Warp / Wavefront Size : " << prop.warpSize << "\n";
        std::cout << "  Total Global Memory   : " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)) << " GB\n";
        std::cout << "  Shared Mem Per Block  : " << (prop.sharedMemPerBlock / 1024) << " KB\n";
        std::cout << "  Memory Clock Rate     : " << (prop.memoryClockRate / 1000) << " MHz\n";
        std::cout << "  Memory Bus Width      : " << prop.memoryBusWidth << "-bit\n";

        bool isGfx1201 = std::string(prop.gcnArchName).find("gfx1201") != std::string::npos;
        std::cout << "  gfx1201 Matched       : " << (isGfx1201 ? "YES (Target Supported)" : "NO") << "\n";
    }

    std::cout << "====================================================\n";
    return 0;
}

cmake_minimum_required(VERSION 3.22)
project(Arkuna LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    set(_default_rocm_path "$ENV{ROCM_PATH}")
else()
    set(_default_rocm_path "/opt/rocm")
endif()
set(ROCM_PATH "${_default_rocm_path}" CACHE PATH "Path to ROCm installation")
set(AMDGPU_TARGET "gfx1201" CACHE STRING "Target AMD GPU architecture")

if(NOT AMDGPU_TARGET STREQUAL "gfx1201")
    message(FATAL_ERROR "Arkuna targets AMD Radeon AI PRO R9700 (gfx1201 / RDNA 4) exclusively; got AMDGPU_TARGET='${AMDGPU_TARGET}'.")
endif()

find_program(HIPCC hipcc PATHS ${ROCM_PATH}/bin /usr/bin NO_DEFAULT_PATH)
if(NOT HIPCC)
    message(FATAL_ERROR "hipcc not found in ${ROCM_PATH}/bin. Please verify ROCm installation.")
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ROCM_PATH}/include
)

# Link executables with hipcc so device fatbins across shared .o objects link properly
set(CMAKE_CXX_LINK_EXECUTABLE "${HIPCC} <LINK_FLAGS> <OBJECTS> -o <TARGET> <LINK_LIBRARIES>")

# Compile each source file once to a shared .o with header depfile tracking
function(arkuna_get_object SRC OUT_OBJ_VAR OUT_TGT_VAR)
    string(REGEX REPLACE "[^A-Za-z0-9_]" "_" SRC_ID "${SRC}")
    set(OBJ_TARGET "obj_${SRC_ID}")
    set(OBJ_FILE "${CMAKE_CURRENT_BINARY_DIR}/objs/${SRC}.o")
    set(DEP_FILE "${OBJ_FILE}.d")
    if(NOT TARGET ${OBJ_TARGET})
        get_filename_component(OBJ_DIR "${OBJ_FILE}" DIRECTORY)
        add_custom_command(
            OUTPUT "${OBJ_FILE}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${OBJ_DIR}"
            COMMAND ${HIPCC} -O3 -std=c++20 --rocm-path=${ROCM_PATH} --offload-arch=${AMDGPU_TARGET}
                    -I${CMAKE_CURRENT_SOURCE_DIR}/include -I${ROCM_PATH}/include
                    -MD -MF "${DEP_FILE}" -MT "${OBJ_FILE}"
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/${SRC}" -o "${OBJ_FILE}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC}"
            DEPFILE "${DEP_FILE}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            COMMENT "Compiling ${SRC} for ${AMDGPU_TARGET}"
        )
        add_custom_target(${OBJ_TARGET} DEPENDS "${OBJ_FILE}")
        set_source_files_properties("${OBJ_FILE}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    endif()
    set(${OUT_OBJ_VAR} "${OBJ_FILE}" PARENT_SCOPE)
    set(${OUT_TGT_VAR} "${OBJ_TARGET}" PARENT_SCOPE)
endfunction()

# Helper function to build HIP binaries from deduplicated per-file object targets
function(add_hip_executable TARGET_NAME)
    set(OBJ_FILES "")
    set(OBJ_TARGETS "")
    foreach(SRC IN LISTS ARGN)
        arkuna_get_object("${SRC}" _obj_file _obj_tgt)
        list(APPEND OBJ_FILES "${_obj_file}")
        list(APPEND OBJ_TARGETS "${_obj_tgt}")
    endforeach()
    add_executable(${TARGET_NAME} ${OBJ_FILES})
    set_target_properties(${TARGET_NAME} PROPERTIES
        LINKER_LANGUAGE CXX
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_link_options(${TARGET_NAME} PRIVATE
        -O3 -std=c++20 --rocm-path=${ROCM_PATH} --offload-arch=${AMDGPU_TARGET}
        -Wl,-rpath,${ROCM_PATH}/lib -Wl,-rpath,${ROCM_PATH}/lib64
    )
    add_dependencies(${TARGET_NAME} ${OBJ_TARGETS})
endfunction()

# ---------------------------------------------------------------------------
# Source groups: kernels, runtime, and Muse-Glimmer-1.5-30B engine + DFlash-2
# ---------------------------------------------------------------------------
set(ARKUNA_KERNEL_SOURCES
    src/kernels/primitives.hip
    src/kernels/sampling.hip
    src/kernels/dspark.hip
    src/kernels/dflash2_aux.hip
    src/kernels/wmma_gemm.hip
    src/kernels/muse_glimmer.hip
)

set(ARKUNA_RUNTIME_SOURCES
    src/runtime/model_loader.cpp
    src/runtime/json_grammar.cpp
)

set(ARKUNA_MODEL_MUSE_GLIMMER_SOURCES
    src/models/muse_glimmer/engine.cpp
    src/spec/muse_glimmer_dflash2.cpp
)

# Environment & R9700 hardware check
add_hip_executable(check_env tests/check_env.cpp)

# Muse-Glimmer-1.5-30B HIP kernel unit test
add_hip_executable(test_muse_glimmer_kernels
    tests/test_muse_glimmer_kernels.cpp
    src/kernels/primitives.hip
    src/kernels/wmma_gemm.hip
    src/kernels/muse_glimmer.hip
    src/kernels/dspark.hip
    src/kernels/sampling.hip
)

# Muse-Glimmer-1.5-30B end-to-end parity & speed benchmark
add_hip_executable(test_muse_glimmer_e2e
    tests/test_muse_glimmer_e2e.cpp
    ${ARKUNA_RUNTIME_SOURCES}
    ${ARKUNA_MODEL_MUSE_GLIMMER_SOURCES}
    ${ARKUNA_KERNEL_SOURCES}
)

# Vocabulary bitmask JSON / JSON-Schema constrained decoding unit test
add_hip_executable(test_json_grammar
    tests/test_json_grammar.cpp
    ${ARKUNA_RUNTIME_SOURCES}
)

# Pinned Host RAM state slot pool unit test
add_hip_executable(test_state_slot_pool
    tests/test_state_slot_pool.cpp
)

# Resident UDS/stdio inference daemon
add_hip_executable(arkuna_serve
    src/runtime/arkuna_serve.cpp
    src/models/registry.cpp
    ${ARKUNA_RUNTIME_SOURCES}
    ${ARKUNA_MODEL_MUSE_GLIMMER_SOURCES}
    ${ARKUNA_KERNEL_SOURCES}
)

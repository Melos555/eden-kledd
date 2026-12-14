# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# bc7enc_rdo (https://github.com/richgel999/bc7enc_rdo, fetched by CPM with Eden's patches in
# .patch/bc7enc_rdo): BC1/BC3/BC4/BC5/BC7 encoders, used to convert exported ASTC textures into the
# BCn cache. BC7E (the faster ISPC BC7 encoder) is built when ISPC is available.
set(BC7ENC_DIR ${bc7enc_rdo_SOURCE_DIR})

add_library(bc7enc_rdo STATIC
    ${BC7ENC_DIR}/bc7decomp.cpp
    ${BC7ENC_DIR}/bc7decomp_ref.cpp
    ${BC7ENC_DIR}/bc7enc.cpp
    ${BC7ENC_DIR}/ert.cpp
    ${BC7ENC_DIR}/lodepng.cpp
    ${BC7ENC_DIR}/rdo_bc_encoder.cpp
    ${BC7ENC_DIR}/rgbcx.cpp
    ${BC7ENC_DIR}/utils.cpp
)
target_include_directories(bc7enc_rdo PUBLIC ${BC7ENC_DIR})
if (NOT MSVC)
    target_compile_options(bc7enc_rdo PRIVATE -w -fno-strict-aliasing)
endif()

option(BC7ENC_USE_ISPC "Build bc7enc_rdo's BC7E encoder (needs the ISPC compiler)" ON)
find_program(ISPC_EXECUTABLE ispc)
if (BC7ENC_USE_ISPC AND ISPC_EXECUTABLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(BC7E_DIR ${CMAKE_CURRENT_BINARY_DIR}/bc7e)
    set(BC7E_OBJS ${BC7E_DIR}/bc7e${CMAKE_C_OUTPUT_EXTENSION})
    foreach(target sse2 sse4 avx avx2)
        list(APPEND BC7E_OBJS ${BC7E_DIR}/bc7e_${target}${CMAKE_C_OUTPUT_EXTENSION})
    endforeach()
    add_custom_command(
        OUTPUT ${BC7E_OBJS} ${BC7E_DIR}/bc7e_ispc.h
        COMMAND ${CMAKE_COMMAND} -E make_directory ${BC7E_DIR}
        COMMAND ${ISPC_EXECUTABLE} -O2 ${BC7ENC_DIR}/bc7e.ispc
                -o ${BC7E_DIR}/bc7e${CMAKE_C_OUTPUT_EXTENSION} -h ${BC7E_DIR}/bc7e_ispc.h
                --target=sse2,sse4,avx,avx2 --opt=fast-math --opt=disable-assertions --pic
        DEPENDS ${BC7ENC_DIR}/bc7e.ispc
        VERBATIM)
    target_sources(bc7enc_rdo PRIVATE ${BC7E_OBJS} ${BC7E_DIR}/bc7e_ispc.h)
    target_include_directories(bc7enc_rdo PUBLIC ${BC7E_DIR})
    target_compile_definitions(bc7enc_rdo PUBLIC SUPPORT_BC7E=1)
    message(STATUS "bc7enc_rdo: BC7E enabled (${ISPC_EXECUTABLE})")
else()
    message(STATUS "bc7enc_rdo: BC7E disabled (no ISPC), BC7 uses bc7enc")
endif()

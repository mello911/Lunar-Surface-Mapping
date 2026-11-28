execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    RESULT_VARIABLE PYBIND11_CMAKE_RESULT
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    ERROR_VARIABLE PYBIND11_CMAKE_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(NOT PYBIND11_CMAKE_RESULT EQUAL 0)
    message(FATAL_ERROR
        "Could not locate pybind11's CMake package for ${Python3_EXECUTABLE}. "
        "Install the project dependencies with "
        "\"${Python3_EXECUTABLE}\" -m pip install -r "
        "\"${PROJECT_SOURCE_DIR}/requirements.txt\". "
        "Details: ${PYBIND11_CMAKE_ERROR}"
    )
endif()

find_package(pybind11 2.12 CONFIG REQUIRED PATHS "${PYBIND11_CMAKE_DIR}" NO_DEFAULT_PATH)

pybind11_add_module(
    _lunar_surface_mapping
    bindings.cpp
    src/numerics.cpp
)

target_include_directories(
    _lunar_surface_mapping
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("/std:c++23" MSVC_HAS_STD_CXX23)
    if(NOT MSVC_HAS_STD_CXX23)
        message(FATAL_ERROR "This target requires MSVC with /std:c++23 support.")
    endif()
    # CMake 4.4 maps cxx_std_23 to the rolling /std:c++latest mode on MSVC.
    set(CMAKE_CXX23_STANDARD_COMPILE_OPTION "/std:c++23")
    set(CMAKE_CXX23_EXTENSION_COMPILE_OPTION "/std:c++23")
endif()
target_compile_features(_lunar_surface_mapping PRIVATE cxx_std_23)

set(PYTHON_PACKAGE_DIR "${python_package_root}/lunar_surface_mapping")
set_target_properties(
    _lunar_surface_mapping
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "$<1:${PYTHON_PACKAGE_DIR}>"
        RUNTIME_OUTPUT_DIRECTORY "$<1:${PYTHON_PACKAGE_DIR}>"
)

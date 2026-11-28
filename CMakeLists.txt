cmake_minimum_required(VERSION 3.20)

project(lunar_surface_mapping LANGUAGES CXX)

include(CTest)

find_package(Python3 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

option(LUNAR_BUILD_TREE_PACKAGE "Build the Python package inside the CMake build directory" OFF)
set(python_package_root "${PROJECT_SOURCE_DIR}/python")
if(LUNAR_BUILD_TREE_PACKAGE)
    set(python_package_root "${PROJECT_BINARY_DIR}/python")
    foreach(module IN ITEMS __init__.py raster.py visualization.py)
        configure_file("python/lunar_surface_mapping/${module}"
            "${python_package_root}/lunar_surface_mapping/${module}" COPYONLY)
    endforeach()
endif()

add_subdirectory(cpp)

if(BUILD_TESTING)
    add_test(
        NAME python_cpp_integration
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q
                "${PROJECT_SOURCE_DIR}/tests"
    )
    set_tests_properties(
        python_cpp_integration
        PROPERTIES
            ENVIRONMENT "PYTHONPATH=${python_package_root}"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    )
endif()

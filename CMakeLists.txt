cmake_minimum_required(VERSION 3.16)
project(moasarc VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CTest)
include(CMakePackageConfigHelpers)
option(MOASARC_BUILD_PYTHON "Build the Python extension" ON)

add_library(moasarc_core
    src/optimize.cpp
    src/sample.cpp)
add_library(moasarc::core ALIAS moasarc_core)
set_target_properties(moasarc_core PROPERTIES EXPORT_NAME core)
target_include_directories(moasarc_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

if(BUILD_TESTING)
    add_executable(moasarc_test_core tests/test_core.cpp)
    target_link_libraries(moasarc_test_core PRIVATE moasarc_core)
    add_test(NAME moasarc_core COMMAND moasarc_test_core)
endif()

if(MOASARC_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(moasarc_python python/bindings.cpp)
    target_link_libraries(moasarc_python PRIVATE moasarc_core)
    set_target_properties(moasarc_python PROPERTIES OUTPUT_NAME _moasarc)
    add_custom_command(TARGET moasarc_python POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/python/moasarc
            ${CMAKE_CURRENT_BINARY_DIR}/moasarc
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:moasarc_python>
            ${CMAKE_CURRENT_BINARY_DIR}/moasarc/$<TARGET_FILE_NAME:moasarc_python>)
    install(TARGETS moasarc_python LIBRARY DESTINATION moasarc)
    install(FILES python/moasarc/__init__.py DESTINATION moasarc)
endif()

install(TARGETS moasarc_core
    EXPORT moasarcTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
install(EXPORT moasarcTargets
    FILE moasarcTargets.cmake
    NAMESPACE moasarc::
    DESTINATION lib/cmake/moasarc)
configure_package_config_file(
    cmake/moasarcConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/moasarcConfig.cmake
    INSTALL_DESTINATION lib/cmake/moasarc)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/moasarcConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/moasarcConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/moasarcConfigVersion.cmake
    DESTINATION lib/cmake/moasarc)

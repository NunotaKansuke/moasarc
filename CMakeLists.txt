cmake_minimum_required(VERSION 3.16)
project(moasarc VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CTest)
include(CMakePackageConfigHelpers)
option(MOASARC_BUILD_PYTHON "Build the Python extension" ON)
option(MOASARC_ENABLE_VBM "Enable the native VBMicrolensing contour bridge" ON)
option(MOASARC_ENABLE_LCBININT "Enable the native lcbinint VBM router" ON)
set(LCBININT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lcbinint"
    CACHE PATH "Path to a sibling lcbinint checkout")

add_library(moasarc_core
    src/diagnostics.cpp
    src/likelihood.cpp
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
    # Prefer the active interpreter's own pybind11 over an unrelated
    # system-wide install: a pybind11 built without NumPy 2 ABI support
    # silently corrupts 1-D py::array_t buffers (every element reads back
    # as element 0) under a NumPy >=2 runtime instead of failing loudly.
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        RESULT_VARIABLE MOASARC_PYBIND11_RESULT
        OUTPUT_VARIABLE MOASARC_PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(MOASARC_PYBIND11_RESULT EQUAL 0)
        list(PREPEND CMAKE_PREFIX_PATH "${MOASARC_PYBIND11_CMAKE_DIR}")
        set(pybind11_DIR "${MOASARC_PYBIND11_CMAKE_DIR}" CACHE PATH
            "pybind11 CMake package directory" FORCE)
    endif()
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(moasarc_python python/bindings.cpp)
    target_link_libraries(moasarc_python PRIVATE moasarc_core)
    if(MOASARC_ENABLE_LCBININT AND EXISTS "${LCBININT_SOURCE_DIR}/CMakeLists.txt")
        set(LCBININT_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
        set(LCBININT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        # The sibling project is a private implementation dependency here;
        # do not register its standalone tests in moasarc's CTest suite.
        set(MOASARC_BUILD_TESTING_SAVE ${BUILD_TESTING})
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
        add_subdirectory("${LCBININT_SOURCE_DIR}" lcbinint_build EXCLUDE_FROM_ALL)
        set(BUILD_TESTING ${MOASARC_BUILD_TESTING_SAVE} CACHE BOOL "" FORCE)
        # lcbinint exposes its public light-curve library as
        # ``lcbinint_lightcurve``.  Keep it hidden when vendored so its
        # symbols do not leak through moasarc's extension.
        set_target_properties(lcbinint_lightcurve PROPERTIES
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN YES)
    else()
        message(STATUS "lcbinint source not found; native router unavailable")
    endif()
    if(MOASARC_ENABLE_VBM)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c
                "import pathlib, VBMicrolensing; print(pathlib.Path(VBMicrolensing.__file__).parent)"
            RESULT_VARIABLE MOASARC_VBM_RESULT
            OUTPUT_VARIABLE MOASARC_VBM_ROOT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(MOASARC_VBM_RESULT EQUAL 0 AND
           EXISTS "${MOASARC_VBM_ROOT}/lib/VBMicrolensingLibrary.h" AND
           EXISTS "${MOASARC_VBM_ROOT}/lib/VBMicrolensingLibrary.cpp")
            target_include_directories(moasarc_python PRIVATE
                "${MOASARC_VBM_ROOT}/lib")
            add_library(moasarc_vbm_runtime SHARED
                src/vbm_bridge.cpp
                "${MOASARC_VBM_ROOT}/lib/VBMicrolensingLibrary.cpp")
            target_include_directories(moasarc_vbm_runtime PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${MOASARC_VBM_ROOT}/lib")
            set_target_properties(moasarc_vbm_runtime PROPERTIES
                OUTPUT_NAME "moasarc_vbm"
                CXX_VISIBILITY_PRESET hidden
                VISIBILITY_INLINES_HIDDEN YES)
            target_include_directories(moasarc_python PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src")
            target_link_libraries(moasarc_python PRIVATE moasarc_vbm_runtime)
            target_compile_definitions(moasarc_python PRIVATE
                MOASARC_HAS_VBM=1)
            if(TARGET lcbinint_lightcurve)
                add_library(moasarc_router_runtime SHARED src/lcbinint_router.cpp)
                target_include_directories(moasarc_router_runtime PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/include"
                    "${CMAKE_CURRENT_SOURCE_DIR}/src")
                target_link_libraries(moasarc_router_runtime PRIVATE
                    lcbinint_lightcurve moasarc_vbm_runtime)
                set_target_properties(moasarc_router_runtime PROPERTIES
                    OUTPUT_NAME "moasarc_lcbinint_router"
                    CXX_VISIBILITY_PRESET hidden
                    VISIBILITY_INLINES_HIDDEN YES)
                target_include_directories(moasarc_python PRIVATE
                    "${LCBININT_SOURCE_DIR}/include")
                target_link_libraries(moasarc_python PRIVATE moasarc_router_runtime)
                target_compile_definitions(moasarc_python PRIVATE MOASARC_HAS_LCBININT_ROUTER=1)
                if(BUILD_TESTING)
                    add_executable(moasarc_test_lcbinint_router tests/test_lcbinint_router.cpp)
                    target_include_directories(moasarc_test_lcbinint_router PRIVATE
                        "${CMAKE_CURRENT_SOURCE_DIR}/include"
                        "${CMAKE_CURRENT_SOURCE_DIR}/src"
                        "${LCBININT_SOURCE_DIR}/include")
                    target_link_libraries(moasarc_test_lcbinint_router PRIVATE
                        moasarc_router_runtime moasarc_vbm_runtime lcbinint_lightcurve)
                    add_test(NAME moasarc_lcbinint_router COMMAND moasarc_test_lcbinint_router)
                endif()
                add_custom_command(TARGET moasarc_python POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:moasarc_router_runtime>
                        "${CMAKE_CURRENT_BINARY_DIR}/moasarc/$<TARGET_FILE_NAME:moasarc_router_runtime>")
                install(TARGETS moasarc_router_runtime LIBRARY DESTINATION moasarc)
            endif()
            set_target_properties(moasarc_python PROPERTIES
                BUILD_RPATH "$ORIGIN"
                INSTALL_RPATH "$ORIGIN")
            add_custom_command(TARGET moasarc_python POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory
                    "${CMAKE_CURRENT_BINARY_DIR}/moasarc"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:moasarc_vbm_runtime>
                    "${CMAKE_CURRENT_BINARY_DIR}/moasarc/$<TARGET_FILE_NAME:moasarc_vbm_runtime>")
            install(TARGETS moasarc_vbm_runtime LIBRARY DESTINATION moasarc)
            get_filename_component(MOASARC_SITE_PACKAGES "${MOASARC_VBM_ROOT}" DIRECTORY)
            file(GLOB MOASARC_VBM_LICENSES
                "${MOASARC_SITE_PACKAGES}/vbmicrolensing-*.dist-info/licenses/LICENSE")
            if(MOASARC_VBM_LICENSES)
                list(GET MOASARC_VBM_LICENSES 0 MOASARC_VBM_LICENSE)
                file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/moasarc/licenses")
                configure_file(
                    "${MOASARC_VBM_LICENSE}"
                    "${CMAKE_CURRENT_BINARY_DIR}/moasarc/licenses/VBMicrolensing-LICENSE"
                    COPYONLY)
                install(FILES "${MOASARC_VBM_LICENSE}"
                    DESTINATION moasarc/licenses
                    RENAME VBMicrolensing-LICENSE)
            endif()
            message(STATUS "moasarc native VBM bridge: ${MOASARC_VBM_ROOT}")
        else()
            message(STATUS "VBMicrolensing not found; engine='vbm' will be unavailable")
        endif()
    endif()
    set_target_properties(moasarc_python PROPERTIES OUTPUT_NAME _moasarc)
    add_custom_target(moasarc_python_package ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/python/moasarc
            ${CMAKE_CURRENT_BINARY_DIR}/moasarc
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:moasarc_python>
            ${CMAKE_CURRENT_BINARY_DIR}/moasarc/$<TARGET_FILE_NAME:moasarc_python>
        DEPENDS moasarc_python
        COMMENT "Synchronizing the moasarc Python package")
    install(TARGETS moasarc_python LIBRARY DESTINATION moasarc)
    install(DIRECTORY python/moasarc/ DESTINATION moasarc
        FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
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

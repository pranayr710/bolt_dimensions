cmake_minimum_required(VERSION 3.16)
project(SubPixelCaliper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# -- Default Build Type --
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# -- Options --
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

# -- Platform-Aware Strict Warnings --
if(MSVC)
    add_compile_options(/W4 /wd4566 /wd4189)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# -- Dependencies --
find_package(OpenCV 4.5 REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
include_directories(/usr/include/eigen3)

# -- Metrology Library --
add_library(bolt_metrology
    MetrologyEngine.cpp
    MathUtils.cpp
    GeometryFit.cpp
    ValidationUtils.cpp
    VisualizationUtils.cpp
)

target_link_libraries(bolt_metrology
    PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

target_include_directories(bolt_metrology PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(bolt_metrology PRIVATE ${OpenCV_INCLUDE_DIRS})

# -- Main Target (CLI wrapper) --
add_executable(caliper main.cpp)
target_link_libraries(caliper PRIVATE bolt_metrology)

# -- Definitions for DLL export on Windows if needed --
if(MSVC)
    target_compile_definitions(bolt_metrology PRIVATE "METROLOGY_EXPORT=__declspec(dllexport)")
    target_compile_definitions(bolt_metrology PUBLIC "METROLOGY_IMPORT=__declspec(dllimport)")
endif()

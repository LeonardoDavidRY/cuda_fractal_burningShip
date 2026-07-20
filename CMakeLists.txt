cmake_minimum_required(VERSION 3.16)

project(FractalBurningShipCuda LANGUAGES CXX CUDA)

find_package(fmt CONFIG REQUIRED)
find_package(SFML COMPONENTS Network Graphics Window Audio System CONFIG REQUIRED)
find_package(Freetype REQUIRED)

# Arquitecturas CUDA objetivo. Ajustar segun la GPU disponible
# (Pascal=61, Turing=75, Ampere=86, Ada=89).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 61 75 86)
endif()

add_executable(fractal-cuda
    main.cpp
    fractal_burning_ship.cu
    palette.cpp
    draw_text.cpp
)

set_target_properties(fractal-cuda PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(fractal-cuda PRIVATE
    fmt::fmt
    SFML::Network SFML::Graphics SFML::Window SFML::Audio SFML::System
    Freetype::Freetype
    cudart
)

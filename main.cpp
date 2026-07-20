#include <iostream>
#include <cstring>
#include <vector>

#include <fmt/core.h>
#include <fmt/ranges.h>
#include <SFML/Graphics.hpp>
#include <complex>

#include <cuda_runtime.h>

#include "fractal_burning_ship.h"
#include "draw_text.h"

#ifdef _WIN32
    #include <windows.h>
#endif

namespace arial_ttf
{
    extern size_t data_len;
    extern unsigned char data[];
}

// dimension de la imagen
#define WIDTH 1600
#define HEIGHT 900

uint32_t* pixel_buffer = nullptr; // buffer completo width*height, llenado por la GPU
int* local_hist = nullptr;        // histograma (16 buckets) del ultimo frame

int running = 1;

std::string gpu_name() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    return std::string(prop.name);
}

void dibujar_texto() {
    auto texto = fmt::format("GPU==>{}", gpu_name());

    draw_text_to_texture(
        (unsigned char*)pixel_buffer,
        WIDTH, HEIGHT,
        texto.c_str(),
        10, 25, 20);
}

void dibujar_histograma(int* hist) {
    std::string txt = "";
    for (int i = 0; i < 16; i++) {
        txt = txt + ", " + std::to_string(hist[i]);
    }
    auto texto = fmt::format("Histogram: [{}]", txt);

    draw_text_to_texture(
        (unsigned char*)pixel_buffer,
        WIDTH, HEIGHT,
        texto.c_str(),
        10, 50, 20);
}

void setup_ui() {
    //-- parametros Burning Ship
    double x_min = -2;
    double x_max = 1;
    double y_min = -1.5;
    double y_max = 1.5;

    int max_iteraciones = 50;

    pixel_buffer = new uint32_t[WIDTH * HEIGHT];
    std::memset(pixel_buffer, 0, WIDTH * HEIGHT * sizeof(uint32_t));

    //inicializar la UI
    sf::RenderWindow window(sf::VideoMode({WIDTH, HEIGHT}), "Fractal - CUDA");

#ifdef _WIN32
    HWND hwnd = window.getNativeHandle();
    ShowWindow(hwnd, SW_MAXIMIZE);
#endif

    sf::Texture texture({WIDTH, HEIGHT});
    texture.update((const uint8_t*)pixel_buffer);
    sf::Sprite sprite(texture);

    //textos
    const sf::Font font(arial_ttf::data, arial_ttf::data_len);

    sf::Text text(font, "Fractal", 24);
    text.setFillColor(sf::Color::White);
    text.setPosition({10, 10});
    text.setStyle(sf::Text::Bold);

    std::string options = "UP/DOWN: Iterations";
    sf::Text textOptions(font, options, 18);
    textOptions.setFillColor(sf::Color::White);
    textOptions.setStyle(sf::Text::Bold);
    textOptions.setPosition({10, window.getView().getSize().y - 40});

    //FPS
    int frames = 0;
    int fps = 0;
    sf::Clock clock;

    while (window.isOpen())
    {
        while (const std::optional event = window.pollEvent())
        {
            if (event->is<sf::Event::Closed>()) {
                running = 0;
                window.close();
            }
            else if (event->is<sf::Event::KeyReleased>()) {
                auto evt = event->getIf<sf::Event::KeyReleased>();

                switch (evt->scancode) {
                    case sf::Keyboard::Scan::Up:
                        max_iteraciones += 10;
                        break;
                    case sf::Keyboard::Scan::Down:
                        max_iteraciones -= 10;
                        if (max_iteraciones < 10) max_iteraciones = 10;
                        break;
                }

                std::memset(pixel_buffer, 0, WIDTH * HEIGHT * sizeof(uint32_t));
            }
        }

        if (running == 0) {
            break;
        }

        //-- calcular el fractal completo en la GPU (reemplaza el
        //   burning_ship_mpi + MPI_Gather de la version MPI: aqui cada
        //   hilo CUDA calcula un pixel en vez de cada rank calcular
        //   un bloque de filas)
        burning_ship_cuda(max_iteraciones, x_min, y_min, x_max, y_max, WIDTH, HEIGHT, pixel_buffer, local_hist);

        dibujar_texto();
        dibujar_histograma(local_hist);

        auto hist_str = fmt::format("hist={}\n", fmt::join(std::vector<int>(local_hist, local_hist + 16), ", "));
        textOptions.setString(hist_str);

        //actualizar la textura con el resultado ya copiado desde la GPU
        texture.update((const uint8_t*)pixel_buffer);

        //contar FPS
        frames++;

        if (clock.getElapsedTime().asSeconds() >= 1.0f) {
            fps = frames;
            frames = 0;
            clock.restart();
        }

        //actualizar el titulo de la ventana con el FPS
        auto msg = fmt::format("Fractal: Iterations: {}, FPS: {}, Mode: CUDA", max_iteraciones, fps);
        text.setString(msg);

        window.clear();
        {
            window.draw(sprite);
            window.draw(text);
            window.draw(textOptions);
        }
        window.display();
    }
}

int main(int argc, char** argv) {

    local_hist = new int[16];
    std::memset(local_hist, 0, 16 * sizeof(int));

    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fmt::println("No se encontro ninguna GPU con soporte CUDA.");
        return 1;
    }
    cudaSetDevice(0);

    init_freetype();

    burning_ship_cuda_init(WIDTH, HEIGHT);

    fmt::println("GPU: {}", gpu_name());

    setup_ui();

    burning_ship_cuda_cleanup();

    delete[] pixel_buffer;
    delete[] local_hist;

    return 0;
}

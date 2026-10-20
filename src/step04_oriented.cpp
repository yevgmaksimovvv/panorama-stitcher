#include "step04_oriented_cli.hpp"
#include <iostream>
int main(int argc, char **argv) {
    const std::vector<std::string_view> arguments(argv, argv + argc);
    return panorama::run_step04_oriented(arguments, std::cout, std::cerr);
}

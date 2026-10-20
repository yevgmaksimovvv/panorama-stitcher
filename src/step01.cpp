#include "step01_cli.hpp"

#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    std::vector<std::string_view> arguments(argv, argv + argc);
    return panorama::run_step01(arguments, std::cout, std::cerr);
}

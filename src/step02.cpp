#include "step02_cli.hpp"
#include <iostream>
#include <vector>
int main(int argc, char **argv) {
    const std::vector<std::string_view> arguments(argv, argv + argc);
    return panorama::run_step02(arguments, std::cout, std::cerr);
}

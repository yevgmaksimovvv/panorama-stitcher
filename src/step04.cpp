#include "step04_cli.hpp"
#include <iostream>
#include <vector>
int main(int argc, char **argv) {
    const std::vector<std::string_view> args(argv, argv + argc);
    return panorama::run_step04(args, std::cout, std::cerr);
}

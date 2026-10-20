#include "alignment_cli.hpp"
#include <iostream>
#include <vector>
int main(int argc, char **argv) {
    std::vector<std::string_view> args;
    for (int i = 0; i < argc; ++i)
        args.emplace_back(argv[i]);
    return panorama::run_align_pair(args, std::cout, std::cerr);
}

#include "evidence_space.hpp"
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            if (!verification::evidence_budget_available(4096, 1024) ||
                verification::evidence_budget_available(1023, 1024) ||
                verification::evidence_budget_available(std::numeric_limits<std::uintmax_t>::max(), 1024) ||
                verification::evidence_budget_available(4096, 0))
                throw std::runtime_error("Evidence environment comparison self-test failed");
            std::cout << "Evidence environment budget self-test passed\n";
            return 0;
        }
        if (argc != 3)
            throw std::invalid_argument("Usage: panorama_evidence_space DESTINATION REQUIRED_BYTES | --self-test");
        std::size_t used = 0;
        const std::string text(argv[2]);
        const auto required = std::stoull(text, &used);
        if (used != text.size() || !required || required > (1ULL << 50) || text.front() == '-')
            throw std::invalid_argument("Invalid evidence disk budget");
        verification::require_evidence_space(argv[1], required);
        std::cout << "Evidence environment budget available: " << required << " bytes\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

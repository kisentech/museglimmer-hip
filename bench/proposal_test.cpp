// c++ -std=c++20 -O2 -Iinclude bench/proposal_test.cpp -o build/proposal_test
#include "museglimmer/proposal.hpp"
#include <array>
#include <cassert>
#include <cstdio>

int main() {
    using museglimmer::DraftProposal;
    std::mt19937_64 rng(73);
    std::uniform_real_distribution<double> uniform;
    // Overlap, disjoint support, identical distributions and point mass.
    for (const auto & weights : std::vector<std::vector<double>>{
             {0.6, 0.2, 0, 0.2}, {0, 0, 0, 1}, {0.2, 0.3, 0.5, 0}, {0, 1, 0, 0}}) {
        std::vector<DraftProposal::Entry> target{{0, 0.2}, {1, 0.3}, {2, 0.5}};
        std::array<int, 4> counts{};
        int accepted = 0;
        constexpr int n = 200000;
        for (int i = 0; i < n; ++i) {
            DraftProposal q;
            for (int id = 0; id < 4; ++id)
                if (weights[id]) q.entries.push_back({id, std::log(weights[id])});
            const int token = q.sample(1, rng);
            std::vector<double> p{0.2, 0.3, 0.5};
            if (q.accept(token, target, p, uniform(rng))) {
                ++counts[token];
                ++accepted;
            } else {
                ++counts[std::discrete_distribution<int>(p.begin(), p.end())(rng)];
            }
        }
        double overlap = 0;
        for (auto entry : target) {
            assert(std::abs(double(counts[entry.id]) / n - entry.weight) < 0.005);
            overlap += std::min(entry.weight, weights[entry.id]);
        }
        assert(!counts[3]);
        assert(std::abs(double(accepted) / n - overlap) < 0.005);
        std::printf("accept=%.4f expected=%.4f counts=%d,%d,%d,%d\n",
                    double(accepted)/n, overlap, counts[0], counts[1], counts[2], counts[3]);
    }
}

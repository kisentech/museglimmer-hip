#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace museglimmer {

// Selector candidates have unique global vocabulary IDs. Keep the actual
// conditional distribution used for each sampled token until verification.
struct DraftProposal {
    struct Entry { int32_t id; double weight; };
    std::vector<Entry> entries;

    int32_t sample(double temperature, std::mt19937_64 & rng) {
        double peak = entries.front().weight;
        for (auto e : entries) peak = std::max(peak, e.weight);
        double sum = 0;
        for (auto & e : entries) {
            e.weight = std::exp((e.weight - peak) / temperature);
            sum += e.weight;
        }
        double r = std::uniform_real_distribution<double>()(rng);
        int32_t chosen = entries.front().id;
        bool found = false;
        for (auto & e : entries) {
            e.weight /= sum;
            if (!found && e.weight > 0) {
                chosen = e.id;
                r -= e.weight;
                found = r < 0;
            }
        }
        return chosen;
    }

    double probability(int32_t id) const {
        for (auto e : entries) if (e.id == id) return e.weight;
        return 0;
    }

    // Accept with min(1,p/q). On rejection replace p by unnormalized (p-q)+.
    template<class Candidate>
    bool accept(int32_t token, const std::vector<Candidate> & target,
                std::vector<double> & p, double uniform) const {
        for (size_t i = 0; i < target.size(); ++i)
            if (target[i].id == token && uniform * probability(token) < p[i]) return true;
        for (size_t i = 0; i < target.size(); ++i)
            p[i] = std::max(0.0, p[i] - probability(target[i].id));
        return false;
    }
};

} // namespace museglimmer

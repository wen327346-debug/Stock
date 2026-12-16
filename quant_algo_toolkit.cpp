/**
 * Quantitative & Algorithmic C++17 Toolkit
 * --------------------------------------
 * Self-contained starter project demonstrating:
 *   1. O(1) amortized Sliding-Window Statistics & Monotonic-Deque Min/Max
 *   2. Monte Carlo Geometric Brownian Motion (GBM) & Stochastic DCF Simulator
 *   3. Custom QuickSort (Median-of-Three + Insertion Cutoff), Binary Search, and
 *      high-resolution latency benchmarking against std::sort
 *
 * Compilation (g++ / clang++):
 *   g++ -std=c++17 -O2 -Wall -Wextra quant_algo_toolkit.cpp -o quant_algo_toolkit
 *   ./quant_algo_toolkit
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace quant_toolkit {

// ============================================================================
// 1. O(1) Amortized Sliding-Window Statistics & Monotonic-Deque Min/Max
// ============================================================================
class MovingWindowStats {
public:
    explicit MovingWindowStats(std::size_t window_size)
        : window_size_(window_size), sum_(0.0), sum_sq_(0.0) {
        if (window_size == 0) {
            throw std::invalid_argument("Window size must be > 0");
        }
    }

    void push(double value) {
        std::size_t idx = total_pushed_++;
        window_.push_back(value);
        sum_ += value;
        sum_sq_ += value * value;

        // Maintain monotonic decreasing deque for O(1) sliding max
        while (!max_dq_.empty() && max_dq_.back().second <= value) {
            max_dq_.pop_back();
        }
        max_dq_.emplace_back(idx, value);

        // Maintain monotonic increasing deque for O(1) sliding min
        while (!min_dq_.empty() && min_dq_.back().second >= value) {
            min_dq_.pop_back();
        }
        min_dq_.emplace_back(idx, value);

        // Evict expired element if window exceeds capacity
        if (window_.size() > window_size_) {
            double evicted = window_.front();
            window_.pop_front();
            sum_ -= evicted;
            sum_sq_ -= evicted * evicted;

            std::size_t expired_idx = idx - window_size_;
            if (!max_dq_.empty() && max_dq_.front().first <= expired_idx) {
                max_dq_.pop_front();
            }
            if (!min_dq_.empty() && min_dq_.front().first <= expired_idx) {
                min_dq_.pop_front();
            }
        }
    }

    std::size_t count() const { return window_.size(); }

    double mean() const {
        if (window_.empty()) return 0.0;
        return sum_ / static_cast<double>(window_.size());
    }

    double variance() const {
        if (window_.size() < 2) return 0.0;
        double n = static_cast<double>(window_.size());
        double m = mean();
        // Sample variance with numerical floor at 0
        double var = (sum_sq_ - n * m * m) / (n - 1.0);
        return std::max(0.0, var);
    }

    double stddev() const { return std::sqrt(variance()); }

    double current_min() const {
        if (min_dq_.empty()) throw std::runtime_error("Window is empty");
        return min_dq_.front().second;
    }

    double current_max() const {
        if (max_dq_.empty()) throw std::runtime_error("Window is empty");
        return max_dq_.front().second;
    }

private:
    std::size_t window_size_;
    std::size_t total_pushed_ = 0;
    std::deque<double> window_;
    std::deque<std::pair<std::size_t, double>> max_dq_;
    std::deque<std::pair<std::size_t, double>> min_dq_;
    double sum_;
    double sum_sq_;
};

// ============================================================================
// 2. Monte Carlo Geometric Brownian Motion (GBM) Simulator
// ============================================================================
struct SimulationSummary {
    double mean_terminal_price;
    double median_terminal_price;
    double p05_terminal_price;
    double p95_terminal_price;
    double prob_above_target;
};

class MonteCarloEngine {
public:
    explicit MonteCarloEngine(std::uint64_t seed = 42) : rng_(seed) {}

    /**
     * Simulates N paths of Geometric Brownian Motion:
     *   S(T) = S(0) * exp((mu - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)
     */
    SimulationSummary simulate_gbm(
        double spot_price,
        double annual_drift,
        double annual_vol,
        double horizon_years,
        double target_price,
        std::size_t num_paths = 100000
    ) {
        if (spot_price <= 0.0 || annual_vol < 0.0 || horizon_years <= 0.0 || num_paths == 0) {
            throw std::invalid_argument("Invalid GBM simulation parameters");
        }

        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<double> terminal_prices;
        terminal_prices.reserve(num_paths);

        const double drift_term = (annual_drift - 0.5 * annual_vol * annual_vol) * horizon_years;
        const double vol_sqrt_t = annual_vol * std::sqrt(horizon_years);

        std::size_t hits = 0;
        for (std::size_t i = 0; i < num_paths; ++i) {
            double z = normal(rng_);
            double st = spot_price * std::exp(drift_term + vol_sqrt_t * z);
            terminal_prices.push_back(st);
            if (st >= target_price) {
                ++hits;
            }
        }

        double sum = std::accumulate(terminal_prices.begin(), terminal_prices.end(), 0.0);
        std::sort(terminal_prices.begin(), terminal_prices.end());

        auto percentile = [&](double p) -> double {
            std::size_t idx = static_cast<std::size_t>(p * static_cast<double>(num_paths - 1));
            return terminal_prices[idx];
        };

        return SimulationSummary{
            sum / static_cast<double>(num_paths),
            percentile(0.50),
            percentile(0.05),
            percentile(0.95),
            static_cast<double>(hits) / static_cast<double>(num_paths)
        };
    }

private:
    std::mt19937_64 rng_;
};

// ============================================================================
// 3. Core Algorithms: Hybrid QuickSort & Binary Search + Benchmarking
// ============================================================================
namespace algo {

inline void insertion_sort(std::vector<int>& arr, std::size_t left, std::size_t right) {
    for (std::size_t i = left + 1; i <= right; ++i) {
        int key = arr[i];
        std::size_t j = i;
        while (j > left && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = key;
    }
}

inline std::size_t median_of_three(std::vector<int>& arr, std::size_t left, std::size_t right) {
    std::size_t mid = left + (right - left) / 2;
    if (arr[mid] < arr[left]) std::swap(arr[left], arr[mid]);
    if (arr[right] < arr[left]) std::swap(arr[left], arr[right]);
    if (arr[right] < arr[mid]) std::swap(arr[mid], arr[right]);
    return mid;
}

void quicksort_impl(std::vector<int>& arr, std::size_t left, std::size_t right) {
    constexpr std::size_t kInsertionCutoff = 16;
    while (left < right) {
        if (right - left < kInsertionCutoff) {
            insertion_sort(arr, left, right);
            return;
        }

        std::size_t pivot_idx = median_of_three(arr, left, right);
        int pivot = arr[pivot_idx];
        std::swap(arr[pivot_idx], arr[right - 1]);

        std::size_t i = left;
        std::size_t j = right - 1;
        while (true) {
            while (arr[++i] < pivot) {}
            while (arr[--j] > pivot) {}
            if (i < j) {
                std::swap(arr[i], arr[j]);
            } else {
                break;
            }
        }
        std::swap(arr[i], arr[right - 1]);

        // Tail-call optimization: recurse on smaller partition
        if (i - left < right - i) {
            if (i > left) quicksort_impl(arr, left, i - 1);
            left = i + 1;
        } else {
            if (i < right) quicksort_impl(arr, i + 1, right);
            if (i == 0) break;
            right = i - 1;
        }
    }
}

void hybrid_quicksort(std::vector<int>& arr) {
    if (arr.size() <= 1) return;
    quicksort_impl(arr, 0, arr.size() - 1);
}

int binary_search_first_ge(const std::vector<int>& sorted_arr, int target) {
    std::size_t lo = 0;
    std::size_t hi = sorted_arr.size();
    while (lo < hi) {
        std::size_t mid = lo + (hi - lo) / 2;
        if (sorted_arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo < sorted_arr.size()) ? static_cast<int>(lo) : -1;
}

}  // namespace algo
}  // namespace quant_toolkit

int main() {
    using namespace quant_toolkit;
    std::cout << std::fixed << std::setprecision(2);

    // --- Demo 1: O(1) Sliding-Window Statistics ---
    std::cout << "=== 1. Sliding-Window Time-Series Stats (Window = 4) ===\n";
    MovingWindowStats stats(4);
    std::vector<double> sample_prices = {100.0, 102.5, 101.0, 105.0, 108.0, 104.0};
    for (std::size_t i = 0; i < sample_prices.size(); ++i) {
        stats.push(sample_prices[i]);
        std::cout << "Step " << (i + 1) << " | Price: " << std::setw(6) << sample_prices[i]
                  << " | Mean: " << std::setw(6) << stats.mean()
                  << " | StdDev: " << std::setw(5) << stats.stddev()
                  << " | Min: " << std::setw(6) << stats.current_min()
                  << " | Max: " << std::setw(6) << stats.current_max() << "\n";
    }

    // --- Demo 2: Monte Carlo GBM Simulation ---
    std::cout << "\n=== 2. Monte Carlo GBM Simulation (100,000 paths, 1Y Horizon) ===\n";
    MonteCarloEngine mc(2030);
    auto sim = mc.simulate_gbm(
        135.0,  // Spot price
        0.12,   // Expected annual return (12%)
        0.35,   // Annualized volatility (35%)
        1.0,    // 1 year
        150.0,  // Target price
        100000
    );
    std::cout << "Mean Terminal Price   : $" << sim.mean_terminal_price << "\n"
              << "Median Terminal Price : $" << sim.median_terminal_price << "\n"
              << "5th - 95th Percentile : $" << sim.p05_terminal_price << " - $" << sim.p95_terminal_price << "\n"
              << "P(Price >= $150.00)   : " << (sim.prob_above_target * 100.0) << "%\n";

    // --- Demo 3: Sorting & Binary Search Benchmark ---
    std::cout << "\n=== 3. Hybrid QuickSort vs std::sort Benchmark (N = 200,000) ===\n";
    constexpr std::size_t N = 200000;
    std::vector<int> data1(N);
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> dist(0, 1000000);
    for (auto& x : data1) x = dist(rng);
    std::vector<int> data2 = data1;

    auto t0 = std::chrono::high_resolution_clock::now();
    algo::hybrid_quicksort(data1);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto t2 = std::chrono::high_resolution_clock::now();
    std::sort(data2.begin(), data2.end());
    auto t3 = std::chrono::high_resolution_clock::now();

    double ms_custom = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_std = std::chrono::duration<double, std::milli>(t3 - t2).count();
    bool matches = (data1 == data2);

    std::cout << "Hybrid QuickSort : " << ms_custom << " ms\n"
              << "std::sort        : " << ms_std << " ms\n"
              << "Output Verified  : " << (matches ? "PASS" : "FAIL") << "\n";

    int target_val = 500000;
    int idx = algo::binary_search_first_ge(data1, target_val);
    std::cout << "First index >= " << target_val << ": " << idx
              << " (value = " << (idx >= 0 ? data1[idx] : -1) << ")\n";

    return 0;
}

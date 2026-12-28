/*
 * C++17 Quantum Monte Carlo & <random> integration demo using qrng::QuantumEngine.
 */
#include "qrng_fwht.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

int main() {
    const char* host_env = std::getenv("QRNG_HOST");
    const char* port_env = std::getenv("QRNG_PORT");
    const char* key_env = std::getenv("QRNG_API_KEY");

    const std::string host = host_env ? host_env : "127.0.0.1";
    const std::uint16_t port = port_env ? static_cast<std::uint16_t>(std::atoi(port_env)) : 8742;
    const std::string api_key = key_env ? key_env : "";

    qrng::QuantumEngine rng(host, port, api_key, /*chunk_bytes=*/2048);

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> gauss(0.0, 1.0);

    constexpr int N = 10000;
    int inside = 0;
    double sum_g = 0.0;
    double sum_g2 = 0.0;

    for (int i = 0; i < N; ++i) {
        const double x = unit(rng);
        const double y = unit(rng);
        if (x * x + y * y <= 1.0) {
            ++inside;
        }
        const double g = gauss(rng);
        sum_g += g;
        sum_g2 += g * g;
    }

    const double pi_est = 4.0 * static_cast<double>(inside) / static_cast<double>(N);
    const double mean = sum_g / N;
    const double stddev = std::sqrt((sum_g2 / N) - mean * mean);

    std::cout << "C++17 qrng::QuantumEngine (<random> UniformRandomBitGenerator)\n"
              << "  Monte Carlo pi (N=" << N << "): " << pi_est << "\n"
              << "  N(0,1) empirical mean/std : " << mean << " / " << stddev << "\n"
              << "  Audit receipt SHA-256     : " << rng.last_receipt_sha256() << "\n";
    return 0;
}

/*
 * qrng_fwht.hpp — Header-only C++17 UniformRandomBitGenerator for `qrng serve`.
 *
 * Plugs directly into C++ `<random>` distributions (std::uniform_int_distribution,
 * std::normal_distribution, std::shuffle, Monte Carlo engines, etc.) while
 * automatically batch-fetching audited quantum bytes and scrubbing its internal
 * buffer on destruction (RAII zeroization).
 *
 * License: MIT (Hamza Iraqi Houssaini / qrng-fwht)
 */
#pragma once

#ifndef QRNG_FWHT_IMPLEMENTATION
#define QRNG_FWHT_IMPLEMENTATION
#endif
#include "../c/qrng_fwht.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace qrng {

class QuantumEngine {
public:
    using result_type = std::uint64_t;

    explicit QuantumEngine(
        std::string host = "127.0.0.1",
        std::uint16_t port = 8742,
        std::string api_key = "",
        std::size_t chunk_bytes = 1024
    )
        : host_(std::move(host)),
          port_(port),
          api_key_(std::move(api_key)),
          buf_(chunk_bytes >= 64 ? chunk_bytes : 64),
          pos_(buf_.size()) {
        qrng_client_init(
            &client_,
            host_.c_str(),
            port_,
            api_key_.empty() ? nullptr : api_key_.c_str()
        );
    }

    ~QuantumEngine() {
        if (!buf_.empty()) {
            qrng_secure_zero(buf_.data(), buf_.size());
        }
    }

    QuantumEngine(const QuantumEngine&) = delete;
    QuantumEngine& operator=(const QuantumEngine&) = delete;

    static constexpr result_type min() noexcept {
        return std::numeric_limits<result_type>::min();
    }

    static constexpr result_type max() noexcept {
        return std::numeric_limits<result_type>::max();
    }

    result_type operator()() {
        std::uint8_t raw[sizeof(result_type)];
        fill_bytes(raw, sizeof(raw));
        result_type val = 0;
        std::memcpy(&val, raw, sizeof(val));
        qrng_secure_zero(raw, sizeof(raw));
        return val;
    }

    void fill_bytes(std::uint8_t* dst, std::size_t len) {
        std::size_t written = 0;
        while (written < len) {
            if (pos_ >= buf_.size()) {
                refill();
            }
            const std::size_t avail = buf_.size() - pos_;
            const std::size_t take = (len - written < avail) ? (len - written) : avail;
            std::memcpy(dst + written, buf_.data() + pos_, take);
            qrng_secure_zero(buf_.data() + pos_, take);
            pos_ += take;
            written += take;
        }
    }

    std::vector<std::uint8_t> fetch_fresh_seed(std::size_t nbytes = 64) {
        std::vector<std::uint8_t> out(nbytes);
        char rec[128] = {0};
        const qrng_status_t st = qrng_fetch_seed(&client_, out.data(), out.size(), rec, sizeof(rec));
        if (st != QRNG_OK) {
            throw std::runtime_error(std::string("qrng_fetch_seed failed: ") + qrng_strerror(st));
        }
        if (rec[0] != '\0') {
            last_receipt_sha256_ = rec;
        }
        return out;
    }

    const std::string& last_receipt_sha256() const noexcept {
        return last_receipt_sha256_;
    }

private:
    void refill() {
        char rec[128] = {0};
        const qrng_status_t st = qrng_fetch_bytes(&client_, buf_.data(), buf_.size(), rec, sizeof(rec));
        if (st != QRNG_OK) {
            throw std::runtime_error(std::string("qrng_fetch_bytes failed: ") + qrng_strerror(st));
        }
        if (rec[0] != '\0') {
            last_receipt_sha256_ = rec;
        }
        pos_ = 0;
    }

    std::string host_;
    std::uint16_t port_;
    std::string api_key_;
    qrng_client_t client_{};
    std::vector<std::uint8_t> buf_;
    std::size_t pos_;
    std::string last_receipt_sha256_;
};

} // namespace qrng

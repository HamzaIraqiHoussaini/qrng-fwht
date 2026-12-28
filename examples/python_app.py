"""Drop-in Python example: connect any app to a running `qrng serve` daemon."""

from qrng_fwht import QEaaSClient, QuantumDifferentialPrivacy


def main() -> None:
    client = QEaaSClient("http://127.0.0.1:8742")

    # 1. Inspect health & hardware provenance
    health = client.health()
    print(f"Connected to {health['backend_name']} (pool={health['pool_remaining_bytes']:,} B, epoch={health['reseed_epoch']})")

    # 2. Seed a fast local in-memory CSPRNG (~25 MiB/s) that auto-reseeds via /v1/seed
    rng = client.create_local_csprng(reseed_interval_bytes=65536)
    print("Session token :", rng.token_urlsafe(32))
    print("UUID v4       :", rng.uuid4())

    # 3. Generate an everyday WireGuard VPN keypair with provenance receipt via HTTP API
    wg = client.keygen("wireguard")
    print("WireGuard Pub :", wg["public_key"])

    # 4. Privatize an analytics aggregate with quantum-seeded Differential Privacy
    dp = QuantumDifferentialPrivacy(rng)
    noisy_count = dp.privatize_laplace(1420, sensitivity=1.0, epsilon=0.5)
    print(f"DP Count (1420 true, eps=0.5): {noisy_count:.2f}")


if __name__ == "__main__":
    main()

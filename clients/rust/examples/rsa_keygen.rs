//! Generate a constant-time Rust RSA-2048 keypair backed by `qrng-fwht`'s audited quantum entropy.
//!
//! Run against a live `qrng serve` daemon:
//!   cargo run --release --example rsa_keygen

use qrng_fwht_client::QrngClient;
use rsa::traits::PublicKeyParts;
use rsa::RsaPrivateKey;

fn main() {
    let mut rng = QrngClient::from_env();
    println!("Generating constant-time Rust RSA-2048 keypair via QrngClient (CryptoRng)...");

    let priv_key = RsaPrivateKey::new(&mut rng, 2048)
        .expect("RSA-2048 generation failed (is `qrng serve` running?)");
    priv_key.validate().expect("RSA key validation failed");

    println!("Generated & validated Rust RSA-2048 keypair!");
    println!("  Modulus bits        : {}", priv_key.size() * 8);
    println!(
        "  Audit receipt SHA256: {}",
        rng.last_receipt_sha256().unwrap_or("(none)")
    );
}

//! Drop-in `rand_core::RngCore + CryptoRng` client for the `qrng-fwht` QEaaS daemon.
//!
//! - Uses pure `std::net::TcpStream` (no async runtime or heavy HTTP stack required).
//! - Scrubs its internal quantum byte buffer from RAM immediately as bytes are consumed
//!   and on `Drop` via `zeroize::Zeroize`.
//! - Fails closed on HTTP 503 (quantum pool exhausted) or HTTP 401 (bad Bearer token).

use std::fmt;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use rand_core::{CryptoRng, Error as RandError, RngCore};
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Errors returned when communicating with the `qrng serve` daemon.
#[derive(Debug)]
pub enum QrngError {
    Io(std::io::Error),
    PoolExhausted,
    Unauthorized,
    HttpStatus(u16),
    Parse(String),
}

impl fmt::Display for QrngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error contacting qrng serve: {e}"),
            Self::PoolExhausted => write!(f, "quantum pool exhausted (HTTP 503 fail-closed)"),
            Self::Unauthorized => write!(f, "unauthorized (HTTP 401 — check Bearer api_key)"),
            Self::HttpStatus(code) => write!(f, "unexpected HTTP status {code}"),
            Self::Parse(msg) => write!(f, "failed to parse qrng serve response: {msg}"),
        }
    }
}

impl std::error::Error for QrngError {}

impl From<std::io::Error> for QrngError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Cryptographic RNG backed by a local or remote `qrng serve` NIST SP 800-90C RBG3 daemon.
///
/// Implements [`rand_core::RngCore`] and [`rand_core::CryptoRng`], so it plugs directly into
/// `rsa`, `ml-kem`, `ed25519-dalek`, `x25519-dalek`, and any other Rust cryptography crate.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct QrngClient {
    #[zeroize(skip)]
    host: String,
    #[zeroize(skip)]
    port: u16,
    api_key: Option<String>,
    #[zeroize(skip)]
    timeout: Duration,
    buf: Vec<u8>,
    #[zeroize(skip)]
    pos: usize,
    #[zeroize(skip)]
    last_receipt_sha256: Option<String>,
}

impl QrngClient {
    /// Connect to a `qrng serve` instance (default `127.0.0.1:8742`).
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self::with_options(host, port, None, 1024)
    }

    /// Connect with an optional Bearer token and custom internal refill chunk size.
    pub fn with_options(
        host: impl Into<String>,
        port: u16,
        api_key: Option<String>,
        chunk_bytes: usize,
    ) -> Self {
        let cap = chunk_bytes.max(64);
        Self {
            host: host.into(),
            port,
            api_key,
            timeout: Duration::from_secs(10),
            buf: vec![0u8; cap],
            pos: cap,
            last_receipt_sha256: None,
        }
    }

    /// Configure client from `QRNG_HOST`, `QRNG_PORT`, and `QRNG_API_KEY` environment variables.
    pub fn from_env() -> Self {
        let host = std::env::var("QRNG_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = std::env::var("QRNG_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(8742);
        let api_key = std::env::var("QRNG_API_KEY").ok().filter(|s| !s.is_empty());
        Self::with_options(host, port, api_key, 1024)
    }

    /// Return the SHA-256 hash of the most recently received quantum audit receipt.
    pub fn last_receipt_sha256(&self) -> Option<&str> {
        self.last_receipt_sha256.as_deref()
    }

    /// Request a fresh RBG3 seed directly from `GET /v1/seed?bytes=<nbytes>` (forces fresh reseed).
    pub fn fetch_fresh_seed(&mut self, nbytes: usize) -> Result<Vec<u8>, QrngError> {
        let path = format!("/v1/seed?bytes={nbytes}");
        let (bytes, receipt) = self.http_get_hex_field(&path, "seed_hex", nbytes)?;
        if receipt.is_some() {
            self.last_receipt_sha256 = receipt;
        }
        Ok(bytes)
    }

    /// Fill `dest` with audited quantum-hybrid bytes, returning a typed [`QrngError`] on failure.
    pub fn fill_bytes_checked(&mut self, dest: &mut [u8]) -> Result<(), QrngError> {
        let mut written = 0;
        while written < dest.len() {
            if self.pos >= self.buf.len() {
                self.refill()?;
            }
            let avail = self.buf.len() - self.pos;
            let take = (dest.len() - written).min(avail);
            dest[written..written + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            // Immediately scrub consumed bytes from our internal RAM buffer.
            self.buf[self.pos..self.pos + take].zeroize();
            self.pos += take;
            written += take;
        }
        Ok(())
    }

    fn refill(&mut self) -> Result<(), QrngError> {
        let n = self.buf.len();
        let path = format!("/v1/random?bytes={n}&format=hex");
        let (mut fresh, receipt) = self.http_get_hex_field(&path, "value", n)?;
        self.buf.copy_from_slice(&fresh);
        fresh.zeroize();
        self.pos = 0;
        if receipt.is_some() {
            self.last_receipt_sha256 = receipt;
        }
        Ok(())
    }

    fn http_get_hex_field(
        &self,
        path: &str,
        hex_key: &str,
        expected_bytes: usize,
    ) -> Result<(Vec<u8>, Option<String>), QrngError> {
        if expected_bytes == 0 || expected_bytes > (1 << 20) {
            return Err(QrngError::Parse("requested byte count out of bounds".into()));
        }
        if self.host.contains('\r')
            || self.host.contains('\n')
            || self
                .api_key
                .as_deref()
                .is_some_and(|t| t.contains('\r') || t.contains('\n'))
        {
            return Err(QrngError::Parse("invalid CRLF characters in host or api_key".into()));
        }

        let addr = format!("{}:{}", self.host, self.port);
        let mut stream = TcpStream::connect(&addr)?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;

        let mut req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n"
        );
        if let Some(ref token) = self.api_key {
            req.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes())?;

        // Cap response size to prevent unbounded memory allocation from a malicious peer.
        let max_resp = (expected_bytes * 2 + 65_536) as u64;
        let mut raw_resp = Vec::with_capacity(expected_bytes * 2 + 1024);
        stream.take(max_resp + 1).read_to_end(&mut raw_resp)?;
        if (raw_resp.len() as u64) > max_resp {
            raw_resp.zeroize();
            return Err(QrngError::Parse("HTTP response exceeded safety cap".into()));
        }

        let resp_str = String::from_utf8(raw_resp)
            .map_err(|_| QrngError::Parse("response was not valid UTF-8".into()))?;
        let (head, body) = resp_str
            .split_once("\r\n\r\n")
            .ok_or_else(|| QrngError::Parse("missing HTTP header terminator".into()))?;

        let status_line = head.lines().next().unwrap_or("");
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| QrngError::Parse(format!("bad status line: {status_line}")))?;

        match status_code {
            200 => {}
            503 => return Err(QrngError::PoolExhausted),
            401 => return Err(QrngError::Unauthorized),
            other => return Err(QrngError::HttpStatus(other)),
        }

        let hex_val = extract_json_string(body, hex_key)
            .ok_or_else(|| QrngError::Parse(format!("missing JSON field '{hex_key}'")))?;
        let receipt = extract_json_string(body, "receipt_sha256");
        let bytes = decode_hex(&hex_val, expected_bytes)?;
        Ok((bytes, receipt))
    }
}

impl RngCore for QrngClient {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        let v = u32::from_le_bytes(b);
        b.zeroize();
        v
    }

    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        let v = u64::from_le_bytes(b);
        b.zeroize();
        v
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.try_fill_bytes(dest)
            .expect("qrng-fwht QEaaS entropy request failed (fail-closed)")
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RandError> {
        self.fill_bytes_checked(dest).map_err(RandError::new)
    }
}

impl CryptoRng for QrngClient {}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = json.find(&needle)? + needle.len();
    let rest = json[start..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn decode_hex(hex: &str, expected_bytes: usize) -> Result<Vec<u8>, QrngError> {
    if hex.len() != expected_bytes * 2 {
        return Err(QrngError::Parse(format!(
            "expected {} hex chars, got {}",
            expected_bytes * 2,
            hex.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_bytes);
    let raw = hex.as_bytes();
    for i in 0..expected_bytes {
        let hi = hex_nibble(raw[2 * i])?;
        let lo = hex_nibble(raw[2 * i + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, QrngError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(10 + b - b'a'),
        b'A'..=b'F' => Ok(10 + b - b'A'),
        _ => Err(QrngError::Parse("invalid hex character".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn fetches_bytes_and_receipt_and_handles_503_fail_closed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let handle = thread::spawn(move || {
            // Request 1: 200 OK with 64 bytes hex
            if let Ok((mut s, _)) = listener.accept() {
                let mut req_buf = [0u8; 512];
                let _ = s.read(&mut req_buf);
                let hex64 = "ab".repeat(64);
                let body = format!(
                    r#"{{"value":"{hex64}","receipt_sha256":"deadbeef1234567890"}}"#
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                s.write_all(resp.as_bytes()).unwrap();
            }
            // Request 2: 503 fail-closed
            if let Ok((mut s, _)) = listener.accept() {
                let mut req_buf = [0u8; 512];
                let _ = s.read(&mut req_buf);
                let body = r#"{"error":"quantum_pool_exhausted"}"#;
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                s.write_all(resp.as_bytes()).unwrap();
            }
        });

        let mut rng = QrngClient::with_options("127.0.0.1", port, None, 64);
        let mut out = [0u8; 32];
        rng.try_fill_bytes(&mut out).unwrap();
        assert_eq!(out, [0xab; 32]);
        assert_eq!(rng.last_receipt_sha256(), Some("deadbeef1234567890"));

        // Drain remaining 32 bytes from buffer without hitting network
        let mut out2 = [0u8; 32];
        rng.try_fill_bytes(&mut out2).unwrap();
        assert_eq!(out2, [0xab; 32]);

        // Next refill hits the 503 response -> must fail closed!
        let err = rng.fill_bytes_checked(&mut out).unwrap_err();
        assert!(matches!(err, QrngError::PoolExhausted));

        handle.join().unwrap();
    }

    #[test]
    fn rejects_crlf_injection_in_api_key_or_host() {
        let mut rng = QrngClient::with_options(
            "127.0.0.1",
            8742,
            Some("bad\r\nX-Injected: yes".to_string()),
            64,
        );
        let mut out = [0u8; 16];
        let err = rng.fill_bytes_checked(&mut out).unwrap_err();
        assert!(matches!(err, QrngError::Parse(_)));
    }
}

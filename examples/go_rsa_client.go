// Production Go integration: plug `qrng serve` directly into Go's constant-time
// standard library `crypto/rsa.GenerateKey(qrngReader, 4096)` via `io.Reader`!
//
// Why Go? Go's `crypto/rsa`, `crypto/ecdsa`, `crypto/ed25519`, and `crypto/tls`
// natively accept any `io.Reader` as their entropy source while preserving Go's
// battle-tested constant-time cryptographic implementation.
//
// Run:
//   1. Start the daemon: qrng serve --pool ~/.qrng_fwht/default.qpool.json
//   2. Run this file:    go run examples/go_rsa_client.go

package main

import (
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/hex"
	"encoding/pem"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"
)

// QEaaSReader implements `io.Reader` backed by a local fail-closed `qrng serve` daemon.
type QEaaSReader struct {
	BaseURL string
	APIKey  string
	Client  *http.Client
	buf     []byte
}

func NewQEaaSReader(baseURL, apiKey string) *QEaaSReader {
	return &QEaaSReader{
		BaseURL: baseURL,
		APIKey:  apiKey,
		Client:  &http.Client{Timeout: 10 * time.Second},
	}
}

func (q *QEaaSReader) refill(minBytes int) error {
	chunk := 4096
	if minBytes > chunk {
		chunk = minBytes
	}
	if chunk > 65536 {
		chunk = 65536
	}
	url := fmt.Sprintf("%s/v1/random?bytes=%d&format=raw", q.BaseURL, chunk)
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return err
	}
	if q.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+q.APIKey)
	}
	resp, err := q.Client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusServiceUnavailable {
		return fmt.Errorf("qrng-fwht fail-closed (HTTP 503): quantum pool exhausted — run `qrng harvest`")
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("qrng-fwht HTTP %d", resp.StatusCode)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	q.buf = append(q.buf, data...)
	return nil
}

func (q *QEaaSReader) Read(p []byte) (int, error) {
	if len(q.buf) < len(p) {
		if err := q.refill(len(p) - len(q.buf)); err != nil {
			return 0, err
		}
	}
	n := copy(p, q.buf)
	q.buf = q.buf[n:]
	return n, nil
}

func main() {
	baseURL := os.Getenv("QRNG_URL")
	if baseURL == "" {
		baseURL = "http://127.0.0.1:8742"
	}
	qrng := NewQEaaSReader(baseURL, os.Getenv("QRNG_API_KEY"))

	fmt.Printf("Generating constant-time Go RSA-2048 key seeded directly from %s...\n", baseURL)
	t0 := time.Now()
	privKey, err := rsa.GenerateKey(qrng, 2048)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	if err := privKey.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "RSA validation failed: %v\n", err)
		os.Exit(1)
	}

	pubDER, _ := x509.MarshalPKIXPublicKey(&privKey.PublicKey)
	fp := sha256.Sum256(pubDER)
	pubPEM := pem.EncodeToMemory(&pem.Block{Type: "PUBLIC KEY", Bytes: pubDER})

	fmt.Printf("Generated & validated RSA-2048 in %v\n", time.Since(t0).Round(time.Millisecond))
	fmt.Printf("Public Key SHA-256: %s\n", hex.EncodeToString(fp[:]))
	fmt.Printf("%s", string(pubPEM[:120]))
	fmt.Println("...")
}

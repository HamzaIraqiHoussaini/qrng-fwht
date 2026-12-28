CC ?= cc
CFLAGS ?= -std=c11 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -O2 -Wall -Wextra -Werror
OPENSSL_CFLAGS := $(shell pkg-config --cflags openssl 2>/dev/null)
OPENSSL_LIBS := $(shell pkg-config --libs openssl 2>/dev/null)

all: example_basic

example_basic: example_basic.c qrng_fwht.h
	$(CC) $(CFLAGS) example_basic.c -o example_basic

example_openssl_rsa: example_openssl_rsa.c qrng_fwht.h
	$(CC) $(CFLAGS) $(OPENSSL_CFLAGS) example_openssl_rsa.c $(OPENSSL_LIBS) -o example_openssl_rsa

clean:
	rm -f example_basic example_openssl_rsa

.PHONY: all clean

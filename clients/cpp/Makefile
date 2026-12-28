CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror

all: example_monte_carlo

example_monte_carlo: example_monte_carlo.cpp qrng_fwht.hpp ../c/qrng_fwht.h
	$(CXX) $(CXXFLAGS) example_monte_carlo.cpp -o example_monte_carlo

clean:
	rm -f example_monte_carlo

.PHONY: all clean

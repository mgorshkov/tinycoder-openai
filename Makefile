#
# ⚡ TinyCoder AI
#
# Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

GO ?= go
BIN_DIR := build/bin
BIN := $(BIN_DIR)/tinycoder-openai

.PHONY: all build native native-cuda native-cpu stub test vet fmt run clean deploy deploy-dry

all: build

## build: native-engine binary (CUDA on by default)
build: native

## stub: stub-engine binary (no native deps; dev/tests)
stub:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 $(GO) build -tags tinycoder_stub -o $(BIN) ./cmd/tinycoder-openai

## native: native build (CUDA on by default)
native:
	./scripts/build.sh

## native-cuda: native build with CUDA GPU offload
native-cuda:
	./scripts/build.sh --cuda

## native-cpu: native build, CPU only
native-cpu:
	./scripts/build.sh --cpu

## test: run the Go test suite (stub engine; no native toolchain needed)
test:
	$(GO) test -tags tinycoder_stub ./...

## vet: static analysis (stub engine; no native toolchain needed)
vet:
	$(GO) vet -tags tinycoder_stub ./...

## fmt: format Go sources
fmt:
	gofmt -w .

## run: run the native server on the configured listen address (loopback by default)
run: native
	$(BIN)

## deploy: install build artifacts to the paths in deploy/deploy.config.json (needs root)
deploy:
	./scripts/deploy.sh

## deploy-dry: show what deploy would do without changing anything
deploy-dry:
	./scripts/deploy.sh --dry-run

## clean: remove build artifacts
clean:
	rm -rf build

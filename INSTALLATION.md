# Installation Guide

## Prerequisites

- **Rust 1.75 or higher**
- **protobuf-compiler** (for building dependencies)
- **ONNX Runtime** (automatically downloaded, or manually installed)

## Step 1: Install System Dependencies

### Ubuntu/Debian

```bash
sudo apt-get update
sudo apt-get install -y protobuf-compiler
```

### macOS

```bash
brew install protobuf
```

### Windows

Download and install protoc from: https://github.com/protocolbuffers/protobuf/releases

## Step 2: Install code-grapher

### From Source

```bash
git clone https://github.com/QRpeachKZ/code-grapher
cd code-grapher
cargo build --release
```

The binary will be available at `target/release/code-grapher`.

### From crates.io (once published)

```bash
cargo install code-grapher
```

## Step 3: Download Embedding Model

The ONNX Runtime library will be automatically downloaded during the first build. If you encounter network issues, you can manually download it:

### Manual ONNX Runtime Installation

If automatic download fails (e.g., due to network issues):

1. Download ONNX Runtime from: https://github.com/microsoft/onnxruntime/releases
2. Extract to a directory
3. Set the `ORT_LIB_LOCATION` environment variable:

```bash
export ORT_LIB_LOCATION=/path/to/onnxruntime/lib
```

Then rebuild:

```bash
cargo build --release
```

### Download BGE-Small Model

The `bge-small-en-v1.5` model files need to be downloaded separately:

```bash
mkdir -p ~/.local/share/code-grapher/models/bge-small-en-v1.5
cd ~/.local/share/code-grapher/models/bge-small-en-v1.5

# Download the ONNX model
wget https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/onnx/model.onnx

# Download the tokenizer
wget https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json
```

Or use the HuggingFace CLI:

```bash
pip install huggingface_hub
huggingface-cli download BAAI/bge-small-en-v1.5 onnx/model.onnx tokenizer.json \
  --local-dir ~/.local/share/code-grapher/models/bge-small-en-v1.5
```

## Verification

Verify the installation:

```bash
code-grapher --version
```

## Troubleshooting

### Build Fails with "protoc not found"

Install protobuf-compiler as shown in Step 1.

### Build Fails with ONNX Runtime Download Error

Manually install ONNX Runtime as described in Step 3.

### "Model files not found" Error

Download the BGE model as described in Step 3.

### Slow Indexing

Ensure you have at least 2GB of RAM available. The embedding model requires memory for inference.

## Next Steps

Once installed, see the [README.md](README.md) for usage instructions.

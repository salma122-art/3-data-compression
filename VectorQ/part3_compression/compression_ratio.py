
from pathlib import Path


def calculate_compression_ratio(
    original_bits,
    codebook_path,
    binary_path
):
    """Calculate compression ratio including codebook and metadata."""

    if original_bits <= 0:
        raise ValueError("Original size must be positive.")

    codebook_size = Path(codebook_path).stat().st_size
    binary_size = Path(binary_path).stat().st_size

    compressed_bits = (codebook_size + binary_size) * 8

    if compressed_bits == 0:
        raise ValueError("Compressed size cannot be zero.")

    return original_bits / compressed_bits

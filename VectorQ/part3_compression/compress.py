
from pathlib import Path

from part2_codebook.codebook import encode_vectors

from .binary_stream import encode_indices
from .file_manager import save_compressed_files
from .compression_ratio import calculate_compression_ratio


def compress_image(
    vectors,
    codebook,
    metadata,
    output_dir="compressed",
    base_name="compressed_image"
):
    """Compress image vectors and save the compressed files."""

    indices = encode_vectors(vectors, codebook)

    binary_data, bits_per_index = encode_indices(
        indices,
        len(codebook)
    )

    codebook_path, binary_path = save_compressed_files(
        codebook=codebook,
        metadata=metadata,
        num_indices=len(indices),
        bits_per_index=bits_per_index,
        binary_data=binary_data,
        output_dir=output_dir,
        base_name=base_name
    )

    original_bits = (
        metadata.original_height *
        metadata.original_width *
        8
    )

    ratio = calculate_compression_ratio(
        original_bits,
        codebook_path,
        binary_path
    )

    return {
        "indices": indices,
        "codebook_path": codebook_path,
        "binary_path": binary_path,
        "bits_per_index": bits_per_index,
        "compression_ratio": ratio
    }


from pathlib import Path

from part2_codebook.codebook import decode_indices
from part1_preprocessing.pipeline import reconstruct_original

from .binary_stream import decode_indices as decode_binary_stream
from .file_manager import load_compressed_files


def decompress_image(codebook_path, binary_path):
    """Decompress an image from its saved codebook and binary stream."""

    (
        codebook,
        metadata,
        num_indices,
        bits_per_index,
        binary_data
    ) = load_compressed_files(codebook_path, binary_path)

    indices = decode_binary_stream(
        binary_data,
        num_indices,
        bits_per_index
    )

    vectors = decode_indices(indices, codebook)

    image = reconstruct_original(vectors, metadata)

    return image

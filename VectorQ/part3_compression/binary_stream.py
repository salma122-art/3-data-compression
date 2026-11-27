
import math
import numpy as np


def calculate_bits_per_index(codebook_size):
    if codebook_size < 1:
        raise ValueError("Codebook size must be at least 1.")

    return max(1, math.ceil(math.log2(codebook_size)))


def encode_indices(indices, codebook_size):
    indices = np.asarray(indices, dtype=np.int64)

    if indices.ndim != 1:
        raise ValueError("Indices must be a 1D array.")

    if codebook_size < 1:
        raise ValueError("Codebook size must be at least 1.")

    if np.any(indices < 0) or np.any(indices >= codebook_size):
        raise ValueError("Invalid codebook index.")

    bits_per_index = calculate_bits_per_index(codebook_size)

    binary_string = "".join(
        format(int(index), f"0{bits_per_index}b")
        for index in indices
    )

    padding_bits = (8 - len(binary_string) % 8) % 8
    binary_string += "0" * padding_bits

    if binary_string:
        binary_data = int(binary_string, 2).to_bytes(
            len(binary_string) // 8,
            byteorder="big"
        )
    else:
        binary_data = b""

    return binary_data, bits_per_index


def decode_indices(binary_data, num_indices, bits_per_index):
    """Convert a packed binary stream back into codebook indices."""
    if num_indices < 0 or bits_per_index < 1:
        raise ValueError("Invalid decoding parameters.")

    total_bits = num_indices * bits_per_index
    available_bits = len(binary_data) * 8

    if total_bits > available_bits:
        raise ValueError("Binary stream is too short.")

    if total_bits == 0:
        return np.array([], dtype=np.int64)

    binary_string = "".join(
        format(byte, "08b") for byte in binary_data
    )

    binary_string = binary_string[:total_bits]

    indices = [
        int(
            binary_string[i:i + bits_per_index],
            2
        )
        for i in range(0, total_bits, bits_per_index)
    ]

    return np.asarray(indices, dtype=np.int64)

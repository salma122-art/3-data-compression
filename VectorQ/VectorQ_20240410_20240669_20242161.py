from pathlib import Path
from dataclasses import dataclass
import json
import math

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Output configuration
OUTPUT_DIR = Path(__file__).resolve().parent / "compressed"
BASE_NAME = "compressed_image"

CODEBOOK_PATH = OUTPUT_DIR / f"{BASE_NAME}_codebook.json"
BINARY_PATH = OUTPUT_DIR / f"{BASE_NAME}.bin"

def load_image(image_path: str | Path) -> np.ndarray:
    """Read an image from disk and return a grayscale uint8 array of shape (H, W)."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as image:
        grayscale = image.convert("L")
        pixels = np.asarray(grayscale, dtype=np.uint8)

    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError(f"Could not read a usable image from: {path}")
    return pixels

    
def padding_amounts(height: int, width: int, block_height: int, block_width: int) -> tuple[int, int]:
    """Return (pad_bottom, pad_right) needed for non-overlapping blocks."""
    pad_bottom = (block_height - (height % block_height)) % block_height
    pad_right = (block_width - (width % block_width)) % block_width
    return pad_bottom, pad_right


def pad_to_block_size(
    image: np.ndarray,
    block_height: int,
    block_width: int,
    pad_value: int = 0,
) -> tuple[np.ndarray, int, int]:
    """Pad on the bottom and right. Returns (padded_image, pad_bottom, pad_right)."""
    height, width = image.shape
    pad_bottom, pad_right = padding_amounts(height, width, block_height, block_width)
    if pad_bottom == 0 and pad_right == 0:
        return image, 0, 0

    padded = np.pad(
        image,
        ((0, pad_bottom), (0, pad_right)),
        mode="constant",
        constant_values=pad_value,
    )
    return padded, pad_bottom, pad_right


def remove_padding(image: np.ndarray, original_height: int, original_width: int) -> np.ndarray:
    """Drop padding added on the bottom and right, restoring the original size."""
    if original_height <= 0 or original_width <= 0:
        raise ValueError("Original dimensions must be positive.")
    if original_height > image.shape[0] or original_width > image.shape[1]:
        raise ValueError("Original dimensions are larger than the padded image.")
    return image[:original_height, :original_width]


@dataclass(frozen=True)
class ImageMetadata:
    """Sizes Member 2 and decompression need, including how to drop padding."""

    original_height: int
    original_width: int
    padded_height: int
    padded_width: int
    block_height: int
    block_width: int
    pad_bottom: int
    pad_right: int
    pad_value: int
    num_blocks_vertical: int
    num_blocks_horizontal: int

    @property
    def num_blocks(self) -> int:
        return self.num_blocks_vertical * self.num_blocks_horizontal

    @property
    def vector_length(self) -> int:
        return self.block_height * self.block_width

    def as_dict(self) -> dict:
        return {
            "original_height": self.original_height,
            "original_width": self.original_width,
            "padded_height": self.padded_height,
            "padded_width": self.padded_width,
            "block_height": self.block_height,
            "block_width": self.block_width,
            "pad_bottom": self.pad_bottom,
            "pad_right": self.pad_right,
            "pad_value": self.pad_value,
            "num_blocks_vertical": self.num_blocks_vertical,
            "num_blocks_horizontal": self.num_blocks_horizontal,
            "num_blocks": self.num_blocks,
            "vector_length": self.vector_length,
        }


def blocks_to_vectors(padded_image: np.ndarray, block_height: int, block_width: int) -> np.ndarray:
    """Return vectors of shape (num_blocks, block_height * block_width), row-major blocks."""
    height, width = padded_image.shape
    if height % block_height != 0 or width % block_width != 0:
        raise ValueError("Image dimensions must be divisible by the block size before vectorizing.")

    rows = height // block_height
    cols = width // block_width
    blocks = padded_image.reshape(rows, block_height, cols, block_width)
    ordered = blocks.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(ordered.reshape(rows * cols, block_height * block_width))


def vectors_to_image(vectors: np.ndarray, metadata: ImageMetadata) -> np.ndarray:
    """Rebuild the padded image from vectors. Block order matches blocks_to_vectors."""
    expected = (metadata.num_blocks, metadata.vector_length)
    if vectors.shape != expected:
        raise ValueError(f"Expected vectors of shape {expected}, got {vectors.shape}.")

    rows = metadata.num_blocks_vertical
    cols = metadata.num_blocks_horizontal
    block_height = metadata.block_height
    block_width = metadata.block_width
    blocks = vectors.reshape(rows, cols, block_height, block_width)
    ordered = blocks.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(
        ordered.reshape(metadata.padded_height, metadata.padded_width)
    )


@dataclass(frozen=True)
class PreprocessResult:
    vectors: np.ndarray
    metadata: ImageMetadata


def preprocess_image(image_path, block_size, pad_value=0):
    image = load_image(image_path)

    if isinstance(block_size, int):
        block_height = block_width = block_size
    else:
        block_height, block_width = block_size

    padded_image, pad_bottom, pad_right = pad_to_block_size(
        image,
        block_height,
        block_width,
        pad_value
    )

    padded_height, padded_width = padded_image.shape

    num_blocks_vertical = padded_height // block_height
    num_blocks_horizontal = padded_width // block_width

    metadata = ImageMetadata(
        original_height=image.shape[0],
        original_width=image.shape[1],
        padded_height=padded_height,
        padded_width=padded_width,
        block_height=block_height,
        block_width=block_width,
        pad_bottom=pad_bottom,
        pad_right=pad_right,
        pad_value=pad_value,
        num_blocks_vertical=num_blocks_vertical,
        num_blocks_horizontal=num_blocks_horizontal
    )

    vectors = blocks_to_vectors(
        padded_image,
        block_height,
        block_width
    )

    return PreprocessResult(vectors, metadata)


def reconstruct_original(vectors, metadata):
    padded_image = vectors_to_image(vectors, metadata)

    return remove_padding(
        padded_image,
        metadata.original_height,
        metadata.original_width
    )


# Part#2

def euclidean_distance(vector1, vector2):
    """
    Calculate Euclidean distance between two vectors.
    """

    vector1 = np.asarray(vector1, dtype=np.float64)
    vector2 = np.asarray(vector2, dtype=np.float64)

    if vector1.shape != vector2.shape:
        raise ValueError("Both vectors must have the same dimensions.")

    return np.sqrt(np.sum((vector1 - vector2) ** 2))


def calculate_distance_matrix(vectors, codebook):
    """
    Calculate squared Euclidean distances between
    all input vectors and all codebook vectors.

    Returns:
        Distance matrix with shape (N, K).
    """

    vectors = np.asarray(vectors, dtype=np.float64)
    codebook = np.asarray(codebook, dtype=np.float64)

    if vectors.ndim != 2 or codebook.ndim != 2:
        raise ValueError("Vectors and codebook must be 2D arrays.")

    if vectors.shape[1] != codebook.shape[1]:
        raise ValueError("Vector dimensions must match.")

    if len(vectors) == 0 or len(codebook) == 0:
        raise ValueError("Vectors and codebook cannot be empty.")

    if not np.all(np.isfinite(vectors)) or not np.all(np.isfinite(codebook)):
        raise ValueError("Vectors must contain finite numeric values.")

    # Squared Euclidean Distance
    vector_norms = np.sum(vectors ** 2, axis=1, keepdims=True)
    codebook_norms = np.sum(codebook ** 2, axis=1)

    distances = (
        vector_norms
        + codebook_norms
        - 2 * np.dot(vectors, codebook.T)
    )

    return np.maximum(distances, 0.0)


def find_nearest_codewords(vectors, codebook):
    """
    Find the nearest codebook vector for each input vector.

    Returns:
        Array of nearest codebook indices.
    """

    distances = calculate_distance_matrix(vectors, codebook)

    nearest_indices = np.argmin(distances, axis=1)

    return nearest_indices


def initialize_codebook(vectors):
    """
    Initialize the codebook using the mean of all input vectors.
    """
    vectors = np.asarray(vectors, dtype=np.float64)

    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Vectors must be a non-empty 2D array.")

    initial_centroid = np.mean(vectors, axis=0)

    return initial_centroid.reshape(1, -1)


def split_codebook(codebook, epsilon=0.01):
    """
    Split each codeword into two codewords.
    """
    codebook = np.asarray(codebook, dtype=np.float64)

    codebook_plus = codebook * (1 + epsilon)
    codebook_minus = codebook * (1 - epsilon)

    return np.vstack((codebook_plus, codebook_minus))


def update_codebook(vectors, codebook, tolerance=1e-5, max_iterations=100):
    """
    Update codebook centroids using the Lloyd algorithm.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    codebook = np.asarray(codebook, dtype=np.float64)

    for _ in range(max_iterations):
        indices = find_nearest_codewords(vectors, codebook)

        new_codebook = codebook.copy()

        for i in range(len(codebook)):
            assigned_vectors = vectors[indices == i]

            if len(assigned_vectors) > 0:
                new_codebook[i] = np.mean(assigned_vectors, axis=0)

        difference = np.linalg.norm(new_codebook - codebook)

        codebook = new_codebook

        if difference < tolerance:
            break

    return codebook


def generate_codebook(vectors, codebook_size, epsilon=0.01,
                      tolerance=1e-5, max_iterations=100):
    """
    Generate a codebook using the LBG algorithm.

    Args:
        vectors: Input vectors, shape (N, vector_length).
        codebook_size: Desired number of codewords (must be a power of 2).
        epsilon: Splitting factor.
        tolerance: Convergence threshold.
        max_iterations: Maximum iterations for centroid updates.

    Returns:
        NumPy array containing the generated codebook.
    """
    vectors = np.asarray(vectors, dtype=np.float64)

    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Vectors must be a non-empty 2D array.")

    if not isinstance(codebook_size, (int, np.integer)):
        raise ValueError("Codebook size must be an integer.")

    if codebook_size < 1:
        raise ValueError("Codebook size must be at least 1.")

    if codebook_size & (codebook_size - 1):
        raise ValueError("Codebook size must be a power of 2.")

    if codebook_size > len(vectors):
        raise ValueError("Codebook size cannot exceed the number of vectors.")

    if not np.all(np.isfinite(vectors)):
        raise ValueError("Vectors must contain finite values.")

    codebook = initialize_codebook(vectors)

    while len(codebook) < codebook_size:
        codebook = split_codebook(codebook, epsilon)
        codebook = update_codebook(
            vectors,
            codebook,
            tolerance,
            max_iterations
        )

    return codebook


def encode_vectors(vectors, codebook):
    """
    Encode each input vector by its nearest codeword index.

    Returns:
        Array of codeword indices.
    """
    return find_nearest_codewords(vectors, codebook)


def decode_indices(indices, codebook):
    """
    Reconstruct vectors from their codebook indices.
    """
    indices = np.asarray(indices, dtype=np.int64)
    codebook = np.asarray(codebook, dtype=np.float64)

    if codebook.ndim != 2 or len(codebook) == 0:
        raise ValueError("Codebook must be a non-empty 2D array.")

    if indices.ndim != 1:
        raise ValueError("Indices must be a 1D array.")

    if np.any(indices < 0) or np.any(indices >= len(codebook)):
        raise ValueError("Invalid codebook index.")

    return codebook[indices]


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


def decode_binary_stream(binary_data, num_indices, bits_per_index):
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


def save_compressed_files(
    codebook,
    metadata,
    num_indices,
    bits_per_index,
    binary_data,
    output_dir,
    base_name="compressed_image"
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    codebook_path = output_dir / f"{base_name}_codebook.json"
    binary_path = output_dir / f"{base_name}.bin"

    codebook_data = {
        "codebook": np.asarray(codebook, dtype=float).tolist(),
        "metadata": metadata.as_dict(),
        "num_indices": int(num_indices),
        "bits_per_index": int(bits_per_index)
    }

    with open(codebook_path, "w", encoding="utf-8") as file:
        json.dump(codebook_data, file, indent=4)

    with open(binary_path, "wb") as file:
        file.write(binary_data)

    return codebook_path, binary_path


def load_compressed_files(codebook_path, binary_path):
    with open(codebook_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    codebook = np.asarray(data["codebook"], dtype=np.float64)

    metadata_data = data["metadata"]

    metadata = ImageMetadata(
        original_height=metadata_data["original_height"],
        original_width=metadata_data["original_width"],
        padded_height=metadata_data["padded_height"],
        padded_width=metadata_data["padded_width"],
        block_height=metadata_data["block_height"],
        block_width=metadata_data["block_width"],
        pad_bottom=metadata_data["pad_bottom"],
        pad_right=metadata_data["pad_right"],
        pad_value=metadata_data["pad_value"],
        num_blocks_vertical=metadata_data["num_blocks_vertical"],
        num_blocks_horizontal=metadata_data["num_blocks_horizontal"]
    )

    with open(binary_path, "rb") as file:
        binary_data = file.read()

    num_indices = data["num_indices"]
    bits_per_index = data["bits_per_index"]

    return codebook, metadata, num_indices, bits_per_index, binary_data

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


def decompress_image(codebook_path, binary_path):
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




def main():
    while True:
        print("\n========== Vector Quantization ==========")
        print("1. Compress Image")
        print("2. Decompress Image")
        print("3. Exit")
        print("==========================================")

        choice = input("Choose an operation: ").strip()

        # Compression
        if choice == "1":
            try:
                image_path = input("Enter image path: ").strip()

                block_size = int(input("Enter block size: "))
                codebook_size = int(input("Enter codebook size: "))

                print("\nStarting preprocessing...")

                result = preprocess_image(
                    image_path=image_path,
                    block_size=block_size
                )

                vectors = result.vectors
                metadata = result.metadata

                print("Preprocessing completed!")

                print("\nGenerating codebook...")

                codebook = generate_codebook(
                    vectors,
                    codebook_size=codebook_size
                )

                print("Codebook generated!")

                print("\nCompressing image...")

                compression_result = compress_image(
                    vectors,
                    codebook,
                    metadata,
                    output_dir=OUTPUT_DIR,
                    base_name=BASE_NAME
                )

                print("\nCompression completed!")
                print("Codebook file:", compression_result["codebook_path"])
                print("Binary file:", compression_result["binary_path"])
                print("Bits per index:", compression_result["bits_per_index"])
                print("Compression Ratio:", compression_result["compression_ratio"])

            except (ValueError, FileNotFoundError, OSError) as error:
                print("\nCompression failed:", error)

        # Decompression
        elif choice == "2":
            try:
                print("\nDecompressing image...")

                if not CODEBOOK_PATH.is_file():
                    raise FileNotFoundError(
                        f"Codebook file not found: {CODEBOOK_PATH}\n"
                        "Please compress an image first."
                    )

                if not BINARY_PATH.is_file():
                    raise FileNotFoundError(
                        f"Binary file not found: {BINARY_PATH}"
                    )

                reconstructed_image = decompress_image(
                    CODEBOOK_PATH,
                    BINARY_PATH
                )

                output_path = OUTPUT_DIR / "reconstructed.png"

                reconstructed_image = np.clip(
                    reconstructed_image,
                    0,
                    255
                ).astype(np.uint8)

                Image.fromarray(reconstructed_image).save(output_path)

                print("\nDecompression completed!")
                print("Reconstructed image:", output_path)

                plt.imshow(reconstructed_image, cmap="gray")
                plt.title("Reconstructed Image")
                plt.axis("off")
                plt.show()

            except (ValueError, FileNotFoundError, OSError, KeyError) as error:
                print("\nDecompression failed:", error)

        # Exit
        elif choice == "3":
            print("Program terminated.")
            break

        else:
            print("Invalid choice. Please choose 1, 2, or 3.")


if __name__ == "__main__":
    main()

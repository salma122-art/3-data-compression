
import numpy as np

from part1_preprocessing.pipeline import preprocess_image
from part2_codebook.codebook import (
    generate_codebook,
    encode_vectors,
    decode_indices
)


# Configuration
IMAGE_PATH = "samples/sample.png"
BLOCK_SIZE = 2
CODEBOOK_SIZE = 4


def test_part2_with_part1():

    print("=" * 50)
    print("PART 1 + PART 2 INTEGRATION TEST")
    print("=" * 50)

    # Step 1: Preprocess image
    print("\n[1] Preprocessing image...")

    result = preprocess_image(IMAGE_PATH, BLOCK_SIZE)

    vectors = result.vectors
    metadata = result.metadata

    print("Number of vectors:", len(vectors))
    print("Vector length:", metadata.vector_length)
    print("Original image size:",
          metadata.original_height, "x", metadata.original_width)

    # Step 2: Generate codebook
    print("\n[2] Generating codebook...")

    codebook = generate_codebook(
        vectors,
        codebook_size=CODEBOOK_SIZE
    )

    print("Codebook shape:", codebook.shape)
    print("Generated Codebook:")
    print(codebook)

    # Step 3: Encode vectors
    print("\n[3] Encoding vectors...")

    indices = encode_vectors(vectors, codebook)

    bits_per_index = int(np.ceil(np.log2(len(codebook))))

    print("Encoded indices:", indices)
    print("Number of indices:", len(indices))
    print("Bits per index:", bits_per_index)

    # Step 4: Decode indices
    print("\n[4] Decoding indices...")

    reconstructed_vectors = decode_indices(indices, codebook)

    print("Reconstructed vectors shape:",
          reconstructed_vectors.shape)

    # Step 5: Verify results
    print("\n[5] Verifying results...")

    assert codebook.shape == (CODEBOOK_SIZE, metadata.vector_length)
    assert indices.shape == (len(vectors),)
    assert reconstructed_vectors.shape == vectors.shape

    assert np.all(indices >= 0)
    assert np.all(indices < CODEBOOK_SIZE)

    print("All integration tests passed!")

    print("\n" + "=" * 50)
    print("PART 1 + PART 2 SUCCESS")
    print("=" * 50)


if __name__ == "__main__":
    test_part2_with_part1()


import numpy as np

from part2_codebook.codebook import (
    generate_codebook,
    encode_vectors,
    decode_indices
)

vectors = np.array([
    [10, 20],
    [11, 21],
    [12, 22],
    [100, 110],
    [101, 111],
    [102, 112],
    [50, 60],
    [51, 61]
])

codebook = generate_codebook(vectors, codebook_size=4)

indices = encode_vectors(vectors, codebook)

reconstructed_vectors = decode_indices(indices, codebook)

print("Generated Codebook:")
print(codebook)

print("\nEncoded Indices:")
print(indices)

print("\nReconstructed Vectors:")
print(reconstructed_vectors)

print("\nCodebook Shape:", codebook.shape)
print("Indices Shape:", indices.shape)

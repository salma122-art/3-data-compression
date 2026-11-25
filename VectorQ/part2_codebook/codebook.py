
import numpy as np

from part2_codebook.distance import find_nearest_codewords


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

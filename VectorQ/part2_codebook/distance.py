
import numpy as np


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

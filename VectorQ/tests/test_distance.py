
import numpy as np

from part2_codebook.distance import (
    euclidean_distance,
    calculate_distance_matrix,
    find_nearest_codewords
)

vectors = np.array([
    [10, 20],
    [100, 110],
    [11, 21]
])

codebook = np.array([
    [12, 22],
    [100, 110],
    [50, 50]
])

print("Distance:")
print(euclidean_distance(vectors[0], codebook[0]))

print("\nDistance Matrix:")
print(calculate_distance_matrix(vectors, codebook))

print("\nNearest Codebook Indices:")
print(find_nearest_codewords(vectors, codebook))


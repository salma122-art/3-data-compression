
from part1_preprocessing.pipeline import preprocess_image
from part1_preprocessing.image_reader import load_image

from part2_codebook.codebook import generate_codebook

from part3_compression.compress import compress_image
from part3_compression.decompress import decompress_image

import matplotlib.pyplot as plt


# Image path
image_path = "samples/sample.png"


# 1. Preprocessing
result = preprocess_image(
    image_path=image_path,
    block_size=2
)

vectors = result.vectors
metadata = result.metadata


# 2. Generate Codebook
codebook = generate_codebook(
    vectors,
    codebook_size=16
)


# 3. Compression
compression_result = compress_image(
    vectors,
    codebook,
    metadata,
    output_dir="compressed",
    base_name="test_image"
)

print("Compression completed!")
print("Codebook:", compression_result["codebook_path"])
print("Binary:", compression_result["binary_path"])
print("Bits per index:", compression_result["bits_per_index"])
print("Compression Ratio:", compression_result["compression_ratio"])


# 4. Decompression
reconstructed_image = decompress_image(
    compression_result["codebook_path"],
    compression_result["binary_path"]
)

print("Decompression completed!")


# 5. Display Images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(load_image(image_path), cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(reconstructed_image, cmap="gray")
plt.title("Reconstructed Image")
plt.axis("off")

plt.show()

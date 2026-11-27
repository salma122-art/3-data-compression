
import json
from pathlib import Path

import numpy as np

from part1_preprocessing.vectorizer import ImageMetadata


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

from collections.abc import Iterator
from typing import override
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2  # pyright: ignore[reportMissingTypeStubs]

from pathlib import Path
from PIL import Image


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (IOError, SyntaxError):
        return False


class CheburashkaDataset(Dataset[torch.Tensor]):
    def __init__(
        self,
        data_root: str,
        transform: v2.Compose | None = None,
    ) -> None:
        paths: Iterator[Path] = Path(data_root).glob("*.png")
        self.image_paths: list[Path] = []

        for path in paths:
            self.image_paths.append(path)

        self.transform: v2.Compose | None = transform

        if self.transform is None:
            self.transform = v2.Compose(
                [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]  # pyright: ignore[reportPrivateImportUsage]
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    @override
    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.image_paths[index]

        with Image.open(path, "r") as image:
            img = image.convert("RGB")

            if self.transform is None:
                raise ValueError("Transform cannot be None")

            transformed = self.transform(img)  # pyright: ignore[reportAny]
            if not isinstance(transformed, torch.Tensor):
                raise TypeError(
                    f"Transform returned {type(transformed)}, but torch.Tensor was expected."  # pyright: ignore[reportAny]
                )
        return transformed

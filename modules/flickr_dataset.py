from pathlib import Path
from typing import Any, Callable, Optional

from torchvision.datasets import VisionDataset
from torchvision.datasets.folder import default_loader


class FlickrDataset(VisionDataset):
    """Dataset for the standard Flickr image-caption annotation format.

    Each annotation line is expected to look like::

        <image filename>,<caption>

    The file has no header row. The dataset exposes every image once per
    caption, so ``dataset[N]`` returns the image at position ``N // 5`` with
    its description at position ``N % 5``.
    """

    CAPTIONS_PER_IMAGE = 5 # TODO

    def __init__(
        self,
        images_dir: str | Path,
        annotations_file: str | Path,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        loader: Callable[[str], Any] = default_loader,
    ) -> None:
        super().__init__(
            root=str(images_dir),
            transform=transform,
            target_transform=target_transform,
        )
        self.images_dir = Path(images_dir)
        self.annotations_file = Path(annotations_file)
        self.loader = loader

        self.image_names: list[str] = []
        self.captions: dict[str, list[str]] = dict()

        with self.annotations_file.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.rstrip("\n")
                if not line:
                    continue

                image_name, separator, caption = line.partition(",")
                if not separator:
                    continue

                image_name = image_name.strip()
                caption = caption.strip()

                if not self.image_names or self.image_names[-1] != image_name:
                    self.image_names.append(image_name)
                self.captions[image_name] = self.captions.get(image_name, []) + [caption]

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        image_index = index // self.CAPTIONS_PER_IMAGE
        caption_index = index % self.CAPTIONS_PER_IMAGE

        image_name = self.image_names[image_index]
        image = self.loader(str(self.images_dir / image_name))
        if self.transform is not None:
            image = self.transform(image)

        target = self.captions[image_name][caption_index]
        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, target

    def __len__(self) -> int:
        return len(self.image_names) * self.CAPTIONS_PER_IMAGE

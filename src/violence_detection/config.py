from dataclasses import asdict, dataclass


@dataclass
class VideoConfig:
    frames: int = 16
    image_size: int = 112
    mean: tuple[float, float, float] = (0.43216, 0.394666, 0.37645)
    std: tuple[float, float, float] = (0.22803, 0.22145, 0.216989)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "VideoConfig":
        return cls(
            frames=int(values.get("frames", cls.frames)),
            image_size=int(values.get("image_size", cls.image_size)),
            mean=tuple(values.get("mean", cls.mean)),
            std=tuple(values.get("std", cls.std)),
        )


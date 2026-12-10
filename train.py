"""Train FATE with a configured dataset curriculum."""

import hydra
from omegaconf import DictConfig

from fate.training import train


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig):
    train(cfg)


if __name__ == "__main__":
    main()

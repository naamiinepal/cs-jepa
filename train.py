"""CS-JEPA self-supervised pretraining.

    # CS-JEPA
    python train.py experiment=cs_jepa

    # V-JEPA baseline: the same recipe without the cross-sweep objective
    python train.py experiment=cs_jepa cross_sweep=false

Everything is configured through Hydra, so any value in `configs/` can be
overridden on the command line. The fully resolved config of a run is written to
`${paths.output_dir}/config_tree.log`.
"""

from typing import Any, Dict, List, Optional, Tuple

import hydra
import pytorch_lightning as pl
import rootutils
import torch
from omegaconf import DictConfig
from pytorch_lightning import Callback, LightningDataModule, LightningModule, Trainer
from pytorch_lightning.loggers import Logger

torch.set_float32_matmul_precision("high")

# Locates the `.project-root` marker, puts the repo on sys.path and exports
# PROJECT_ROOT (which `configs/paths/default.yaml` reads). Must run before the
# `cs_jepa.*` imports below.
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from cs_jepa.utils import (  # noqa: E402
    RankedLogger,
    extras,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run self-supervised pretraining.

    :param cfg: the Hydra-composed configuration.
    :return: (callback metrics, instantiated objects).
    """
    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    # `_convert_="all"` passes plain lists instead of OmegaConf containers, so the
    # hyperparameters saved in checkpoints load with torch.load(weights_only=True).
    model: LightningModule = hydra.utils.instantiate(cfg.model, _convert_="all")

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting pretraining!")
        # `ckpt_path` resumes weights, optimiser state and the prototype bank.
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    # No test stage: pretraining is label-free. Representations are evaluated
    # downstream by `finetune.py`, which loads the EMA target encoder from a
    # checkpoint under ${paths.output_dir}/checkpoints.
    return trainer.callback_metrics, object_dict


@hydra.main(version_base="1.3", config_path="configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    extras(cfg)          # tag enforcement + config-tree printing
    train(cfg)
    return None


if __name__ == "__main__":
    main()

from typing import Any

import torch
from .captioning_model import CaptioningModel

import pytorch_lightning as pl

class LightningWrapper(pl.LightningModule):

    def __init__(
        self, 
        model: torch.nn.Module, 
        vocabulary_len: int,
        label_smoothing: float
    ):
        super().__init__()
        self.model = model
        self.loss = torch.nn.CrossEntropyLoss(
            label_smoothing=label_smoothing,
            ignore_index=vocabulary_len + CaptioningModel.PAD_TOKEN_OFFSET
        )
        self.save_hyperparameters(ignore=['model', 'vocabulary_len'])
        # TODO: определить здесь метрики и считать их: в трейне - с усреднением по эпохе (и отсылать за эпоху)

    def training_step(self, batch, batch_idx):
        # descriptions: B x Lw (tensor of indices)
        images, descriptions = batch

        # pred: B x Lw x V, где V - размерность словаря (со спец.токенами)
        pred: torch.Tensor = self.model(images, descriptions)

        descriptions_no_bs = descriptions[:, 1: pred.shape[1]] # B x Lw'
        loss = self.loss(pred[:, :-1].transpose(-1, -2), descriptions_no_bs.long())

        self.log('loss', loss, on_step=True)
        return loss

    def validation_step(self, batch, batch_idx):
        # descriptions: B x Lw (tensor of indices)
        images, descriptions = batch
    
        # pred: B x Lw x V, где V - размерность словаря (со спец.токенами)
        pred: torch.Tensor = self.model(images, descriptions)
    
        descriptions_no_bs = descriptions[:, 1: pred.shape[1]] # B x Lw'
        loss = self.loss(pred[:, :-1].transpose(-1, -2), descriptions_no_bs.long())
    
        self.log('val_loss', loss, on_epoch=True)
        # TODO: метрики, примеры вывода
    
    def configure_optimizers(self):
        # TODO: different optimizers for different groups
        return torch.optim.AdamW(self.model.parameters(), weight_decay=0)
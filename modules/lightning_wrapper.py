import torch
from torch.optim.optimizer import Optimizer
from torchmetrics.text.rouge import ROUGEScore
from .captioning_model import CaptioningModel, ExtendedEmbeddingWrapper
from .encoder import TransformerEncoder
from .meteor_metric import Meteor

import pytorch_lightning as pl

class LightningWrapper(pl.LightningModule):

    def __init__(
        self, 
        model: CaptioningModel, 
        vocabulary_len: int,
        report_sample_freq: int,
        label_smoothing: float,
        lr: float,
        weight_decay: float,
        warmup_duration: int,
        training_max_duration_steps=300_000
    ):
        super().__init__()
        self.model = model
        self.loss = torch.nn.CrossEntropyLoss(
            reduction='mean',
            label_smoothing=label_smoothing,
            ignore_index=vocabulary_len + CaptioningModel.PAD_TOKEN_OFFSET
        )
        self.save_hyperparameters(ignore=['model', 'vocabulary_len'])

        self.example_input_array = (
            torch.zeros((1, 3, 96, 96)),
            torch.randint(0, vocabulary_len, (1, 30))
        )

        self.rougeL = ROUGEScore(rouge_keys=('rougeL'))
        self.meteor = Meteor()
    
    def forward(self, images, descriptions): 
        return self.model(images, descriptions)

    def training_step(self, batch, batch_idx):
        # TODO: отключить, если решу обучать эмбеддинг самостоятельно
        self.model.embedding.weight.requires_grad_(False)

        # descriptions: B x Lw (tensor of indices)
        images, descriptions = batch
        self.log('batch_size', images.shape[0], on_step=True, logger=True)

        # pred: B x Lw x V, где V - размерность словаря (со спец.токенами)
        pred: torch.Tensor = self(images, descriptions)

        # [:, 1: pred.shape[1]] - обрезка <BOS>
        descriptions_no_bs = descriptions[:, 1: pred.shape[1]] # B x Lw'
        loss = self.loss(pred[:, :-1].transpose(-1, -2), descriptions_no_bs.long())

        self.log('loss', loss, on_step=True, logger=True)

        self.rougeL.update(self.__decode_logits(pred), self.__decode_tokens(descriptions_no_bs))

        return loss

    def on_train_epoch_end(self):
        self.log('rougeL', self.rougeL.compute()['rougeL_fmeasure'])
        self.rougeL.reset()

    def on_before_optimizer_step(self, optimizer: Optimizer):
        super().on_before_optimizer_step(optimizer)
        gradient_norms = [i.grad.norm() for i in self.model.parameters() if i.requires_grad] # pyright: ignore[reportOptionalMemberAccess]
        hist, bin_borders = torch.histogram(torch.tensor(gradient_norms), bins=10)
        mean_points = ((bin_borders[1:] + bin_borders[:-1]) / 2).tolist()
        bin_labels = [str(i) for i in mean_points]
        self.logger.report_histogram( # type: ignore
            title=f'Gradients norm',
            series='Gradients norm',
            values=hist.reshape((1, -1)),
            iteration=self.global_step,
            labels='Gradients norm',
            xlabels=bin_labels,
            xaxis='Mean norm',
            yaxis='Dencity'
        )

    def validation_step(self, batch, batch_idx):
        # descriptions: B x Lw (tensor of indices)
        images, descriptions = batch
    
        # pred: B x Lw x V, где V - размерность словаря (со спец.токенами)
        pred: torch.Tensor = self(images, descriptions)
        pred_no_eos = pred[:, :-1]
        gt_captions_no_bos = descriptions[:, 1: pred.shape[1]] # B x Lw'
        loss = self.loss(pred_no_eos.transpose(-1, -2), gt_captions_no_bos.long())
    
        self.log('val_loss', loss, on_epoch=True, logger=True)

        decoded_gt_captions_no_bos = self.__decode_tokens(gt_captions_no_bos)
        decoded_predictions_no_eos = self.__decode_logits(pred_no_eos)
        self.meteor.update(decoded_predictions_no_eos, decoded_gt_captions_no_bos)
        self.rougeL.update(decoded_predictions_no_eos, decoded_gt_captions_no_bos)

        if batch_idx % self.hparams.get('report_sample_freq', 1) == 0:
            caption = self.model.predict_caption(images[0].unsqueeze(dim=0), 2*len(pred[0]))
            self.logger.log_image(images[0], 'Prediction sample', f'Predicted: {caption}\n'+ # type: ignore
                                  f'GT: {decoded_gt_captions_no_bos[0]}', self.global_step)

    def on_validation_epoch_end(self) -> None:
        self.log('val_rougeL', self.rougeL.compute()['rougeL_fmeasure'], on_epoch=True)
        self.log('val_meteor', self.meteor.compute(), on_epoch=True)
        self.rougeL.reset()
    
    def __decode_logits(self, token_probas: torch.Tensor) -> list[str]:
        """
        Parameters
        ---------------
        token_indices: tensor of token probabilities (B x Lw x V)
    
        Returns
        ---------------
        List of decoded strings. len(result) = B. Each string is composed of decoded tokens separated with whitespaces
        """
        return self.__decode_tokens(token_probas.argmax(dim=-1))
    
    def __decode_tokens(self, token_indices: torch.Tensor) -> list[str]:
        """
        Parameters
        ---------------
        token_indices: tensor of token indices (B x Lw)

        Returns
        ---------------
        List of decoded strings. len(result) = B. Each string is composed of decoded tokens separated with whitespaces
        """
        result = []
        for batch in token_indices:
            cur_tokens = []
            for token_idx in batch: 
                cur_tokens.append(self.model.decode_token_index(token_idx.item())) # pyright: ignore[reportArgumentType]
            result.append(' '.join(cur_tokens))
        return result
    
    def configure_optimizers(self): # pyright: ignore[reportIncompatibleMethodOverride]
        decay_parameters = set()
        no_decay_parameters = set()

        # веса линейных слоев: AdamW с weight decay
        # bias-ы линейных слоев: Adam без decay
        # обучаемые word embeddings трансформера: Adam без decay
        # позиционные эмбеддинги энкодера: Adam без decay
        # LayerNorm: Adam без decay

        # ядра сверток (если буду дообучать основу): AdamW с decay (смещения, если они не отключены, и параметры swish - без decay)
        for m in self.model.modules():
            if isinstance(m, torch.nn.Linear):
                decay_parameters.add(m.weight)
                if m.bias is not None: no_decay_parameters.add(m.bias)
            elif isinstance(m, torch.nn.LayerNorm): no_decay_parameters.update([m.weight, m.bias])
            elif isinstance(m, ExtendedEmbeddingWrapper):
                no_decay_parameters.add(m.additional_rows)
            elif isinstance(m, TransformerEncoder):
                no_decay_parameters.add(m.pos_embedding)

        training_max_duration = self.hparams.get('training_max_duration', 30_000)
        warmup_duration = self.hparams.get('warmup_duration', 0)
        opt = torch.optim.AdamW(
            [
                {'params': list(decay_parameters), 'weight_decay': self.hparams.get('weight_decay', 0.001)},
                {'params': list(no_decay_parameters), 'weight_decay': 0}
            ], 
            lr=self.hparams.get('lr', 0.001),
            betas=(0.9, 0.98)
        )
        return {
                'optimizer': opt, 
                'lr_scheduler': {
                    'scheduler': self.__create_scheduler(opt, warmup_duration, training_max_duration),
                    'interval': 'step',
                    'frequency': 1,
                    'name': 'lr'
                }
            }

    @staticmethod
    def __create_scheduler(optimizer: torch.optim.Optimizer, warmup_duration: int, training_max_duration: int):
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [
                torch.optim.lr_scheduler.LinearLR(optimizer, 1e-4, 1, warmup_duration),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, training_max_duration, 1e-6)
            ],
            [warmup_duration]
        )
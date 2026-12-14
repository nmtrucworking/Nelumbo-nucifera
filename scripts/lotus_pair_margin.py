"""Training-only immature/mature ranking penalty; native YOLO inference unchanged."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PAIR_MARGIN = 0.5
PAIR_WEIGHT = 0.25


class PairMarginBCE(nn.Module):
    """Add soft-target-weighted pair ranking on assigned positive anchors only.

    Input/output follow BCEWithLogitsLoss(reduction='none'). Native YOLO still
    performs assignment, normalization, box/DFL losses and loss scaling.
    Background and overripe anchors receive no auxiliary term.
    """
    def __init__(self, weight=PAIR_WEIGHT, margin=PAIR_MARGIN):
        super().__init__()
        if weight < 0 or margin < 0:raise ValueError('weight/margin must be nonnegative')
        self.weight, self.margin = weight, margin

    def forward(self, logits, targets):
        base=F.binary_cross_entropy_with_logits(logits,targets,reduction='none')
        if logits.shape[-1]!=3:raise ValueError('Expected immature/mature/overripe class order')
        # FP32 ranking math also under AMP; soft targets are detached by TAL.
        z=logits.float();t=targets.float()
        pair=torch.stack((t[...,0]*F.softplus(self.margin+z[...,1]-z[...,0]),
                          t[...,1]*F.softplus(self.margin+z[...,0]-z[...,1]),
                          torch.zeros_like(z[...,2])),dim=-1)
        return base+self.weight*pair


def objective_contract():
    return dict(name='assigned_positive_pair_margin_v1',weight=PAIR_WEIGHT,margin_logits=PAIR_MARGIN,
                classes=['immature','mature','overripe'],normalization='native YOLO target_scores_sum',
                targets='TAL soft positive targets; no validation mining',inference='native YOLO; no reranking')


def clean_ema_criterion(trainer):
    """Keep training-only Python classes out of the saved native EMA model."""
    ema=getattr(getattr(trainer,'ema',None),'ema',None)
    if ema is not None and hasattr(ema,'criterion'):
        delattr(ema,'criterion')


def install_pair_margin_objective(trainer):
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.torch_utils import unwrap_model
    network=unwrap_model(trainer.model)
    if network.names!={0:'immature',1:'mature',2:'overripe'}:
        raise ValueError('Wrong class semantics for immature/mature ranking')
    if not hasattr(trainer,'ema') or trainer.ema is None:
        raise ValueError('Install objective after native EMA initialization')
    criterion=v8DetectionLoss(network)
    criterion.bce=PairMarginBCE()
    network.criterion=criterion
    clean_ema_criterion(trainer)
    (Path(trainer.save_dir)/'objective.json').write_text(json.dumps(objective_contract(),indent=2)+'\n')


def register_pair_margin_callbacks(model, profile):
    if profile!='pair_margin_cls':return
    model.add_callback('on_train_start',install_pair_margin_objective)
    # Before epoch validation/checkpoint saving, including after OOM rebuilding.
    model.add_callback('on_train_epoch_end',clean_ema_criterion)

import torch
import torch.nn as nn
import typing
from tsme.net.moltx import PmtedClassicModel
from tsme.net.drugcell import get_model

class TSMEPlusModel(nn.Module):

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__()
        d_hidden = kwargs['d_model'] // 2
        model_path = kwargs['model_path']
        del kwargs['model_path']
        self.pretrained = PmtedClassicModel(**kwargs)
        self.mutation_fc = nn.Linear(6, kwargs['d_model'])
        self.reg = nn.Sequential(
            nn.Linear(kwargs['d_model'], d_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, 1)
        )
        self.genemodel = get_model(model_path = model_path)

    def load_pretrained(self, pretrained_state_dict: typing.Mapping[str, typing.Any], freeze_pretrained: bool = False) -> None:
        self.pretrained.load_state_dict(pretrained_state_dict)
        if freeze_pretrained:
            self.pretrained.requires_grad_(False)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, mutation: torch.Tensor = None, **kwargs: typing.Any) -> torch.Tensor:
        is_batched = src.dim() == 2
        mutation = self.genemodel(mutation)
        mutation = mutation.unsqueeze(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(-1)).to(src.device)
        embedded_src = self.pretrained.encoder_embedding(src)
        if is_batched:
            embedded_src[:, 0] = embedded_src[:, 0] + self.mutation_fc(mutation).squeeze(1)
        else:
            embedded_src[0] = embedded_src[0] + self.mutation_fc(mutation)
        embedded_tgt = self.pretrained.decoder_embedding(tgt)
        feat = self.pretrained.transformer(embedded_src, embedded_tgt, tgt_mask=tgt_mask, **kwargs)
        if is_batched:
            feat = feat[:, 0]
        else:
            feat = feat[0]
        return self.reg(feat)

    def pretrained_forward(self, *args, **kwargs):
        return self.pretrained.forward(*args, **kwargs)


class TSMEOutPlusModel(nn.Module):

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__()
        d_hidden = kwargs['d_model'] // 2
        model_path = kwargs['model_path']
        del kwargs['model_path']
        self.pretrained = PmtedClassicModel(**kwargs)
        self.mutation_fc = nn.Linear(6, kwargs['d_model'])
        self.reg = nn.Sequential(
            nn.Linear(kwargs['d_model'], d_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, 1)
        )
        self.genemodel = get_model(model_path = model_path)

    def load_pretrained(self, pretrained_state_dict: typing.Mapping[str, typing.Any], freeze_pretrained: bool = False) -> None:
        self.pretrained.load_state_dict(pretrained_state_dict)
        if freeze_pretrained:
            self.pretrained.requires_grad_(False)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, mutation: torch.Tensor = None, **kwargs: typing.Any) -> torch.Tensor:
        is_batched = src.dim() == 2
        out = self.pretrained(src, tgt, features_only=True)
        indices = (tgt > 0).sum(dim=-1, keepdim=True) - 1
        indices = indices.unsqueeze(-1).repeat(*[1 for _ in range(tgt.dim())], out.shape[-1])
        feat = torch.gather(input=out, dim=-2, index=indices).squeeze()
        mutation = self.genemodel(mutation)
        mutation = mutation.unsqueeze(1)
        if is_batched:
            feat = feat + self.mutation_fc(mutation)[:, 0]
        else:
            feat = feat[0] + self.mutation_fc(mutation)[0]
        return self.reg(feat)

    def pretrained_forward(self, *args, **kwargs):
        return self.pretrained.forward(*args, **kwargs)



class TSMECatModel(nn.Module):

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__()
        d_hidden = kwargs['d_model'] // 2
        model_path = kwargs['model_path']
        del kwargs['model_path']
        self.pretrained = PmtedClassicModel(**kwargs)
        self.reg = nn.Sequential(
            nn.Linear(kwargs['d_model'], d_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, 1)
        )
        self.genemodel = get_model(model_path = model_path)
    def load_pretrained(self, pretrained_state_dict: typing.Mapping[str, typing.Any], freeze_pretrained: bool = False) -> None:
        self.pretrained.load_state_dict(pretrained_state_dict)
        if freeze_pretrained:
            self.pretrained.requires_grad_(False)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, mutation: torch.Tensor = None, **kwargs: typing.Any) -> torch.Tensor:
        is_batched = src.dim() == 2
        mutation = self.genemodel(mutation)
        mutation = mutation.unsqueeze(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(-1)).to(src.device)
        embedded_src = self.pretrained.encoder_embedding(src)
        embedded_src = torch.cat([embedded_src, mutation.permute(0, 2, 1).repeat(1, 1, embedded_src.size(2))], dim=1)
        embedded_tgt = self.pretrained.decoder_embedding(tgt)
        feat = self.pretrained.transformer(embedded_src, embedded_tgt, tgt_mask=tgt_mask, **kwargs)
        if is_batched:
            feat = feat[:, 0]
        else:
            feat = feat[0]
        return self.reg(feat)

    def pretrained_forward(self, *args, **kwargs):
        return self.pretrained.forward(*args, **kwargs)

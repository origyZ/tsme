import torch
import torch.nn as nn
import typing

class PmtedEmbedding(nn.Module):
    def __init__(self, num_embedding: int, d_model: int = 512, max_len: typing.Optional[int] = None, shared: typing.Optional[nn.Embedding] = None) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(
            num_embedding, d_model, padding_idx=0)
        if shared is not None:
            self.token_embedding.weight = shared.weight
        self.pos_embedding = None
        if max_len is not None:
            self.pos_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src = self.token_embedding(src)
        if self.pos_embedding is not None:
            position = torch.arange(0, src.shape[1]).to(src.device)
            src += self.pos_embedding(position.unsqueeze(0))
        return self.dropout(src)


class PmtedClassicModel(nn.Module):

    def __init__(self, token_size: int, max_len: int = 512, d_model: int = 768, nhead: int = 8, num_encoder_layers: int = 6, num_decoder_layers: int = 6, **kwargs: typing.Any) -> None:
        super().__init__()
        token_embedding = nn.Embedding(token_size, d_model, padding_idx=0)
        self.encoder_embedding = PmtedEmbedding(
            token_size, d_model, max_len, shared=token_embedding)
        self.decoder_embedding = PmtedEmbedding(
            token_size, d_model, max_len, shared=token_embedding)
        self.transformer = nn.Transformer(
            d_model, nhead, num_encoder_layers, num_decoder_layers, activation='gelu', batch_first=True, **kwargs)
        self.output_layer = nn.Linear(d_model, token_size, bias=False)
        self.output_layer.weight = token_embedding.weight

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, features_only: bool = False, embedded_src: typing.Optional[torch.Tensor] = None, **kwargs: typing.Any) -> torch.Tensor:
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(-1)).to(src.device)
        if embedded_src is None:
            embedded_src = self.encoder_embedding(src)
        embedded_tgt = self.decoder_embedding(tgt)
        x = self.transformer(embedded_src, embedded_tgt, tgt_mask=tgt_mask, **kwargs)
        if not features_only:
            x = self.output_layer(x)
        return x

import typing
import torch
import torch.nn as nn
from tsme import tokenizers


class _SmiBase:
    def __init__(self, smi_tokenizer: tokenizers.PmtedTokenizer, model: nn.Module, device: torch.device = torch.device("cpu")) -> None:
        self.smi_tokenizer = smi_tokenizer
        self.device = device
        model = model.to(device)
        model.eval()
        model.requires_grad_(False)
        self.model = model

    def _tokens2tensor(self, tokens: typing.Sequence[int], size: int = None) -> torch.Tensor:
        if size is None:
            size = len(tokens)
        if len(tokens) > size:
            raise IndexError('the length of tokens is greater than size!')
        out = torch.zeros(size, dtype=torch.int)
        for i, tk in enumerate(tokens):
            out[i] = tk
        return out.to(self.device)


class TsmeReg(_SmiBase):

    def _model_args(self, mut: typing.Sequence[int], smi: str) -> typing.Tuple[torch.Tensor]:
        mut_x = torch.tensor(mut, device=self.device)
        smi_tgt = self._tokens2tensor(self.smi_tokenizer(smi, add_bos=True))
        return mut_x, smi_tgt

    def reg(self, mut: typing.Sequence[int], smi: str) -> float:
        return self.model(*self._model_args(mut, smi)).item()

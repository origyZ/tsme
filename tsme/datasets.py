import typing
import torch

from tsme import tokenizers

class _SmiBase:
    def __init__(self, tokenizer: tokenizers.PmtedTokenizer, device: torch.device = torch.device('cpu')) -> None:
        self.tokenizer = tokenizer
        self.device = device

    def _tokenize(self, smiles: typing.Sequence[str], seq_len: int = None, spe_dropout: float = 0, add_bos: bool = False) -> torch.Tensor:
        tks_list = [self.tokenizer(smi, spe_dropout, add_bos) for smi in smiles]
        size = seq_len or max(map(len, tks_list))
        out = [self._tokens2tensor(tks, size).unsqueeze(0) for tks in tks_list]
        return torch.concat(out)

    def _tokens2tensor(self, tokens: typing.Sequence[int], size: int) -> torch.Tensor:
        out = torch.zeros(size, dtype=torch.int)
        if len(tokens) > size:
            raise IndexError('the length of tokens is greater than size!')
        for i, tk in enumerate(tokens):
            out[i] = tk
        return out.to(self.device)

    def _smi_tokenize(self, smiles: typing.Sequence[str], seq_len: int = None, add_bos: bool = False) -> torch.Tensor:
        return self._tokenize(smiles, seq_len)


class TsmeBase(_SmiBase):
    """Base datasets, convert smiles and genes to torch.Tensor."""

    def __init__(
        self,
        smi_tokenizer: tokenizers.PmtedTokenizer,
        device: torch.device = torch.device("cpu")
    ) -> None:
        super().__init__(smi_tokenizer, device)
        self.smi_tokenizer = smi_tokenizer

    def _smi_tokens(
        self,
        smiles: typing.Sequence[str],
        seq_len: int = 200,
    ) -> torch.Tensor:
        src = self._smi_tokenize(smiles, seq_len)
        tgt = self._smi_tokenize(smiles, seq_len, add_bos=True)
        return src, tgt

    def _mut_tokens(self, muts: typing.Sequence[list]) -> torch.Tensor:
        return torch.tensor(muts, device=self.device)

    def _out(self, values: typing.Sequence[float]) -> torch.Tensor:
        return torch.tensor(values, device=self.device)

    def __call__(
        self,
        muts: typing.Sequence[list],
        smis: typing.Sequence[str],
        vals: typing.Sequence[float],
        seq_len: int = 200
    ) -> typing.Tuple[torch.Tensor]:
        assert len(smis) == len(vals) and len(muts) == len(vals)
        mut_x = self._mut_tokens(muts)
        smi_src, smi_tgt = self._smi_tokens(smis, seq_len)
        out = self._out(vals).unsqueeze(-1)
        return mut_x, smi_src, smi_tgt, out

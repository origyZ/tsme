from tsme import net as tnet


class Tsme(tnet.TSMEOutPlusModel):
    '''
    kwargs:
        d_mode: int
        model_path: str # drugcell model path
        token_size: int
        max_len: int
        nhead: int
        num_encoder_layers: int
        num_decoder_layers: int
    '''
    DEFUALT_CONF = {
        'd_mode': 768,
        'model_path': '../src/drugcell.pt',
        'token_size': 272,
        'max_len': 512,
        'nhead': 12,
        'num_encoder_layers': 12,
        'num_decoder_layers': 12,
    }

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

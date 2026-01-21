class HparamsBase(dict):
    def __getattr__(self, attr):
        try:
            return self[attr]
        except KeyError:
            return None

    def __setattr__(self, attr, value):
        self[attr] = value

    def apply_parser_values(self, parser):
        # NOTE default args will be overwritten by any default parser args
        parser = parser.__dict__
        for arg in parser:
            if parser[arg] is not None:
                self[arg] = parser[arg]


class HparamsAbsorbing(HparamsBase):

    def __init__(self, parser):
        super().__init__()

        self.sampler = "absorbing"
        self.loss_type = "reweighted_elbo"
        self.sample_type = "diffusion"
        self.mask_schedule = "random"
        self.sample_schedule = "random"#"barwise"
        self.attn_pdrop = 0.5
        self.embd_pdrop = 0.5
        self.resid_pdrop = 0.5
        self.temp = 1.0
        self.steps_per_eval = 1000
        self.steps_per_checkpoint = 2000
        self.steps_per_log = 100
        self.steps_per_update_ema = 10
        self.steps_per_sample = 5000
        self.load_step = 0
        self.sampling_batch_size = 24
        self.bert_n_emb = 512
        self.bert_n_head = 8
        self.bert_n_layers = 8
        self.lr = 0.0005
        self.warmup_iters = 10000
        self.validation_set_size = 0.05
        self.augment = True

        self.apply_parser_values(parser)
        self.bars = 128
        self.NOTES = self.bars * 16
        self.total_steps = self.NOTES
        self.sample_steps = self.NOTES
        self.block_size = self.NOTES
        self.tracks = self.tracks
        self.log_dir = f'log_{self.model}_{self.tracks}_{self.NOTES}'
        self.load_dir = self.log_dir
        if self.tracks == 'melody':
            self.codebook_size = (90,)
        elif self.tracks == 'trio':
            self.codebook_size = (90, 90, 512)
        elif self.tracks == 'remi':
            self.codebook_size = (369,)
        self.latent_shape = (self.NOTES, len(self.codebook_size))
        self.load_optim = self.load_step != 0


class HparamsAbsorbingConv(HparamsAbsorbing):
    def __init__(self, parser):
        super().__init__(parser)
        self.bert_n_emb = 512
        self.conv_layers = 1
        self.conv_len = 4


class HparamsHierarchTransformer(HparamsAbsorbing):
    def __init__(self, parser):
        super().__init__(parser)
        self.sub_seq_len = 32
        self.bert_n_emb = 512
        self.upper_bert_n_emb = 512
        self.augment = False


class HparamsUTransformer(HparamsAbsorbing):
    def __init__(self, parser):
        super().__init__(parser)
        self.layers_per_level = 2
        self.bert_n_emb = 512
        self.conv_width = 4
        self.augment = False

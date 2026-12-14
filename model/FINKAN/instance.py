import argparse
import os
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, QuantileTransformer

from logger.logger import logWriter as log
from model.FINKAN.component import BaseDiffuser, MLPSynthesizer
from paradigm.model import BaseSynthesisModel, ModelArgs


class FINKAN_MODEL_INSTANCE(BaseSynthesisModel):
    def __init__(self, model_args: ModelArgs):
        self.args = None
        self.synthesizer_model = None
        self.diffuser_model = None
        super().__init__(model_args)

    def load(self) -> None:
        self.args = self._load_args()
        args = self.args
        synthesizer_model = MLPSynthesizer(
            d_in=args.encoded_dim,
            hidden_layers=args.mlp_layers,
            activation=args.activation,
            n_cat_tokens=args.n_cat_tokens,
            n_cat_emb=args.cat_emb_dim,
            n_classes=pd.Series(args.label).nunique(),
            embedding_learned=False,
        )

        self.diffuser_model = BaseDiffuser(
            total_steps=args.diffusion_steps,
            beta_start=args.diffusion_beta_start,
            beta_end=args.diffusion_beta_end,
            scheduler=args.scheduler,
            device=self.device,
        )

        checkpoint = torch.load(self.model_args.checkpoint_path, weights_only=False, map_location=torch.device('cpu'))
        synthesizer_model.load_state_dict(checkpoint["state"])
        self.synthesizer_model = synthesizer_model
        if torch.cuda.is_available():
            self.synthesizer_model = self.synthesizer_model.to(args.device)

        log.write_log("MODEL", "Model successfully loaded from: {}".format(self.model_args.model_path))

    def _sample_latent(self, num_samples: int):
        args = self.args
        samples = torch.randn((num_samples, args.encoded_dim), device=self.device)
        sampled_labels = args.label_torch[torch.randint(0, len(args.label_torch), (num_samples,))].to(self.device)

        with torch.no_grad():
            for diffusion_step in reversed(range(0, args.diffusion_steps)):
                timesteps = torch.full((num_samples,), diffusion_step, dtype=torch.long, device=self.device)
                model_out = self.synthesizer_model(x=samples.float(), timesteps=timesteps, label=sampled_labels)
                samples = self.diffuser_model.p_sample_gauss(model_out, samples, timesteps)

        return samples.detach().cpu().numpy(), sampled_labels.cpu().numpy()

    def synthesize(self, num_samples: int, params: Dict[str, Any]) -> pd.DataFrame:
        args = self.args
        samples, sampled_labels = self._sample_latent(num_samples)

        samples_num = samples[:, args.cat_dim:]
        samples_cat = samples[:, :args.cat_dim]
        z_norm_upscaled = args.num_scaler.inverse_transform(samples_num)
        z_norm_df = pd.DataFrame(z_norm_upscaled, columns=args.num_attrs)

        embedding_lookup = self.synthesizer_model.get_embeddings().cpu()
        samples_cat = samples_cat.reshape(-1, len(args.cat_attrs), args.cat_emb_dim)
        distances = torch.cdist(x1=embedding_lookup, x2=torch.Tensor(samples_cat))

        z_cat_df = pd.DataFrame(index=range(len(samples_cat)), columns=args.cat_attrs)
        for attr_idx, attr_name in enumerate(args.cat_attrs):
            attr_emb_idx = list(args.vocab_per_attr[attr_name])
            attr_distances = distances[:, attr_emb_idx, attr_idx]
            _, nearest_idx = torch.min(attr_distances, dim=1)
            nearest_idx = nearest_idx.cpu().numpy()
            z_cat_df[attr_name] = np.array(attr_emb_idx)[nearest_idx]

        z_cat_df = z_cat_df.apply(args.label_encoder.inverse_transform)
        samples_decoded = pd.concat([z_cat_df, z_norm_df], axis=1)
        samples_decoded['default payment next month'] = sampled_labels
        return samples_decoded

    def _load_args(self):
        args = argparse.Namespace()
        args.seed = 1234
        args.cat_emb_dim = 2
        args.mlp_layers = [1024, 1024, 1024, 1024]
        args.activation = 'lrelu'
        args.diffusion_steps = 1
        args.diffusion_beta_start = 1e-4
        args.diffusion_beta_end = 0.02
        args.scheduler = 'linear'
        data_file = self.model_args.data_path or os.path.join(
            self.model_args.args_path, "{}.xls".format(self.model_args.dataset)
        )
        train_raw = pd.read_excel(data_file, skiprows=[0])

        cat_attrs = ['SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY0', 'PAY2', 'PAY3', 'PAY4', 'PAY5', 'PAY6']
        args.cat_attrs = cat_attrs
        num_attrs = [
            'LIMITBAL', 'BILLAMT1', 'BILLAMT2', 'BILLAMT3', 'BILLAMT4', 'BILLAMT5', 'BILLAMT6',
            'PAYAMT1', 'PAYAMT2', 'PAYAMT3', 'PAYAMT4', 'PAYAMT5', 'PAYAMT6',
        ]
        args.num_attrs = num_attrs
        train_raw.columns = [col.replace('_', '') for col in train_raw.columns]
        train_raw[cat_attrs] = train_raw[cat_attrs].astype(str)
        for cat_attr in cat_attrs:
            train_raw[cat_attr] = cat_attr + '_' + train_raw[cat_attr].astype('str')

        args.label = train_raw['default payment next month']
        train = train_raw[[*cat_attrs, *num_attrs]]

        num_scaler = QuantileTransformer(output_distribution='normal', random_state=args.seed)
        num_scaler.fit(train[num_attrs])
        args.num_scaler = num_scaler

        vocabulary_classes = np.unique(train[cat_attrs])
        label_encoder = LabelEncoder()
        label_encoder.fit(vocabulary_classes)
        args.label_encoder = label_encoder

        train_cat_scaled = train[cat_attrs].apply(label_encoder.transform)
        args.vocab_per_attr = {cat_attr: set(train_cat_scaled[cat_attr]) for cat_attr in cat_attrs}
        args.label_torch = torch.LongTensor(args.label)
        args.n_cat_tokens = len(np.unique(train[cat_attrs]))
        args.cat_dim = args.cat_emb_dim * len(cat_attrs)
        args.encoded_dim = args.cat_dim + len(num_attrs)
        args.device = 'cuda:0' if self.model_args.is_cuda else 'cpu'
        args.model_path = self.model_args.model_root
        return args

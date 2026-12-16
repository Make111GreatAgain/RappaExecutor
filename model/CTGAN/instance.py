import os.path
import pickle
from typing import Any, Dict, Optional

import pandas as pd
import torch
from ctgan import CTGAN

from logger.logger import logWriter as log
from paradigm.model import BaseSynthesisModel, ModelArgs
from .component import Generator


class CTGAN_Model_Instance(BaseSynthesisModel):
    def __init__(self, model_args: ModelArgs):
        self.model = None
        super().__init__(model_args)

    def load(self) -> None:
        try:
            checkpoint_path = self.model_args.checkpoint_path
            checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=self.device)
            generator_state = checkpoint['generator_state']
            transformer_config = pickle.loads(checkpoint['transformer_config'])
            metadata = checkpoint['metadata']

            ctgan = CTGAN(
                embedding_dim=metadata['embedding_dim'],
                generator_dim=metadata['generator_dim'],
                discriminator_dim=metadata['discriminator_dim'],
                batch_size=metadata['batch_size'],
                epochs=metadata['epochs'],
                generator_lr=metadata['generator_lr'],
                discriminator_lr=metadata['discriminator_lr'],
                cuda=self.model_args.is_cuda,
            )
            ctgan._transformer = transformer_config

            sampler_file_path = os.path.join(self.model_args.model_path, "sampler")
            with open(sampler_file_path, 'rb') as f:
                data_sampler = pickle.load(f)
            ctgan._data_sampler = data_sampler

            embedding_dim = metadata['embedding_dim']
            cond_dim = metadata['cond_dim']
            input_dim = embedding_dim + cond_dim
            data_dim = ctgan._transformer.output_dimensions

            ctgan._generator = Generator(input_dim, metadata['generator_dim'], data_dim).to(ctgan._device)
            ctgan._generator.load_state_dict(generator_state)

            log.write_log("MODEL", "Model successfully loaded from: {}".format(self.model_args.model_path))
            self.model = ctgan
        except KeyError as e:
            log.write_log("ERROR", f"Missing key in parameters: {e}")
            raise ValueError(f"Missing key in parameters: {e}")
        except Exception as e:
            log.write_log("ERROR", "Failed to load model from {}: {}".format(self.model_args.model_path, str(e)))
            raise RuntimeError("Failed to load CTGAN model.") from e

    def build_input_meta(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = params or {}
        return {
            "condition_column": p.get("condition_column"),
            "condition_value": p.get("condition_value"),
        }

    def synthesize(self, num_samples: int, params: Dict[str, Any]) -> pd.DataFrame:
        condition_column = params.get("condition_column")
        condition_value = params.get("condition_value")
        if isinstance(condition_column, str):
            condition_column = condition_column.strip() or None
        if isinstance(condition_value, str):
            condition_value = condition_value.strip() or None
        if condition_column is not None and condition_value is not None:
            synthetic_data = self.model.sample(num_samples, condition_column, condition_value)
        else:
            synthetic_data = self.model.sample(num_samples)
        log.write_log(
            "MODEL",
            "{} generated output, size: {}".format(self.name, len(synthetic_data)),
        )
        return synthetic_data

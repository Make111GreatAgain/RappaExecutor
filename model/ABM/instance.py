from typing import Any, Dict

import pandas as pd

from logger.logger import logWriter as log
from model.ABM.runner import ABMV2PipelineRunner
from paradigm.model import BaseSynthesisModel, ModelArgs


class ABM_V2_MODEL_INSTANCE(BaseSynthesisModel):
    def __init__(self, model_args: ModelArgs):
        self.runner = None
        super().__init__(model_args)

    def load(self) -> None:
        self.runner = ABMV2PipelineRunner()
        log.write_log(
            "MODEL",
            f"ABM_V2 runner ready, model_path={self.model_args.model_path}, runtime_root={self.runner.runtime_root}",
        )

    def synthesize(self, num_samples: int, params: Dict[str, Any]) -> pd.DataFrame:
        return self.runner.run(params, output_size=num_samples)

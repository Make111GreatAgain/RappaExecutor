import argparse
import pickle
from typing import Any, Dict

import pandas as pd

from logger.logger import logWriter as log
from model.ABM_.simulate_function import create_instance, simulate_market
from paradigm.model import BaseSynthesisModel, ModelArgs


class ABM_MODEL_INSTANCE(BaseSynthesisModel):
    def __init__(self, model_args: ModelArgs):
        self.args = None
        super().__init__(model_args)

    def load(self) -> None:
        self.args = self._load_args()
        log.write_log("MODEL", "Model successfully loaded from: {}".format(self.model_args.model_path))

    def synthesize(self, num_samples: int, params: Dict[str, Any]) -> pd.DataFrame:
        args = self.args
        traders, exchange, market = create_instance(args.params, args.fundamental_value, args.prices)
        _, _, market = simulate_market(
            traders,
            exchange,
            market,
            self.args.prices,
            self.args.dates,
            self.args.trader_type,
            self.args.params,
            num_samples,
        )
        return self._process_data(market)

    def _load_args(self):
        args = argparse.Namespace()
        with open(self.model_args.checkpoint_path, 'rb') as f:
            params = pickle.load(f)
            args.dates = params['timestamps']
            args.fundamental_value = params['fundamental_value']
            args.prices = params['open_price']
            args.params = params

        args.num_samples = 1000
        args.trader_type = [
            "Fundamental_Trader",
            "Long_term_Momentum_Trader",
            "Short_term_Momentum_Trader",
            "Noise_Trader",
        ]
        return args

    def _process_data(self, market) -> pd.DataFrame:
        data = []
        for i in range(len(market.orders)):
            data.append(
                {
                    "Timestamp": market.orders[i][0],
                    "Orders": market.orders[i][1],
                    "MatchResult": market.match_result[i][1],
                    "MeanPrice": market.price_trend[i][1],
                    "MidPrice": market.mid_price[i][1],
                    "MultipleMarket": market.multiple_market[i][1],
                }
            )
        df = pd.DataFrame(data)
        df.sort_values(by="Timestamp", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

import ast
from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import Dataset

from dataset import parse_herb_dict_keys, parse_list_field


def _to_int_id(value):
    if value is None or pd.isna(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse_token_field(value):
    if isinstance(value, str) and value.strip().startswith("[") and value.strip().endswith("]"):
        try:
            parsed = ast.literal_eval(value)
            return [int(x) for x in parsed]
        except (ValueError, SyntaxError, TypeError):
            return []
    if isinstance(value, (list, tuple, set)):
        return [int(x) for x in value]
    return []


def build_token_map(df, token_col):
    token_ids = set()
    for tokens in df[token_col].dropna().apply(parse_token_field):
        token_ids.update(tokens)
    return {token_id: i for i, token_id in enumerate(sorted(token_ids))}


@dataclass
class SymbolicBatch:
    init_diag: torch.Tensor
    token_ids: torch.Tensor
    token_mask: torch.Tensor
    tcm_diag: torch.Tensor
    syndrome: torch.Tensor
    treatment: torch.Tensor
    herb: torch.Tensor
    sample_id: torch.Tensor


class TCMSymbolicDataset(Dataset):
    def __init__(self, df, mappings, token_map, args):
        self.df = df.reset_index(drop=False).rename(columns={"index": "_sample_id"})
        self.mappings = mappings
        self.token_map = token_map
        self.args = args

        self.init_diag_col = args.western_diag_col
        self.tcm_diag_col = args.tcm_diag_col
        self.syndrome_col = args.syndrome_col
        self.treatment_col = args.treatment_col
        self.herb_col = args.herb_col
        self.token_col = args.token_col

    def __len__(self):
        return len(self.df)

    def _map_single(self, row, col, mapping):
        value = _to_int_id(row[col])
        if value is None:
            return 0
        return int(mapping.get(value, 0))

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        init_diag = self._map_single(row, self.init_diag_col, self.mappings["western_diag_map"])
        tcm_diag = self._map_single(row, self.tcm_diag_col, self.mappings["tcm_diag_map"])
        syndrome = self._map_single(row, self.syndrome_col, self.mappings["syndrome_map"])

        token_indices = []
        for token_id in parse_token_field(row[self.token_col]):
            mapped = self.token_map.get(int(token_id))
            if mapped is not None:
                token_indices.append(mapped + 1)  # 0 is padding for embedding.
        token_indices = sorted(set(token_indices))

        treatment_target = torch.zeros(len(self.mappings["treatment_map"]), dtype=torch.float32)
        for label in parse_list_field(row[self.treatment_col]):
            mapped = self.mappings["treatment_map"].get(int(label))
            if mapped is not None:
                treatment_target[mapped] = 1.0

        herb_target = torch.zeros(len(self.mappings["herb_map"]), dtype=torch.float32)
        for label in parse_herb_dict_keys(row[self.herb_col]):
            mapped = self.mappings["herb_map"].get(int(label))
            if mapped is not None:
                herb_target[mapped] = 1.0

        return {
            "init_diag": torch.tensor(init_diag, dtype=torch.long),
            "token_ids": torch.tensor(token_indices, dtype=torch.long),
            "tcm_diag": torch.tensor(tcm_diag, dtype=torch.long),
            "syndrome": torch.tensor(syndrome, dtype=torch.long),
            "treatment": treatment_target,
            "herb": herb_target,
            "sample_id": torch.tensor(int(row["_sample_id"]), dtype=torch.long),
        }


def symbolic_collate_fn(batch):
    max_tokens = max((len(item["token_ids"]) for item in batch), default=0)
    max_tokens = max(max_tokens, 1)

    token_ids = torch.zeros(len(batch), max_tokens, dtype=torch.long)
    token_mask = torch.zeros(len(batch), max_tokens, dtype=torch.bool)

    for i, item in enumerate(batch):
        current = item["token_ids"]
        if len(current) == 0:
            continue
        token_ids[i, : len(current)] = current
        token_mask[i, : len(current)] = True

    return {
        "init_diag": torch.stack([item["init_diag"] for item in batch]),
        "token_ids": token_ids,
        "token_mask": token_mask,
        "tcm_diag": torch.stack([item["tcm_diag"] for item in batch]),
        "syndrome": torch.stack([item["syndrome"] for item in batch]),
        "treatment": torch.stack([item["treatment"] for item in batch]),
        "herb": torch.stack([item["herb"] for item in batch]),
        "sample_id": torch.stack([item["sample_id"] for item in batch]),
    }

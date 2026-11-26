"""EventTable: one row per selected event, all processes, plus fold bookkeeping."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .io.loader import sample_hash


@dataclass
class EventTable:
    df: pd.DataFrame
    train_features: List[str]
    spectators: List[str] = field(default_factory=list)
    fold_mode: str = "kfold"

    def __len__(self) -> int:
        return len(self.df)

    # ---- views -------------------------------------------------------------
    def X(self, features: Optional[Sequence[str]] = None, mask=None) -> pd.DataFrame:
        cols = list(features or self.train_features)
        return self.df.loc[mask, cols] if mask is not None else self.df[cols]

    def labels(self, class_map: Dict[str, int]) -> np.ndarray:
        """Integer label per event from its process; -1 (not a training event) for processes not in
        the map and for rows with train_ok == False (v2: extra CP-hypothesis copies of the signal events,
        which are scored and evaluated but must not be trained on twice)."""
        y = self.df["process"].astype(str).map(class_map).fillna(-1).astype(int).to_numpy()
        if "train_ok" in self.df:
            y = np.where(self.df["train_ok"].to_numpy(bool), y, -1)
        return y

    def process_mask(self, processes: Sequence[str]) -> np.ndarray:
        return self.df["process"].astype(str).isin(list(processes)).to_numpy()

    def subset(self, mask) -> "EventTable":
        mask = np.asarray(mask)
        rows = self.df.loc[mask] if mask.dtype == bool else self.df.iloc[mask]
        return EventTable(rows.reset_index(drop=True), list(self.train_features), list(self.spectators),
                          self.fold_mode)

    @property
    def folds(self) -> np.ndarray:
        return self.df["fold"].to_numpy()

    @property
    def eval_weight(self) -> np.ndarray:
        return self.df["eval_weight"].to_numpy()

    # ---- folds -------------------------------------------------------------
    def assign_folds(self, mode: str = "kfold", k: int = 5, test_fraction: float = 0.25, seed: int = 42,
                     key: str = "auto") -> None:
        """Adds `fold` and `eval_weight` columns.

        kfold  : fold = hash(event key) % k. Every event is evaluated once (by the model not
                 trained on its fold); eval_weight = weight. Event key (`key`):
                   sample_file_event: (sample, file_idx, eventNumber)  (legacy ntuples)
                   event            : (job_id, event_index), no sample name, so the CP-hypothesis
                                      copies of one signal event share a fold (v2 slims)
                   auto             : `event` if the table has job_id/event_index, else legacy.
        holdout: legacy 75/25 stratified random split. fold 0 = test, fold 1 = train;
                 only fold 0 is evaluated, with weights scaled by 1/test_fraction."""
        df = self.df
        if key == "auto":
            key = "event" if {"job_id", "event_index"} <= set(df.columns) else "sample_file_event"
        if mode == "kfold":
            if key == "event":
                h = (df["event_index"].to_numpy(np.uint64) * np.uint64(2654435761)
                     + df["job_id"].to_numpy(np.uint64) * np.uint64(40503))
            elif key == "sample_file_event":
                s = df["sample"].astype(str).map(sample_hash).to_numpy(np.uint64)
                h = (df["eventNumber"].to_numpy(np.uint64) * np.uint64(2654435761)
                     + df["file_idx"].to_numpy(np.uint64) * np.uint64(40503) + s)
            else:
                raise ValueError(f"unknown fold key {key}")
            key = h
            key ^= key >> np.uint64(13)
            key = (key * np.uint64(0x5BD1E995)) & np.uint64(0xFFFFFFFF)
            df["fold"] = (key % np.uint64(k)).astype(np.int8)
            df["eval_weight"] = df["weight"].to_numpy()
        elif mode == "holdout":
            from sklearn.model_selection import train_test_split

            idx = np.arange(len(df))
            _, test_idx = train_test_split(idx, test_size=test_fraction, stratify=df["process"].astype(str),
                                           random_state=seed)
            fold = np.ones(len(df), dtype=np.int8)
            fold[test_idx] = 0
            df["fold"] = fold
            df["eval_weight"] = np.where(fold == 0, df["weight"].to_numpy() / test_fraction, 0.0)
        else:
            raise ValueError(f"unknown fold mode {mode}")
        self.fold_mode = mode

    def eval_folds(self) -> List[int]:
        """Folds whose events receive an out-of-fold score."""
        if self.fold_mode == "holdout":
            return [0]
        return sorted(int(f) for f in np.unique(self.folds))

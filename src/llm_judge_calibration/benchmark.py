"""Benchmark loading. A benchmark is a list of items to be judged."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class BenchmarkItem(BaseModel):
    """A single item to be judged.

    `id` and `candidate_response` are the only required fields. `prompt` is
    optional because some rubrics are response-only ("is this output hostile?").
    Anything else passed in is preserved in `metadata`.
    """

    id: str
    candidate_response: str
    prompt: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> BenchmarkItem:
        known = {"id", "candidate_response", "prompt"}
        metadata = {k: v for k, v in row.items() if k not in known}
        return cls(
            id=str(row["id"]),
            candidate_response=row["candidate_response"],
            prompt=row.get("prompt"),
            metadata=metadata,
        )


class Benchmark(BaseModel):
    """A list of items to be judged."""

    items: list[BenchmarkItem]
    name: str = "unnamed"

    def __iter__(self) -> Iterator[BenchmarkItem]:  # type: ignore[override]
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    @classmethod
    def from_jsonl(cls, path: str | Path, name: str | None = None) -> Benchmark:
        """Load a benchmark from a JSONL file. One JSON object per line."""
        path = Path(path)
        items: list[BenchmarkItem] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_no}: invalid JSON line: {exc}"
                    ) from exc
                items.append(BenchmarkItem.from_dict(row))
        return cls(items=items, name=name or path.stem)

    @classmethod
    def from_items(cls, items: Iterable[BenchmarkItem], name: str = "unnamed") -> Benchmark:
        return cls(items=list(items), name=name)

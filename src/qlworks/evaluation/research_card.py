"""因子研究卡 schema 与生成器。

研究卡把机制假设、事前/事后边界与实验身份绑定，作为离线研究档案；它不替代
准入候选池，也不授予生产上线资格。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from qlworks.experiment_identity import (
    ExperimentIdentity,
    experiment_id_from_identity,
)
from qlworks.mining.operator_spec import field_spec


CARD_SCHEMA_VERSION = "factor_research_card_v1"


def _string_tuple(
    value: Any,
    name: str,
    *,
    allow_scalar: bool = True,
    required: bool = True,
) -> tuple[str, ...]:
    """归一化必填文本序列，空值 fail-closed。"""
    if isinstance(value, str):
        values = (value,) if allow_scalar else tuple()
    elif isinstance(value, (list, tuple)):
        values = tuple(str(item).strip() for item in value)
    else:
        values = tuple()
    values = tuple(item for item in values if item)
    if not values and required:
        raise ValueError(f"研究卡缺少{name}")
    return values


def _normalise_dependency(item: Any) -> dict:
    """统一字段依赖为 source/freq/pit_lag/dim 规格。"""
    if isinstance(item, Mapping):
        raw = dict(item)
    elif hasattr(item, "source") or hasattr(item, "freq"):
        raw = field_spec(item)
    else:
        raise ValueError("研究卡数据依赖格式非法")
    required = ("name", "source", "freq", "pit_lag", "dim")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"研究卡数据依赖缺少字段: {missing}")
    name = str(raw["name"] or "").strip()
    source = str(raw["source"] or "").strip()
    freq = str(raw["freq"] or "").strip()
    if not name or not source or not freq:
        raise ValueError("研究卡数据依赖名称、来源、频率不能为空")
    try:
        pit_lag = int(raw["pit_lag"])
    except (TypeError, ValueError) as exc:
        raise ValueError("研究卡数据依赖 pit_lag 必须为非负整数") from exc
    if pit_lag < 0:
        raise ValueError("研究卡数据依赖 pit_lag 必须为非负整数")
    return {
        "name": name,
        "source": source,
        "freq": freq,
        "pit_lag": pit_lag,
        "dim": str(raw["dim"] or ""),
    }


@dataclass(frozen=True)
class FactorResearchCard:
    """不可变因子研究卡。"""

    factor_name: str
    experiment_id: str
    experiment_identity: dict
    mechanism_hypothesis: str
    expected_direction: int
    applicable_states: tuple[str, ...]
    invalidation_states: tuple[str, ...]
    data_dependencies: tuple[dict, ...]
    ex_ante: dict
    ex_post: dict
    falsifiability: tuple[str, ...]
    exit_conditions: tuple[str, ...]
    limitations: tuple[str, ...] = ()
    created_at: str = ""
    schema_version: str = CARD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """规范化并校验研究卡必需字段与实验身份绑定。"""
        name = str(self.factor_name or "").strip()
        if not name:
            raise ValueError("研究卡缺少因子名称")
        mechanism = str(self.mechanism_hypothesis or "").strip()
        if not mechanism:
            raise ValueError("研究卡缺少机制假设")
        try:
            direction = int(self.expected_direction)
        except (TypeError, ValueError) as exc:
            raise ValueError("研究卡预期方向必须为 +1 或 -1") from exc
        if direction not in (-1, 1):
            raise ValueError("研究卡预期方向必须为 +1 或 -1")
        if not isinstance(self.experiment_identity, Mapping) or not self.experiment_identity:
            raise ValueError("研究卡缺少实验身份绑定")
        identity = dict(self.experiment_identity)
        expected_id = experiment_id_from_identity(identity)
        if not self.experiment_id or self.experiment_id != expected_id:
            raise ValueError("研究卡实验身份与 experiment_id 不一致")
        states = _string_tuple(self.applicable_states, "适用状态")
        invalid_states = _string_tuple(self.invalidation_states, "失效状态")
        dependencies = tuple(_normalise_dependency(item) for item in self.data_dependencies)
        if not dependencies:
            raise ValueError("研究卡缺少数据依赖")
        if not isinstance(self.ex_ante, Mapping) or not self.ex_ante:
            raise ValueError("研究卡缺少事前说明")
        if not isinstance(self.ex_post, Mapping) or not self.ex_post:
            raise ValueError("研究卡缺少事后说明")
        falsifiability = _string_tuple(self.falsifiability, "可证伪条件")
        exits = _string_tuple(self.exit_conditions, "退出条件")
        limitations = _string_tuple(
            self.limitations, "限制", allow_scalar=True, required=False
        )
        if not limitations:
            limitations = ("当前为离线研究能力，待真实前向与实盘验收",)
        object.__setattr__(self, "factor_name", name)
        object.__setattr__(self, "mechanism_hypothesis", mechanism)
        object.__setattr__(self, "expected_direction", direction)
        object.__setattr__(self, "applicable_states", states)
        object.__setattr__(self, "invalidation_states", invalid_states)
        object.__setattr__(self, "data_dependencies", dependencies)
        object.__setattr__(self, "ex_ante", dict(self.ex_ante))
        object.__setattr__(self, "ex_post", dict(self.ex_post))
        object.__setattr__(self, "falsifiability", falsifiability)
        object.__setattr__(self, "exit_conditions", exits)
        object.__setattr__(self, "limitations", limitations)

    def to_dict(self) -> dict:
        """返回 JSON 友好且稳定的研究卡字典。"""
        return {
            "schema_version": self.schema_version,
            "factor_name": self.factor_name,
            "experiment_id": self.experiment_id,
            "experiment_identity": dict(self.experiment_identity),
            "mechanism_hypothesis": self.mechanism_hypothesis,
            "expected_direction": int(self.expected_direction),
            "applicable_states": list(self.applicable_states),
            "invalidation_states": list(self.invalidation_states),
            "data_dependencies": [dict(item) for item in self.data_dependencies],
            "ex_ante": dict(self.ex_ante),
            "ex_post": dict(self.ex_post),
            "falsifiability": list(self.falsifiability),
            "exit_conditions": list(self.exit_conditions),
            "limitations": list(self.limitations),
            "created_at": str(self.created_at or ""),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FactorResearchCard":
        """从字典恢复研究卡；缺字段直接 fail-closed。"""
        if not isinstance(payload, Mapping):
            raise TypeError("研究卡必须为映射")
        required = (
            "factor_name", "experiment_id", "experiment_identity",
            "mechanism_hypothesis", "expected_direction", "applicable_states",
            "invalidation_states", "data_dependencies", "ex_ante", "ex_post",
            "falsifiability", "exit_conditions",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"研究卡缺少字段: {missing}")
        return cls(
            factor_name=str(payload.get("factor_name") or ""),
            experiment_id=str(payload.get("experiment_id") or ""),
            experiment_identity=dict(payload.get("experiment_identity") or {}),
            mechanism_hypothesis=str(payload.get("mechanism_hypothesis") or ""),
            expected_direction=payload.get("expected_direction"),
            applicable_states=payload.get("applicable_states"),
            invalidation_states=payload.get("invalidation_states"),
            data_dependencies=tuple(payload.get("data_dependencies") or ()),
            ex_ante=dict(payload.get("ex_ante") or {}),
            ex_post=dict(payload.get("ex_post") or {}),
            falsifiability=payload.get("falsifiability"),
            exit_conditions=payload.get("exit_conditions"),
            limitations=tuple(payload.get("limitations") or ()),
            created_at=str(payload.get("created_at") or ""),
            schema_version=str(payload.get("schema_version") or CARD_SCHEMA_VERSION),
        )

    def version(self) -> str:
        """返回研究卡内容摘要，用于档案与 diff 追踪。"""
        raw = json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def validate_research_card(payload: Mapping[str, Any]) -> dict:
    """校验研究卡字典并返回规范化结果；非法必填项抛出 ValueError。"""
    return FactorResearchCard.from_dict(payload).to_dict()


def build_research_card(
    *,
    factor_name: str,
    identity: ExperimentIdentity | Mapping[str, Any],
    mechanism_hypothesis: str,
    expected_direction: int,
    applicable_states: Sequence[str],
    invalidation_states: Sequence[str],
    data_fields: Sequence[Any],
    ex_ante: Mapping[str, Any],
    ex_post: Mapping[str, Any],
    falsifiability: Sequence[str],
    exit_conditions: Sequence[str],
    limitations: Sequence[str] = (),
    created_at: str = "",
) -> FactorResearchCard:
    """由实验身份与字段规格生成研究卡。

    入参:
        identity: ExperimentIdentity 或身份字典；研究卡必须绑定实验身份。
        data_fields: FieldMeta 或其规格字典序列，保留 source/freq/pit_lag/dim。
        其余字段: 机制、状态、事前/事后、证伪与退出条件的显式说明。
    出参:
        通过 schema 校验的 FactorResearchCard。
    异常:
        任一必需说明缺失、身份不一致或字段依赖不完整时抛出 ValueError。
    """
    identity_payload = (
        dict(identity.to_dict())
        if isinstance(identity, ExperimentIdentity)
        else dict(identity or {})
    )
    experiment_id = experiment_id_from_identity(identity_payload)
    dependencies = tuple(
        field_spec(item) if not isinstance(item, Mapping) else dict(item)
        for item in data_fields
    )
    return FactorResearchCard(
        factor_name=factor_name,
        experiment_id=experiment_id,
        experiment_identity=identity_payload,
        mechanism_hypothesis=mechanism_hypothesis,
        expected_direction=expected_direction,
        applicable_states=tuple(applicable_states),
        invalidation_states=tuple(invalidation_states),
        data_dependencies=dependencies,
        ex_ante=dict(ex_ante),
        ex_post=dict(ex_post),
        falsifiability=tuple(falsifiability),
        exit_conditions=tuple(exit_conditions),
        limitations=tuple(limitations),
        created_at=created_at,
    )

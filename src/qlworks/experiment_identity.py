"""统一实验身份：把表达式与评估环境绑定为可复现的唯一标识。

[定位]
    表达式指纹只描述因子本身；同一表达式在不同语法版本、研究协议、数据快照、
    标签周期、股票资格规则或成本模型下，属于不同的实验，不能共用一份评估结论。

[口径]
    experiment_id 是规范化身份字段的稳定 SHA1 摘要。任一字段变化都会产生新 ID；
    账本按 experiment_id 保留历史评估，同时按 expression_fingerprint 关联表达式。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

from qlworks.mining.grammar import GRAMMAR_VERSION
from qlworks.pipeline_config import (
    COST_MODEL_VERSION,
    ELIGIBILITY_VERSION,
    RESEARCH_PROTOCOL_VERSION,
)

IDENTITY_SCHEMA_VERSION = "experiment_identity_v1"


def _json_text(payload: Mapping[str, Any]) -> str:
    """稳定序列化身份字典，保证跨进程、跨平台得到相同摘要。"""
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _text(value: Any) -> str:
    """把可选字段归一化为去空白字符串。"""
    return "" if value is None else str(value).strip()


def _date_text(value: Any) -> str:
    """把日期边界归一化为 YYYY-MM-DD 前缀。"""
    return _text(value)[:10]


def _timeframe(value: Any) -> Optional[int]:
    """把持有期归一化为正整数；无效值返回 None。"""
    if value is None or str(value).strip() == "":
        return None
    try:
        horizon = int(value)
    except (TypeError, ValueError):
        return None
    return horizon if horizon > 0 else None


@dataclass(frozen=True)
class ExperimentIdentity:
    """不可变实验身份。

    入参:
        expression_fingerprint: 表达式规范指纹。
        其余字段: 影响因子语义或评估结论的版本、窗口与引擎上下文。
    出参:
        experiment_id 返回稳定唯一标识；to_dict 返回可落盘字典。
    边界:
        任一环境字段变化都会改变 experiment_id，不要求表达式本身变化。
    异常:
        build_experiment_identity 对空表达式指纹抛出 ValueError。
    注意:
        该 ID 只标识实验，不授予因子准入资格。
    """

    expression_fingerprint: str
    grammar_version: str = GRAMMAR_VERSION
    research_protocol_version: str = RESEARCH_PROTOCOL_VERSION
    data_snapshot_id: str = ""
    qlib_source_sig: str = ""
    panel_version: str = ""
    label_version: str = ""
    cost_model_version: str = COST_MODEL_VERSION
    eligibility_version: str = ELIGIBILITY_VERSION
    engine: str = ""
    window_start: str = ""
    window_end: str = ""
    horizon: Optional[int] = None
    universe_version: str = ""
    searcher: str = ""
    trial_kind: str = ""
    weekly_ic_version: str = ""
    schema_version: str = IDENTITY_SCHEMA_VERSION

    def to_dict(self) -> dict:
        """返回可 JSON 序列化的身份字典。"""
        return asdict(self)

    def version(self) -> str:
        """返回 16 位十六进制稳定摘要。

        说明:
            新增的 universe_version/searcher/trial_kind/weekly_ic_version 为空时从摘要中省略，
            使历史身份字典重算结果保持不变；显式填写后参与摘要并隔离新实验。
        """
        payload_dict = self.to_dict()
        for key in (
            "universe_version", "searcher", "trial_kind", "weekly_ic_version"
        ):
            if not payload_dict.get(key):
                payload_dict.pop(key, None)
        payload = _json_text(payload_dict)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def experiment_id(self) -> str:
        """返回带前缀的实验唯一标识。"""
        return f"exp_{self.version()}"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentIdentity":
        """从落盘字典恢复身份；缺失字段保留空值，不做版本回退。"""
        if not isinstance(payload, Mapping):
            raise TypeError("experiment_identity 必须是映射")
        return cls(
            expression_fingerprint=_text(payload.get("expression_fingerprint")),
            grammar_version=_text(payload.get("grammar_version")),
            research_protocol_version=_text(payload.get("research_protocol_version")),
            data_snapshot_id=_text(payload.get("data_snapshot_id")),
            qlib_source_sig=_text(payload.get("qlib_source_sig")),
            panel_version=_text(payload.get("panel_version")),
            label_version=_text(payload.get("label_version")),
            cost_model_version=_text(payload.get("cost_model_version")),
            eligibility_version=_text(payload.get("eligibility_version")),
            engine=_text(payload.get("engine")),
            window_start=_date_text(payload.get("window_start")),
            window_end=_date_text(payload.get("window_end")),
            horizon=_timeframe(payload.get("horizon")),
            universe_version=_text(payload.get("universe_version")),
            searcher=_text(payload.get("searcher")),
            trial_kind=_text(payload.get("trial_kind")),
            weekly_ic_version=_text(payload.get("weekly_ic_version")),
            schema_version=_text(payload.get("schema_version")) or IDENTITY_SCHEMA_VERSION,
        )


def build_experiment_identity(
    expression_fingerprint: str,
    *,
    grammar_version: str = GRAMMAR_VERSION,
    research_protocol_version: str = RESEARCH_PROTOCOL_VERSION,
    data_snapshot_id: str = "",
    qlib_source_sig: str = "",
    panel_version: str = "",
    label_version: str = "",
    cost_model_version: str = COST_MODEL_VERSION,
    eligibility_version: str = ELIGIBILITY_VERSION,
    engine: str = "",
    window_start: str = "",
    window_end: str = "",
    horizon: Optional[int] = None,
    universe_version: str = "",
    searcher: str = "",
    trial_kind: str = "",
    weekly_ic_version: str = "",
) -> ExperimentIdentity:
    """构造统一实验身份。

    入参:
        expression_fingerprint: 表达式指纹，必填。
        grammar_version 等: 评估环境版本；默认取全流程单一事实源常量。
        window_start/window_end: 评估时间边界。
        horizon: 标签持有交易日数。
        universe_version: 股票池 PIT 定义版本。
        searcher: 搜索器或人工调参来源（template/random/gp/manual_grid 等）。
        trial_kind: 试验类型（auto/manual_retune/manual_revaluation 等）。
        weekly_ic_version: 周频 IC 聚合口径版本；旧结果需显式重评。
    出参:
        不可变 ExperimentIdentity。
    异常:
        表达式指纹为空时抛出 ValueError，避免生成无表达式锚点的实验 ID。
    注意:
        调用方不得把目录路径、绝对时间戳等非语义字段塞入身份。
    """
    fp = _text(expression_fingerprint)
    if not fp:
        raise ValueError("实验身份缺少 expression_fingerprint")
    return ExperimentIdentity(
        expression_fingerprint=fp,
        grammar_version=_text(grammar_version),
        research_protocol_version=_text(research_protocol_version),
        data_snapshot_id=_text(data_snapshot_id),
        qlib_source_sig=_text(qlib_source_sig),
        panel_version=_text(panel_version),
        label_version=_text(label_version),
        cost_model_version=_text(cost_model_version),
        eligibility_version=_text(eligibility_version),
        engine=_text(engine),
        window_start=_date_text(window_start),
        window_end=_date_text(window_end),
        horizon=_timeframe(horizon),
        universe_version=_text(universe_version),
        searcher=_text(searcher),
        trial_kind=_text(trial_kind),
        weekly_ic_version=_text(weekly_ic_version),
    )


def experiment_id_from_identity(identity: Mapping[str, Any] | ExperimentIdentity) -> str:
    """从身份对象或落盘字典重算 experiment_id。"""
    if isinstance(identity, ExperimentIdentity):
        return identity.experiment_id
    if not identity:
        return ""
    return ExperimentIdentity.from_dict(identity).experiment_id


def expression_fingerprint(expression: str, fallback: str = "") -> str:
    """为因子表达式生成稳定指纹。

    入参:
        expression: Qlib 表达式文本。
        fallback: 调用方已有指纹（如挖掘账本指纹），非空时优先使用。
    出参:
        16 位十六进制指纹；表达式为空时返回空串。
    异常:
        解析失败时退化为去空白表达式文本的 SHA1，不阻断评测。
    注意:
        可解析表达式复用 mining.grammar 的规范指纹，保持全链路一致。
    """
    fallback_text = _text(fallback)
    if fallback_text:
        return fallback_text
    text = _text(expression)
    if not text:
        return ""
    try:
        from qlworks.mining import grammar as _grammar

        return _grammar.fingerprint(_grammar.parse(text))
    except Exception:
        compact = "".join(text.split())
        return hashlib.sha1(compact.encode("utf-8")).hexdigest()[:16]

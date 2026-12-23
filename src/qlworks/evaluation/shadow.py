"""离线 shadow / champion-challenger 比较。

复用阶段 1 冻结模型消融：同一数据、模型配置、随机种子与交易规则下，对比
原池（champion）与加入候选后的新池（challenger）。本模块不启动真实 shadow
服务，也不自动修改生产池。
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from qlworks.models.ablation import FrozenAblationSpec, run_frozen_ablation


def run_shadow_comparison(
    *,
    panel,
    label,
    champion_features: Sequence[str],
    challenger_features: Sequence[str],
    spec: FrozenAblationSpec,
    model_config: Mapping[str, Any] | None = None,
    model_factory: Callable[[Mapping[str, Any], int], Any] | None = None,
    verify_reproducibility: bool = True,
) -> dict:
    """比较原池与新池，返回可复现的离线 shadow 报告。

    入参:
        panel/label: 同一切分可用的特征面板与标签。
        champion_features: 原池特征列表。
        challenger_features: 新池特征列表，必须完整包含原池并至少新增一个候选。
        spec: 冻结切分、种子与交易规则。
        model_config/model_factory: 冻结模型配置与可注入模型工厂。
        verify_reproducibility: 是否以相同输入再跑一次并比对指标，验证可复现声明。
    出参:
        含 champion/challenger 指标、差值、公平性标记与离线证据状态的字典。
    边界:
        新池不得删除原池特征，确保比较只体现新增候选的增量影响。
    异常:
        特征列表非法、原池未完整包含或模型/切分输入缺失时 fail-closed。
    """
    champion = list(dict.fromkeys(str(x) for x in champion_features))
    challenger = list(dict.fromkeys(str(x) for x in challenger_features))
    if not champion or not challenger:
        raise ValueError("champion_features 与 challenger_features 不能为空")
    missing = [name for name in champion if name not in challenger]
    if missing:
        raise ValueError(f"challenger_features 必须包含全部原池特征，缺少: {missing}")
    new_features = [name for name in challenger if name not in champion]
    if not new_features:
        raise ValueError("challenger_features 至少包含一个新增候选特征")

    result = run_frozen_ablation(
        panel=panel,
        label=label,
        original_features=champion,
        candidate_features=new_features,
        spec=spec,
        model_config=model_config,
        model_factory=model_factory,
    )
    reproducibility_verified = bool(verify_reproducibility)
    if verify_reproducibility:
        replay = run_frozen_ablation(
            panel=panel,
            label=label,
            original_features=champion,
            candidate_features=new_features,
            spec=spec,
            model_config=model_config,
            model_factory=model_factory,
        )
        reproducible = bool(
            replay["arms"] == result["arms"]
            and replay["spec_fingerprint"] == result["spec_fingerprint"]
        )
        reproducibility_check = "two_run_exact_arms"
    else:
        reproducible = None
        reproducibility_check = "not_requested"
    evidence_status = (
        "offline_shadow_only" if reproducible is True
        else (
            "offline_shadow_not_reproducible" if reproducible is False
            else "offline_shadow_unverified"
        )
    )
    return {
        "schema_version": "offline_shadow_v1",
        "spec_fingerprint": result["spec_fingerprint"],
        "spec": result["spec"],
        "label_isolation": result["label_isolation"],
        "champion_features": champion,
        "challenger_features": challenger,
        "added_features": new_features,
        "champion": result["arms"]["original"],
        "challenger": result["arms"]["original_plus_candidate"],
        "delta": result["delta"],
        "same_data": True,
        "same_model": True,
        "same_trading_rules": True,
        "reproducible": reproducible,
        "reproducibility_verified": reproducibility_verified,
        "reproducibility_check": reproducibility_check,
        "frozen": True,
        "hyperparameter_tuning": False,
        "auto_promote_allowed": False,
        "evidence_status": evidence_status,
        "limitations": [
            "离线合成或提供面板结果，不代表真实前向表现",
            "不启动真实 shadow 服务，不自动修改生产候选池",
        ],
    }

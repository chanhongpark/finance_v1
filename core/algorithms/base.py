"""
Unified Algorithm interface, Signal, Condition, and Parameter schema (R4.1, R4.2, R14).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd

from core.ledger.models import Lot, utc_now_iso


class Market(str, Enum):
    KR = "KR"
    US = "US"


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class PriceType(str, Enum):
    LIMIT = "지정가"
    MARKET = "시장가"
    LOC = "LOC"
    # KR-only regular order types
    CONDITIONAL_LIMIT = "조건부지정가"
    BEST_LIMIT = "최유리지정가"
    PRIORITY_LIMIT = "최우선지정가"
    # KR-only after-hours order types (shown only after KR regular close)
    AFTER_HOURS_CLOSE = "장후시간외종가"
    AFTER_MARKET_LIMIT = "애프터마켓지정가"
    AFTER_MARKET_BEST = "애프터마켓최유리지정가"
    AFTER_MARKET_PRIORITY = "애프터마켓최우선지정가"
    # US-only order types
    LOO = "LOO"
    MOO = "MOO"
    MOC = "MOC"
    US_DAYTIME_LIMIT = "주간거래지정가"

    @property
    def requires_price(self) -> bool:
        """Whether the user-specified unit price is sent to the broker (False => price is broker-determined)."""
        return self in {
            PriceType.LIMIT,
            PriceType.LOC,
            PriceType.CONDITIONAL_LIMIT,
            PriceType.LOO,
            PriceType.AFTER_MARKET_LIMIT,
            PriceType.US_DAYTIME_LIMIT,
        }


# Order types supported per (market, side) by KIS Open API during regular sessions.
# KR: ORD_DVSN 00/01/02/03/04 (+ 06 after close, 41/44/47 KRX after-market),
# US: ORD_DVSN 00/32/34 (BUY), 00/31/32/33/34 (SELL).
SUPPORTED_PRICE_TYPES: Dict[tuple, List[PriceType]] = {
    ("KR", "BUY"): [PriceType.LIMIT, PriceType.MARKET, PriceType.CONDITIONAL_LIMIT, PriceType.BEST_LIMIT, PriceType.PRIORITY_LIMIT],
    ("KR", "SELL"): [PriceType.LIMIT, PriceType.MARKET, PriceType.CONDITIONAL_LIMIT, PriceType.BEST_LIMIT, PriceType.PRIORITY_LIMIT],
    ("US", "BUY"): [PriceType.LIMIT, PriceType.LOC, PriceType.LOO],
    ("US", "SELL"): [PriceType.LIMIT, PriceType.LOC, PriceType.LOO, PriceType.MOC, PriceType.MOO],
}

KR_AFTER_HOURS_PRICE_TYPES = frozenset({
    PriceType.AFTER_HOURS_CLOSE,
    PriceType.AFTER_MARKET_LIMIT,
    PriceType.AFTER_MARKET_BEST,
    PriceType.AFTER_MARKET_PRIORITY,
})

US_DAYTIME_PRICE_TYPES = frozenset({
    PriceType.US_DAYTIME_LIMIT,
})

PRICE_TYPE_HELP: Dict[PriceType, str] = {
    PriceType.LIMIT: "지정한 가격 이하(매수)/이상(매도)에서만 체결",
    PriceType.MARKET: "가격 지정 없이 즉시 체결 (가격은 참고용 추정치)",
    PriceType.LOC: "Limit-On-Close: 종가가 지정가 이하(매수)/이상(매도)일 때 종가로 체결",
    PriceType.CONDITIONAL_LIMIT: "장중 지정가로 주문, 미체결 시 장 마감 동시호가에 시장가로 전환",
    PriceType.BEST_LIMIT: "주문 시점 상대 호가의 최우선 가격으로 지정가 주문",
    PriceType.PRIORITY_LIMIT: "주문 시점 자기 방향 호가의 최우선 가격으로 지정가 주문",
    PriceType.AFTER_HOURS_CLOSE: "장후 시간외 종가 (15:40~16:00): 당일 종가로 체결 (가격 자동 지정)",
    PriceType.AFTER_MARKET_LIMIT: "KRX 애프터마켓 지정가 (16:00~20:00): 지정한 가격 이하(매수)/이상(매도) 체결",
    PriceType.AFTER_MARKET_BEST: "KRX 애프터마켓 최유리지정가 (16:00~20:00): 상대 최우선 호가로 체결",
    PriceType.AFTER_MARKET_PRIORITY: "KRX 애프터마켓 최우선지정가 (16:00~20:00): 자기 방향 최우선 호가로 체결",
    PriceType.LOO: "Limit-On-Open: 시가가 지정가 조건을 충족하면 시가로 체결",
    PriceType.MOO: "Market-On-Open: 장 시작 시가로 체결 (매도 전용)",
    PriceType.MOC: "Market-On-Close: 장 마감 종가로 체결 (매도 전용)",
    PriceType.US_DAYTIME_LIMIT: "미국 주간거래 지정가 (KST 10:00~18:00 · 서머타임 09:00~17:00): 지정한 가격 이하(매수)/이상(매도) 체결 (실전 계좌 전용)",
}


def get_supported_price_types(
    market: str,
    side: str,
    *,
    kr_after_hours: Optional[str] = None,
    us_daytime: Optional[str] = None,
) -> List[PriceType]:
    """
    Return selectable PriceTypes for (market, side).
    For KR, returns ONLY the order type(s) actually accepted in the active session phase:
    - 'AFTER_CLOSE' (15:40~16:00): [AFTER_HOURS_CLOSE]
    - 'AFTER_MARKET' (16:00~20:00): [AFTER_MARKET_LIMIT, AFTER_MARKET_BEST, AFTER_MARKET_PRIORITY]
    - None (regular / other): regular 5 types
    For US, returns [US_DAYTIME_LIMIT] when `us_daytime == 'DAYTIME'`, else regular US types.
    """
    mkt = market.upper()
    if mkt == "KR":
        if kr_after_hours == "AFTER_CLOSE":
            return [PriceType.AFTER_HOURS_CLOSE]
        if kr_after_hours == "AFTER_MARKET":
            return [
                PriceType.AFTER_MARKET_LIMIT,
                PriceType.AFTER_MARKET_BEST,
                PriceType.AFTER_MARKET_PRIORITY,
            ]
    elif mkt == "US":
        if us_daytime == "DAYTIME":
            return [PriceType.US_DAYTIME_LIMIT]
    return list(SUPPORTED_PRICE_TYPES[(mkt, side.upper())])


def validate_price_type_for_phase(
    market: str,
    side: str,
    price_type: PriceType,
    *,
    kr_after_hours: Optional[str] = None,
    us_daytime: Optional[str] = None,
) -> Optional[str]:
    """Return an error message if `price_type` is not allowed in the current phase, else None."""
    allowed = get_supported_price_types(
        market,
        side,
        kr_after_hours=kr_after_hours,
        us_daytime=us_daytime,
    )
    if price_type not in allowed:
        allowed_labels = ", ".join(p.value for p in allowed)
        return (
            f"현재 시간대에서는 '{price_type.value}' 주문을 제출할 수 없습니다 "
            f"(현재 허용 유형: {allowed_labels}). 팝업을 닫고 다시 열어 주세요."
        )
    return None


@dataclass(frozen=True)
class Condition:
    """Single auditable rule evaluation shown in tooltips and Signals sheet (R4.2)."""
    name: str
    value: Any
    threshold: Any
    op: str
    passed: bool
    desc: str

    def format_badge(self) -> str:
        icon = "✅" if self.passed else "❌"
        return f"{self.name}={self.value} {self.op} {self.threshold} {icon}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "threshold": self.threshold,
            "op": self.op,
            "passed": bool(self.passed),
            "desc": self.desc,
        }


@dataclass(frozen=True)
class ParamSpec:
    """Self-describing parameter schema used to auto-generate UI inputs & tooltips (R3.2, R4.1)."""
    key: str
    label: str
    param_type: str                 # "int" | "float" | "bool" | "select"
    default: Any
    description: str
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    step: Optional[float] = None
    options: Optional[List[Any]] = None


@dataclass
class Signal:
    """Standardized entry/exit trading signal emitted by any Algorithm (R4.1)."""
    action: SignalAction
    algo_id: str
    algo_version: str
    symbol: str
    market: Market
    price_type: PriceType
    price: float
    qty: Optional[int] = None
    qty_ratio: Optional[float] = None
    conditions: List[Condition] = field(default_factory=list)
    score: float = 0.0
    reason_text: str = ""
    ts: str = field(default_factory=utc_now_iso)
    lot_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def conditions_as_dicts(self) -> List[Dict[str, Any]]:
        return [c.to_dict() for c in self.conditions]

    def format_conditions_tooltip(self) -> str:
        if not self.conditions:
            return self.reason_text
        lines = [c.format_badge() for c in self.conditions]
        if self.reason_text:
            lines.append(f"— {self.reason_text}")
        return "\n".join(lines)


class Algorithm(ABC):
    """
    Base class for all KR & US trading algorithms (R4.1).

    Every algorithm is responsible for BOTH entry (`evaluate_entry`) and
    exit (`evaluate_exit`) of its own lots. Under R14, `evaluate_exit` always
    runs using the latest registered version of the algorithm.
    """
    id: str = ""
    version: str = "1.0.0"
    icon: str = ""
    name: str = ""
    description: str = ""
    market: Market = Market.KR
    params_schema: List[ParamSpec] = []

    @staticmethod
    def _diag(extra: Optional[Dict[str, Any]], *conditions: Condition, note: str = "") -> None:
        """
        Record evaluated conditions (passed AND failed) and notes into `extra['diagnostics']`
        so screening can explain per symbol why no signal was produced. No-op without a sink.
        """
        sink = (extra or {}).get("diagnostics")
        if sink is None:
            return
        sink.setdefault("conditions", []).extend(conditions)
        if note:
            sink.setdefault("notes", []).append(note)

    def get_default_params(self) -> Dict[str, Any]:
        return {spec.key: spec.default for spec in self.params_schema}

    def merge_params(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        merged = self.get_default_params()
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    merged[k] = v
        return merged

    def build_help_text(self) -> str:
        """Auto-generate tooltip help text directly from algorithm metadata (R3.2)."""
        lines = [f"**{self.name}** (v{self.version} / {self.market.value})", self.description]
        if self.params_schema:
            lines.append("")
            lines.append("주요 파라미터:")
            for spec in self.params_schema[:5]:
                lines.append(f"- {spec.label}: {spec.description} (기본값: {spec.default})")
        return "\n".join(lines)

    @abstractmethod
    def evaluate_entry(
        self,
        symbol: str,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        """Evaluate whether to enter (or add to) a position in `symbol`."""

    @abstractmethod
    def evaluate_exit(
        self,
        lot: Lot,
        data: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Signal]:
        """Evaluate whether to partially or fully exit an existing `lot`."""

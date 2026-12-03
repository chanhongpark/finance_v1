"""
Fundamental "3-up" (증수·증익·증배) data for the Fujimoto 1:2:6 strategy (audit B-1).

Source: DART OpenAPI (금융감독원 전자공시) annual business reports (reprt_code=11011)
- fnlttSinglAcnt.json : 매출액 / 영업이익 / 당기순이익 (당기 vs 전기)
- alotMatter.json     : 보통주 주당 현금배당금(원) (당기 vs 전기)

Look-ahead safety: only business reports for fiscal years strictly before `as_of.year` are used,
and the latest year that DART actually returns (i.e. already filed) is selected.
"""
from __future__ import annotations

import io
import json
import logging
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

DART_BASE = "https://opendart.fss.or.kr/api"
ANNUAL_REPORT_CODE = "11011"
SNAPSHOT_TTL_SECONDS = 7 * 86400.0
CORP_CODE_TTL_SECONDS = 30 * 86400.0

_REVENUE_NAMES = ("매출액", "수익(매출액)", "영업수익", "매출")
_OP_INCOME_NAMES = ("영업이익", "영업이익(손실)")
_NET_INCOME_NAMES = ("당기순이익", "당기순이익(손실)")
_DPS_LABEL = "주당 현금배당금"


@dataclass(frozen=True)
class FundamentalSnapshot:
    """Annual fundamentals for one KR symbol (current vs previous fiscal year)."""
    symbol: str
    fiscal_year: int
    revenue: Optional[float]
    prev_revenue: Optional[float]
    op_income: Optional[float]
    prev_op_income: Optional[float]
    net_income: Optional[float]
    prev_net_income: Optional[float]
    dps: Optional[float]
    prev_dps: Optional[float]
    source: str = "DART"
    fetched_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FundamentalSnapshot":
        fields = cls.__dataclass_fields__.keys()
        return cls(**{k: data.get(k) for k in fields})


@dataclass(frozen=True)
class ThreeUpResult:
    passed: bool
    revenue_up: bool
    profit_up: bool
    dividend_up: bool
    summary: str


def _gt(curr: Optional[float], prev: Optional[float]) -> bool:
    return curr is not None and prev is not None and float(curr) > float(prev)


def evaluate_three_up(snapshot: Optional[FundamentalSnapshot]) -> ThreeUpResult:
    """
    증수: 매출액 증가 / 증익: 영업이익 증가 & 흑자 (영업이익 미제공 시 당기순이익) / 증배: 현금 DPS 증가 & > 0.
    Missing data always fails (fail-closed).
    """
    if snapshot is None:
        return ThreeUpResult(False, False, False, False, "재무 데이터 없음(3증 확인 불가)")

    revenue_up = _gt(snapshot.revenue, snapshot.prev_revenue)
    if snapshot.op_income is not None and snapshot.prev_op_income is not None:
        profit_up = _gt(snapshot.op_income, snapshot.prev_op_income) and float(snapshot.op_income) > 0
        profit_label = "영업이익"
    else:
        profit_up = _gt(snapshot.net_income, snapshot.prev_net_income) and float(snapshot.net_income or 0) > 0
        profit_label = "순이익"
    dividend_up = _gt(snapshot.dps, snapshot.prev_dps) and float(snapshot.dps or 0) > 0

    def _mark(ok: bool) -> str:
        return "O" if ok else "X"

    summary = (
        f"FY{snapshot.fiscal_year} 증수{_mark(revenue_up)}·증익({profit_label}){_mark(profit_up)}·"
        f"증배{_mark(dividend_up)}"
    )
    return ThreeUpResult(revenue_up and profit_up and dividend_up, revenue_up, profit_up, dividend_up, summary)


def _parse_amount(raw: Any) -> Optional[float]:
    s = str(raw if raw is not None else "").replace(",", "").strip()
    if not s or s in {"-", "—"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _pick_account(items: List[Dict[str, Any]], names: Tuple[str, ...]) -> Tuple[Optional[float], Optional[float]]:
    """Return (thstrm, frmtrm) for the first matching account, preferring consolidated (CFS) statements."""
    for fs_div in ("CFS", "OFS"):
        for name in names:
            for it in items:
                if str(it.get("fs_div", "")).upper() != fs_div:
                    continue
                if str(it.get("sj_div", "IS")).upper() not in {"IS", "CIS"}:
                    continue
                if str(it.get("account_nm", "")).strip() == name:
                    return _parse_amount(it.get("thstrm_amount")), _parse_amount(it.get("frmtrm_amount"))
    return None, None


def _pick_dps(items: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    for it in items:
        se = str(it.get("se", "")).replace(" ", "")
        knd = str(it.get("stock_knd", "보통주")).strip()
        if _DPS_LABEL.replace(" ", "") in se and (not knd or "보통" in knd):
            return _parse_amount(it.get("thstrm")), _parse_amount(it.get("frmtrm"))
    return None, None


HttpGet = Callable[[str, Dict[str, Any]], requests.Response]


class DartFundamentalProvider:
    """DART OpenAPI-backed 3-up fundamentals with local JSON cache under data/shared/fundamentals."""

    def __init__(
        self,
        api_key: str,
        cache_dir: Path | str = Path("data") / "shared" / "fundamentals",
        http_get: Optional[HttpGet] = None,
        timeout: float = 10.0,
        min_interval_seconds: float = 0.1,
    ) -> None:
        if not api_key:
            raise ValueError("DART API key is required")
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._http_get = http_get or (lambda url, params: requests.get(url, params=params, timeout=self.timeout))
        self._min_interval = float(min_interval_seconds)
        self._last_call = 0.0
        self._corp_codes: Optional[Dict[str, str]] = None
        self._memo: Dict[str, Optional[FundamentalSnapshot]] = {}

    # ---------------- HTTP ----------------
    def _get(self, endpoint: str, params: Dict[str, Any]) -> requests.Response:
        wait = self._min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()
        resp = self._http_get(f"{DART_BASE}/{endpoint}", {"crtfc_key": self.api_key, **params})
        resp.raise_for_status()
        return resp

    def _get_json(self, endpoint: str, params: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        body = self._get(endpoint, params).json()
        status = str(body.get("status", ""))
        if status == "013":  # 조회된 데이터 없음 (not filed yet)
            return None
        if status != "000":
            raise RuntimeError(f"DART {endpoint} error ({status}): {body.get('message', '')}")
        return list(body.get("list", []) or [])

    # ---------------- corp code map ----------------
    def _corp_code_path(self) -> Path:
        return self.cache_dir / "corp_codes.json"

    def _load_corp_codes(self) -> Dict[str, str]:
        if self._corp_codes is not None:
            return self._corp_codes
        path = self._corp_code_path()
        if path.exists() and (time.time() - path.stat().st_mtime) < CORP_CODE_TTL_SECONDS:
            try:
                self._corp_codes = json.loads(path.read_text(encoding="utf-8"))
                return self._corp_codes
            except (OSError, json.JSONDecodeError):
                pass
        resp = self._get("corpCode.xml", {})
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            xml_bytes = zf.read(zf.namelist()[0])
        mapping: Dict[str, str] = {}
        for node in ET.fromstring(xml_bytes).iter("list"):
            stock_code = (node.findtext("stock_code") or "").strip()
            corp_code = (node.findtext("corp_code") or "").strip()
            if stock_code and corp_code:
                mapping[stock_code] = corp_code
        path.write_text(json.dumps(mapping), encoding="utf-8")
        self._corp_codes = mapping
        return mapping

    # ---------------- snapshot ----------------
    def _snapshot_path(self, symbol: str) -> Path:
        return self.cache_dir / f"KR_{symbol}.json"

    def _load_cached_snapshot(self, symbol: str, as_of: date) -> Tuple[bool, Optional[FundamentalSnapshot]]:
        path = self._snapshot_path(symbol)
        if not path.exists() or (time.time() - path.stat().st_mtime) >= SNAPSHOT_TTL_SECONDS:
            return False, None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, None
        if data.get("missing"):
            return True, None
        snap = FundamentalSnapshot.from_dict(data)
        if int(snap.fiscal_year or 0) >= as_of.year:
            return False, None
        return True, snap

    def _save_snapshot(self, symbol: str, snap: Optional[FundamentalSnapshot]) -> None:
        payload = snap.to_dict() if snap is not None else {"symbol": symbol, "missing": True}
        self._snapshot_path(symbol).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _fetch_year(self, corp_code: str, symbol: str, year: int) -> Optional[FundamentalSnapshot]:
        accounts = self._get_json(
            "fnlttSinglAcnt.json",
            {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": ANNUAL_REPORT_CODE},
        )
        if not accounts:
            return None
        dividends = self._get_json(
            "alotMatter.json",
            {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": ANNUAL_REPORT_CODE},
        ) or []
        rev, prev_rev = _pick_account(accounts, _REVENUE_NAMES)
        op, prev_op = _pick_account(accounts, _OP_INCOME_NAMES)
        net, prev_net = _pick_account(accounts, _NET_INCOME_NAMES)
        dps, prev_dps = _pick_dps(dividends)
        return FundamentalSnapshot(
            symbol=symbol,
            fiscal_year=year,
            revenue=rev,
            prev_revenue=prev_rev,
            op_income=op,
            prev_op_income=prev_op,
            net_income=net,
            prev_net_income=prev_net,
            dps=dps,
            prev_dps=prev_dps,
            fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def get_snapshot(self, symbol: str, as_of: Optional[date] = None) -> Optional[FundamentalSnapshot]:
        """Return the latest filed annual snapshot before `as_of`, or None if unavailable (fail-closed)."""
        sym = str(symbol).strip()
        if sym.isdigit() and len(sym) < 6:
            sym = sym.zfill(6)
        target = as_of or date.today()
        memo_key = f"{sym}@{target.year}"
        if memo_key in self._memo:
            return self._memo[memo_key]

        hit, cached = self._load_cached_snapshot(sym, target)
        if hit:
            self._memo[memo_key] = cached
            return cached

        try:
            corp_code = self._load_corp_codes().get(sym)
            snap: Optional[FundamentalSnapshot] = None
            if corp_code:
                for year in (target.year - 1, target.year - 2):
                    snap = self._fetch_year(corp_code, sym, year)
                    if snap is not None:
                        break
        except Exception as exc:
            # Transient failure: do not cache, do not pass the filter
            logger.warning("DART fundamentals fetch failed for %s: %s", sym, exc)
            return None

        self._save_snapshot(sym, snap)
        self._memo[memo_key] = snap
        return snap

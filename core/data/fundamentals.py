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
import re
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
MISSING_SNAPSHOT_TTL_SECONDS = 3600.0
CORP_CODE_TTL_SECONDS = 30 * 86400.0
_CACHE_SCHEMA_VERSION = 2

_REVENUE_NAMES = ("매출액", "수익(매출액)", "영업수익", "매출", "수익")
_OP_INCOME_NAMES = ("영업이익", "영업이익(손실)")
_NET_INCOME_NAMES = ("당기순이익", "당기순이익(손실)", "당기순이익(손실)의 귀속", "연결당기순이익")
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


def evaluate_three_up(
    snapshot: Optional[FundamentalSnapshot],
    missing_reason: str = "",
) -> ThreeUpResult:
    """
    증수: 매출액 증가 / 증익: 영업이익 증가 & 흑자 (영업이익 미제공 시 당기순이익) / 증배: 현금 DPS 증가 & > 0.
    Missing data always fails (fail-closed).
    """
    if snapshot is None:
        detail = str(missing_reason or "").strip()
        msg = f"재무 데이터 없음({detail})" if detail else "재무 데이터 없음(3증 확인 불가)"
        return ThreeUpResult(False, False, False, False, msg)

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


def _normalize_account_name(raw: Any) -> str:
    """Strip whitespace and leading Roman-numeral/index prefixes (e.g. 'Ⅰ. 매출액' -> '매출액')."""
    s = str(raw or "").strip()
    if "." in s[:5]:
        prefix, rest = s.split(".", 1)
        if prefix.strip() in {"I", "II", "III", "IV", "V", "VI", "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ", "1", "2", "3", "4", "5"}:
            s = rest.strip()
    return "".join(s.split())


def _pick_account(items: List[Dict[str, Any]], names: Tuple[str, ...]) -> Tuple[Optional[float], Optional[float]]:
    """Return (thstrm, frmtrm) for the first matching account, preferring consolidated (CFS) statements."""
    normalized_targets = tuple(_normalize_account_name(n) for n in names)
    for fs_div in ("CFS", "OFS"):
        for raw_name, norm_name in zip(names, normalized_targets):
            for it in items:
                if str(it.get("fs_div", "")).upper() != fs_div:
                    continue
                if str(it.get("sj_div", "IS")).upper() not in {"IS", "CIS"}:
                    continue
                acct = str(it.get("account_nm", "")).strip()
                if acct == raw_name or _normalize_account_name(acct) == norm_name:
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

_API_KEY_RE = re.compile(r"(crtfc_key=)[^&\s\"')]+", re.IGNORECASE)


def _redact_api_key(text: Any) -> str:
    return _API_KEY_RE.sub(r"\1***", str(text or ""))


def _summarize_exception(exc: Exception) -> str:
    """Short, key-safe Korean diagnostic message for UI display."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return "DART 서버 연결 시간 초과(해외 IP 차단 또는 지연)"
    if isinstance(exc, requests.exceptions.Timeout):
        return "DART 서버 응답 시간 초과"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "DART 서버 연결 실패"
    msg = _redact_api_key(exc)
    return msg[:120] if len(msg) > 120 else msg


class DartFundamentalProvider:
    """DART OpenAPI-backed 3-up fundamentals with local JSON cache under data/shared/fundamentals."""

    def __init__(
        self,
        api_key: str,
        cache_dir: Path | str = Path("data") / "shared" / "fundamentals",
        http_get: Optional[HttpGet] = None,
        timeout: float = 15.0,
        min_interval_seconds: float = 0.1,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("DART API key is required")
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)
        self._custom_http_get = http_get
        self._http_get = http_get or (lambda url, params: requests.get(url, params=params, timeout=self.timeout))
        self._min_interval = float(min_interval_seconds)
        self._max_retries = max(0, int(max_retries))
        self._last_call = 0.0
        self._corp_codes: Optional[Dict[str, str]] = None
        self._memo: Dict[str, Optional[FundamentalSnapshot]] = {}
        self._last_errors: Dict[str, str] = {}

    def get_last_error(self, symbol: str) -> str:
        sym = str(symbol).strip()
        if sym.isdigit() and len(sym) < 6:
            sym = sym.zfill(6)
        return self._last_errors.get(sym, "")

    # ---------------- HTTP ----------------
    def _get(self, endpoint: str, params: Dict[str, Any], *, read_timeout: Optional[float] = None) -> requests.Response:
        full_url = f"{DART_BASE}/{endpoint}"
        full_params = {"crtfc_key": self.api_key, **params}
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                if self._custom_http_get is not None:
                    resp = self._custom_http_get(full_url, full_params)
                else:
                    t_read = float(read_timeout) if read_timeout is not None else max(self.timeout, 20.0)
                    resp = requests.get(full_url, params=full_params, timeout=(self.timeout, t_read))
                resp.raise_for_status()
                return resp
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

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
        resp = self._get("corpCode.xml", {}, read_timeout=max(self.timeout, 45.0))
        try:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                xml_bytes = zf.read(zf.namelist()[0])
        except zipfile.BadZipFile:
            # OpenDART returns an XML error document (HTTP 200) instead of a ZIP on invalid key / rate limit
            try:
                root = ET.fromstring(resp.content)
                status = (root.findtext("status") or "").strip()
                message = (root.findtext("message") or "").strip()
                if status:
                    raise RuntimeError(f"DART corpCode.xml error ({status}): {message}")
            except ET.ParseError:
                pass
            raise RuntimeError("DART corpCode.xml 응답이 올바른 ZIP 형식이 아닙니다")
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

    def _load_cached_snapshot(self, symbol: str, as_of: date) -> Tuple[bool, Optional[FundamentalSnapshot], str]:
        path = self._snapshot_path(symbol)
        if not path.exists():
            return False, None, ""
        age = time.time() - path.stat().st_mtime
        if age >= SNAPSHOT_TTL_SECONDS:
            return False, None, ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, None, ""
        if data.get("missing"):
            if age >= MISSING_SNAPSHOT_TTL_SECONDS or int(data.get("schema", 1)) < _CACHE_SCHEMA_VERSION:
                return False, None, ""
            return True, None, str(data.get("reason", "") or "DART 사업보고서 미조회")
        snap = FundamentalSnapshot.from_dict(data)
        if int(snap.fiscal_year or 0) >= as_of.year:
            return False, None, ""
        return True, snap, ""

    def _save_snapshot(self, symbol: str, snap: Optional[FundamentalSnapshot], reason: str = "") -> None:
        if snap is not None:
            payload: Dict[str, Any] = snap.to_dict()
        else:
            payload = {"symbol": symbol, "missing": True, "schema": _CACHE_SCHEMA_VERSION, "reason": reason}
        self._snapshot_path(symbol).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _fetch_full_accounts(self, corp_code: str, year: int) -> List[Dict[str, Any]]:
        """Fallback to fnlttSinglAcntAll.json (full XBRL statement) when fnlttSinglAcnt.json has no IS rows."""
        combined: List[Dict[str, Any]] = []
        for fs_div in ("CFS", "OFS"):
            rows = self._get_json(
                "fnlttSinglAcntAll.json",
                {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": ANNUAL_REPORT_CODE, "fs_div": fs_div},
            )
            if not rows:
                continue
            for it in rows:
                if not it.get("fs_div"):
                    it = {**it, "fs_div": fs_div}
                combined.append(it)
            if combined:
                break
        return combined

    def _fetch_year(self, corp_code: str, symbol: str, year: int) -> Optional[FundamentalSnapshot]:
        accounts = self._get_json(
            "fnlttSinglAcnt.json",
            {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": ANNUAL_REPORT_CODE},
        )
        rev, prev_rev = _pick_account(accounts or [], _REVENUE_NAMES)
        op, prev_op = _pick_account(accounts or [], _OP_INCOME_NAMES)
        net, prev_net = _pick_account(accounts or [], _NET_INCOME_NAMES)

        if not accounts or (rev is None and op is None and net is None):
            full_accounts = self._fetch_full_accounts(corp_code, year)
            if full_accounts:
                accounts = full_accounts
                rev, prev_rev = _pick_account(accounts, _REVENUE_NAMES)
                op, prev_op = _pick_account(accounts, _OP_INCOME_NAMES)
                net, prev_net = _pick_account(accounts, _NET_INCOME_NAMES)

        if not accounts:
            return None
        dividends = self._get_json(
            "alotMatter.json",
            {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": ANNUAL_REPORT_CODE},
        ) or []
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

        hit, cached, cached_reason = self._load_cached_snapshot(sym, target)
        if hit:
            if cached is None and cached_reason:
                self._last_errors[sym] = cached_reason
            else:
                self._last_errors.pop(sym, None)
            self._memo[memo_key] = cached
            return cached

        missing_reason = ""
        try:
            corp_code = self._load_corp_codes().get(sym)
            snap: Optional[FundamentalSnapshot] = None
            if not corp_code:
                missing_reason = f"DART 고유번호 없음({sym})"
            else:
                years = (target.year - 1, target.year - 2)
                for year in years:
                    snap = self._fetch_year(corp_code, sym, year)
                    if snap is not None:
                        break
                if snap is None:
                    missing_reason = f"DART 사업보고서 미조회(FY{years[0]}·FY{years[1]})"
        except Exception as exc:
            # Transient failure: do not cache, do not pass the filter, redact API key in logs
            reason = _summarize_exception(exc)
            self._last_errors[sym] = reason
            logger.warning("DART fundamentals fetch failed for %s: %s", sym, _redact_api_key(exc))
            return None

        if snap is None:
            self._last_errors[sym] = missing_reason
        else:
            self._last_errors.pop(sym, None)
        self._save_snapshot(sym, snap, reason=missing_reason)
        self._memo[memo_key] = snap
        return snap


NAVER_FINANCE_ANNUAL_URL = "https://m.stock.naver.com/api/stock/{symbol}/finance/annual"
NAVER_FINANCE_QUARTER_URL = "https://m.stock.naver.com/api/stock/{symbol}/finance/quarter"
NAVER_INTEGRATION_URL = "https://m.stock.naver.com/api/stock/{symbol}/integration"
INSIGHT_CACHE_TTL_SECONDS = 300.0
_NAVER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}
_NAVER_DPS_NAMES = ("주당배당금", "주당현금배당금", "주당배당금(원)")
_EOK_WON = 1e8


@dataclass(frozen=True)
class QuarterYoYMetric:
    """Single quarterly financial metric (억원) with YoY comparison."""
    label: str
    curr: Optional[float]
    prev: Optional[float]
    yoy_pct: Optional[float]
    status_text: str


@dataclass(frozen=True)
class SupplyTrendRow:
    """One trading day of investor supply/demand from Naver Finance dealTrendInfos."""
    bizdate: str
    close_price: str
    foreigner_net: int
    organ_net: int
    individual_net: int
    foreigner_hold_ratio: str


@dataclass(frozen=True)
class KrOrderInsight:
    """Detailed KR fundamental & supply/demand snapshot for the order confirmation dialog."""
    symbol: str
    # Valuation & profitability ratios
    roe: Optional[float]
    debt_ratio: Optional[float]
    op_margin: Optional[float]
    pbr: Optional[float]
    dividend_yield: Optional[float]
    dps: Optional[float]
    ratio_period: str
    # Quarterly YoY growth (latest actual quarter vs same quarter 1 year ago)
    quarter_period: str
    prev_quarter_period: str
    quarter_yoy: Tuple[QuarterYoYMetric, ...]
    # Investor supply/demand (외국인 / 기관)
    foreigner_streak: int  # >0: consecutive net buy days, <0: consecutive net sell days
    organ_streak: int
    foreigner_5d_net: int
    organ_5d_net: int
    foreigner_hold_ratio: str
    recent_trends: Tuple[SupplyTrendRow, ...]
    fetched_at: str = ""


def _parse_int_qty(raw: Any) -> int:
    s = str(raw if raw is not None else "").replace(",", "").replace("+", "").strip()
    if not s or s in {"-", "—"}:
        return 0
    try:
        return int(float(s))
    except ValueError:
        return 0


def _parse_ratio_text(raw: Any) -> Optional[float]:
    s = str(raw if raw is not None else "").replace(",", "").replace("%", "").replace("배", "").replace("원", "").strip()
    if not s or s in {"-", "—", "N/A"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _format_quarter_label(key: str) -> str:
    s = str(key or "").strip()
    if len(s) >= 6 and s[:6].isdigit():
        yr = s[:4]
        mo = int(s[4:6])
        q = max(1, min(4, (mo - 1) // 3 + 1))
        return f"{yr}.{q}Q"
    return s


def _build_yoy_metric(label: str, curr: Optional[float], prev: Optional[float]) -> QuarterYoYMetric:
    if curr is None or prev is None:
        return QuarterYoYMetric(label, curr, prev, None, "—")
    if prev > 0 and curr > 0:
        pct = ((curr - prev) / prev) * 100.0
        return QuarterYoYMetric(label, curr, prev, pct, f"{pct:+.1f}%")
    if prev <= 0 and curr > 0:
        return QuarterYoYMetric(label, curr, prev, None, "흑자전환")
    if prev > 0 and curr <= 0:
        return QuarterYoYMetric(label, curr, prev, None, "적자전환")
    return QuarterYoYMetric(label, curr, prev, None, "적자축소" if curr > prev else "적자확대")


def _compute_streak(values: List[int]) -> int:
    """Count consecutive net-buy (>0) or net-sell (<0) trading days starting from the most recent day."""
    if not values or values[0] == 0:
        return 0
    sign = 1 if values[0] > 0 else -1
    count = 0
    for v in values:
        if (sign > 0 and v > 0) or (sign < 0 and v < 0):
            count += 1
        else:
            break
    return sign * count


def _parse_naver_period_year(col: Dict[str, Any]) -> Optional[int]:
    key = str(col.get("key") or "").strip()
    if len(key) >= 4 and key[:4].isdigit():
        return int(key[:4])
    title = str(col.get("title") or "").strip()
    if len(title) >= 4 and title[:4].isdigit():
        return int(title[:4])
    return None


def _pick_naver_row(
    rows: List[Dict[str, Any]],
    names: Tuple[str, ...],
    curr_key: str,
    prev_key: str,
    scale: float = 1.0,
) -> Tuple[Optional[float], Optional[float]]:
    norm_targets = tuple(_normalize_account_name(n) for n in names)
    for raw_name, norm_name in zip(names, norm_targets):
        for row in rows:
            title = str(row.get("title") or "").strip()
            if title == raw_name or _normalize_account_name(title) == norm_name:
                cols = row.get("columns") or {}
                c_raw = (cols.get(curr_key) or {}).get("value") if isinstance(cols.get(curr_key), dict) else None
                p_raw = (cols.get(prev_key) or {}).get("value") if isinstance(cols.get(prev_key), dict) else None
                c_val = _parse_amount(c_raw)
                p_val = _parse_amount(p_raw)
                return (
                    c_val * scale if c_val is not None else None,
                    p_val * scale if p_val is not None else None,
                )
    return None, None


class NaverFundamentalProvider:
    """
    Naver Finance mobile JSON-backed 3-up fundamentals (no API key required, works from overseas cloud IPs).
    Endpoint: https://m.stock.naver.com/api/stock/{symbol}/finance/annual
    Look-ahead safety: excludes consensus columns (`isConsensus == 'Y'`) and periods with year >= `as_of.year`.
    """

    def __init__(
        self,
        cache_dir: Path | str = Path("data") / "shared" / "fundamentals",
        http_get: Optional[HttpGet] = None,
        timeout: float = 10.0,
        min_interval_seconds: float = 0.1,
        max_retries: int = 2,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)
        self._custom_http_get = http_get
        self._min_interval = float(min_interval_seconds)
        self._max_retries = max(0, int(max_retries))
        self._last_call = 0.0
        self._memo: Dict[str, Optional[FundamentalSnapshot]] = {}
        self._last_errors: Dict[str, str] = {}
        self._insight_memo: Dict[str, Tuple[float, Optional[KrOrderInsight]]] = {}

    def get_last_error(self, symbol: str) -> str:
        sym = str(symbol).strip()
        if sym.isdigit() and len(sym) < 6:
            sym = sym.zfill(6)
        return self._last_errors.get(sym, "")

    def _get_url(self, url: str, symbol: str) -> requests.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                if self._custom_http_get is not None:
                    resp = self._custom_http_get(url, {})
                else:
                    headers = {
                        **_NAVER_HEADERS,
                        "Referer": f"https://m.stock.naver.com/domestic/stock/{symbol}/finance/annual",
                    }
                    resp = requests.get(url, headers=headers, timeout=(self.timeout, max(self.timeout, 15.0)))
                resp.raise_for_status()
                return resp
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _get(self, symbol: str) -> requests.Response:
        return self._get_url(NAVER_FINANCE_ANNUAL_URL.format(symbol=symbol), symbol)

    def _snapshot_path(self, symbol: str) -> Path:
        return self.cache_dir / f"KR_{symbol}_NAVER.json"

    def _load_cached_snapshot(self, symbol: str, as_of: date) -> Tuple[bool, Optional[FundamentalSnapshot], str]:
        path = self._snapshot_path(symbol)
        if not path.exists():
            return False, None, ""
        age = time.time() - path.stat().st_mtime
        if age >= SNAPSHOT_TTL_SECONDS:
            return False, None, ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, None, ""
        if data.get("missing"):
            if age >= MISSING_SNAPSHOT_TTL_SECONDS or int(data.get("schema", 1)) < _CACHE_SCHEMA_VERSION:
                return False, None, ""
            return True, None, str(data.get("reason", "") or "네이버 금융 재무제표 미제공")
        snap = FundamentalSnapshot.from_dict(data)
        if int(snap.fiscal_year or 0) >= as_of.year:
            return False, None, ""
        return True, snap, ""

    def _save_snapshot(self, symbol: str, snap: Optional[FundamentalSnapshot], reason: str = "") -> None:
        if snap is not None:
            payload: Dict[str, Any] = snap.to_dict()
        else:
            payload = {"symbol": symbol, "missing": True, "schema": _CACHE_SCHEMA_VERSION, "reason": reason}
        self._snapshot_path(symbol).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _parse_payload(self, symbol: str, payload: Dict[str, Any], as_of: date) -> Tuple[Optional[FundamentalSnapshot], str]:
        fi = payload.get("financeInfo") if isinstance(payload, dict) else None
        if not isinstance(fi, dict):
            return None, "네이버 금융 재무제표 미제공"
        cols = fi.get("trTitleList") or []
        rows = fi.get("rowList") or []

        actual_cols: List[Tuple[str, int]] = []
        for col in cols:
            if not isinstance(col, dict):
                continue
            if str(col.get("isConsensus", "N")).strip().upper() == "Y":
                continue
            year = _parse_naver_period_year(col)
            key = str(col.get("key") or "").strip()
            if year is None or not key or year >= as_of.year:
                continue
            actual_cols.append((key, year))

        actual_cols.sort(key=lambda item: item[0])
        if len(actual_cols) < 2:
            return None, "네이버 금융 확정 연간 실적 부족(2개년 미만)"

        prev_key, _prev_year = actual_cols[-2]
        curr_key, curr_year = actual_cols[-1]
        rev, prev_rev = _pick_naver_row(rows, _REVENUE_NAMES, curr_key, prev_key, scale=_EOK_WON)
        op, prev_op = _pick_naver_row(rows, _OP_INCOME_NAMES, curr_key, prev_key, scale=_EOK_WON)
        net, prev_net = _pick_naver_row(rows, _NET_INCOME_NAMES, curr_key, prev_key, scale=_EOK_WON)
        dps, prev_dps = _pick_naver_row(rows, _NAVER_DPS_NAMES, curr_key, prev_key, scale=1.0)

        if rev is None and op is None and net is None:
            return None, "네이버 금융 손익 항목 없음"

        return (
            FundamentalSnapshot(
                symbol=symbol,
                fiscal_year=curr_year,
                revenue=rev,
                prev_revenue=prev_rev,
                op_income=op,
                prev_op_income=prev_op,
                net_income=net,
                prev_net_income=prev_net,
                dps=dps,
                prev_dps=prev_dps,
                source="NAVER",
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
            "",
        )

    def get_snapshot(self, symbol: str, as_of: Optional[date] = None) -> Optional[FundamentalSnapshot]:
        """Return the latest actual annual snapshot before `as_of` from Naver Finance, or None (fail-closed)."""
        sym = str(symbol).strip()
        if sym.isdigit() and len(sym) < 6:
            sym = sym.zfill(6)
        target = as_of or date.today()
        memo_key = f"{sym}@{target.year}"
        if memo_key in self._memo:
            return self._memo[memo_key]

        hit, cached, cached_reason = self._load_cached_snapshot(sym, target)
        if hit:
            if cached is None and cached_reason:
                self._last_errors[sym] = cached_reason
            else:
                self._last_errors.pop(sym, None)
            self._memo[memo_key] = cached
            return cached

        try:
            payload = self._get(sym).json()
        except Exception as exc:
            if isinstance(exc, requests.exceptions.Timeout):
                reason = "네이버 금융 응답 시간 초과"
            elif isinstance(exc, requests.exceptions.ConnectionError):
                reason = "네이버 금융 서버 연결 실패"
            else:
                reason = f"네이버 금융 조회 오류: {type(exc).__name__}"
            self._last_errors[sym] = reason
            logger.warning("Naver fundamentals fetch failed for %s: %s", sym, exc)
            return None

        snap, missing_reason = self._parse_payload(sym, payload, target)
        if snap is None:
            self._last_errors[sym] = missing_reason
        else:
            self._last_errors.pop(sym, None)
        self._save_snapshot(sym, snap, reason=missing_reason)
        self._memo[memo_key] = snap
        return snap

    def get_order_insight(self, symbol: str) -> Optional[KrOrderInsight]:
        """Fetch quarterly fundamentals (ROE, 부채비율, 영업이익률, PBR, 배당수익률, YoY) & investor supply trends."""
        sym = str(symbol).strip()
        if sym.isdigit() and len(sym) < 6:
            sym = sym.zfill(6)

        now = time.monotonic()
        cached = self._insight_memo.get(sym)
        if cached is not None and (now - cached[0]) < INSIGHT_CACHE_TTL_SECONDS:
            return cached[1]

        quarter_payload: Dict[str, Any] = {}
        integ_payload: Dict[str, Any] = {}
        try:
            quarter_payload = self._get_url(NAVER_FINANCE_QUARTER_URL.format(symbol=sym), sym).json() or {}
        except Exception as exc:
            logger.warning("Naver quarter finance fetch failed for %s: %s", sym, exc)
        try:
            integ_payload = self._get_url(NAVER_INTEGRATION_URL.format(symbol=sym), sym).json() or {}
        except Exception as exc:
            logger.warning("Naver integration fetch failed for %s: %s", sym, exc)

        if not quarter_payload and not integ_payload:
            return None

        # 1. Quarterly ratios & YoY growth
        fi = quarter_payload.get("financeInfo") if isinstance(quarter_payload, dict) else None
        q_cols = (fi.get("trTitleList") or []) if isinstance(fi, dict) else []
        q_rows = (fi.get("rowList") or []) if isinstance(fi, dict) else []

        actual_q_keys = sorted(
            str(c.get("key") or "").strip()
            for c in q_cols
            if isinstance(c, dict)
            and str(c.get("isConsensus", "N")).strip().upper() != "Y"
            and len(str(c.get("key") or "").strip()) >= 6
            and str(c.get("key") or "").strip()[:6].isdigit()
        )

        def _pick_single(rows: List[Dict[str, Any]], names: Tuple[str, ...], key: str) -> Optional[float]:
            if not key:
                return None
            val, _ = _pick_naver_row(rows, names, key, "")
            return val

        latest_q = actual_q_keys[-1] if actual_q_keys else ""
        prev_yoy_q = f"{int(latest_q[:4]) - 1}{latest_q[4:]}" if latest_q else ""
        has_yoy_prev = bool(prev_yoy_q and prev_yoy_q in actual_q_keys)

        roe = _pick_single(q_rows, ("ROE",), latest_q)
        debt_ratio = _pick_single(q_rows, ("부채비율",), latest_q)
        op_margin = _pick_single(q_rows, ("영업이익률",), latest_q)
        q_pbr = _pick_single(q_rows, ("PBR",), latest_q)
        ratio_period = _format_quarter_label(latest_q) if latest_q else ""

        yoy_metrics: List[QuarterYoYMetric] = []
        if latest_q and has_yoy_prev:
            for lbl, names in (
                ("매출액", _REVENUE_NAMES),
                ("영업이익", _OP_INCOME_NAMES),
                ("당기순이익", _NET_INCOME_NAMES),
            ):
                curr_v, prev_v = _pick_naver_row(q_rows, names, latest_q, prev_yoy_q, scale=1.0)
                yoy_metrics.append(_build_yoy_metric(lbl, curr_v, prev_v))

        # 2. Valuation & dividend yield from integration.totalInfos
        total_map: Dict[str, Any] = {}
        for item in (integ_payload.get("totalInfos") or []) if isinstance(integ_payload, dict) else []:
            if isinstance(item, dict) and item.get("key"):
                total_map[str(item["key"]).strip()] = item.get("value")

        pbr = _parse_ratio_text(total_map.get("PBR"))
        if pbr is None:
            pbr = q_pbr
        div_yield = _parse_ratio_text(total_map.get("배당수익률"))
        dps = _parse_ratio_text(total_map.get("주당배당금"))
        foreigner_hold = str(total_map.get("외인소진율") or "").strip()

        # 3. Supply/demand trends from integration.dealTrendInfos (newest-first)
        raw_trends = (integ_payload.get("dealTrendInfos") or []) if isinstance(integ_payload, dict) else []
        parsed_rows: List[SupplyTrendRow] = []
        for it in raw_trends[:20]:
            if not isinstance(it, dict):
                continue
            bdate = str(it.get("bizdate") or "").strip()
            if len(bdate) == 8 and bdate.isdigit():
                bdate = f"{bdate[:4]}-{bdate[4:6]}-{bdate[6:]}"
            parsed_rows.append(
                SupplyTrendRow(
                    bizdate=bdate,
                    close_price=str(it.get("closePrice") or "-").strip(),
                    foreigner_net=_parse_int_qty(it.get("foreignerPureBuyQuant")),
                    organ_net=_parse_int_qty(it.get("organPureBuyQuant")),
                    individual_net=_parse_int_qty(it.get("individualPureBuyQuant")),
                    foreigner_hold_ratio=str(it.get("foreignerHoldRatio") or "-").strip(),
                )
            )

        if not foreigner_hold and parsed_rows:
            foreigner_hold = parsed_rows[0].foreigner_hold_ratio

        f_streak = _compute_streak([r.foreigner_net for r in parsed_rows])
        o_streak = _compute_streak([r.organ_net for r in parsed_rows])
        f_5d = sum(r.foreigner_net for r in parsed_rows[:5])
        o_5d = sum(r.organ_net for r in parsed_rows[:5])

        insight = KrOrderInsight(
            symbol=sym,
            roe=roe,
            debt_ratio=debt_ratio,
            op_margin=op_margin,
            pbr=pbr,
            dividend_yield=div_yield,
            dps=dps,
            ratio_period=ratio_period,
            quarter_period=_format_quarter_label(latest_q) if latest_q else "",
            prev_quarter_period=_format_quarter_label(prev_yoy_q) if has_yoy_prev else "",
            quarter_yoy=tuple(yoy_metrics),
            foreigner_streak=f_streak,
            organ_streak=o_streak,
            foreigner_5d_net=f_5d,
            organ_5d_net=o_5d,
            foreigner_hold_ratio=foreigner_hold or "-",
            recent_trends=tuple(parsed_rows[:5]),
            fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self._insight_memo[sym] = (now, insight)
        return insight

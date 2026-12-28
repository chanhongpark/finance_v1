"""
UserContext-injected KIS REST API Client (R1.2, R1.6, R5.5, R8).

Reserved strictly for real-time quotes (Stage 2), account balances,
executions (inquire_ccnl), and live orders. Historical OHLCV is served
by HybridMarketDataProvider (FinanceDataReader + local cache).
"""
from __future__ import annotations

from http.cookiejar import DefaultCookiePolicy
import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter

from core.context import UserContext
from core.kis.rate_limiter import AccountRateLimiter, get_shared_rate_limiter
from core.market_calendar import market_now

logger = logging.getLogger(__name__)

_EXCHANGE_CACHE_LOCK = threading.Lock()

KIS_REAL_BASE = "https://openapi.koreainvestment.com:9443"
KIS_MOCK_BASE = "https://openapivts.koreainvestment.com:29443"

# KIS domestic ORD_DVSN codes keyed by PriceType value.
KR_ORD_DVSN: Dict[str, str] = {
    "지정가": "00",
    "시장가": "01",
    "조건부지정가": "02",
    "최유리지정가": "03",
    "최우선지정가": "04",
    "장후시간외종가": "06",
    "애프터마켓지정가": "41",
    "애프터마켓최유리지정가": "44",
    "애프터마켓최우선지정가": "47",
}
KR_PRICED_ORD_DVSN = {"00", "02", "41"}

# KIS overseas (US) ORD_DVSN codes keyed by (side, PriceType value).
US_ORD_DVSN: Dict[tuple, str] = {
    ("BUY", "지정가"): "00",
    ("BUY", "LOO"): "32",
    ("BUY", "LOC"): "34",
    ("SELL", "지정가"): "00",
    ("SELL", "MOO"): "31",
    ("SELL", "LOO"): "32",
    ("SELL", "MOC"): "33",
    ("SELL", "LOC"): "34",
}
US_DAYTIME_PRICE_TYPE = "주간거래지정가"

US_QUOTE_EXCHANGES = ("NAS", "NYS", "AMS")
_US_EXCD_TO_ORDER_EXCG = {"NAS": "NASD", "NYS": "NYSE", "AMS": "AMEX"}
_US_ORDER_EXCG_TO_EXCD = {"NASD": "NAS", "NYSE": "NYS", "AMEX": "AMS"}


KIS_MAX_PAGES = 50


class KISOrderNotSentError(RuntimeError):
    """Raised when an order failed BEFORE any HTTP request was sent (e.g. token/credential error).
    Such an order can safely be treated as not submitted (no broker-side ambiguity)."""


class KISClient:
    """Per-user KIS API client with isolated token cache in data/<user_id>/kis_token.json."""

    @staticmethod
    def _build_session() -> requests.Session:
        sess = requests.Session()
        # KIS REST API is stateless (Bearer header per request); disable cookie jar mutations for thread safety
        sess.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        return sess

    def __init__(
        self,
        ctx: UserContext,
        calls_per_second: Optional[float] = None,
        timeout: float = 10.0,
        quote_timeout: float = 5.0,
        session: Optional[requests.Session] = None,
        token_filename: str = "kis_token.json",
    ) -> None:
        """
        Initialize KISClient with a shared, cookie-disabled `requests.Session` backed by
        urllib3's thread-safe connection pool so short-lived worker threads reuse TCP/TLS connections.
        """
        self.ctx = ctx
        self.base_url = KIS_MOCK_BASE if ctx.is_mock else KIS_REAL_BASE
        self.timeout = timeout
        # Read-only quotes use a shorter timeout so slow responses don't stall dashboard refreshes
        self.quote_timeout = quote_timeout
        if calls_per_second is not None:
            self.rate_limiter = AccountRateLimiter(calls_per_second=float(calls_per_second))
        else:
            default_cps = 2.0 if ctx.is_mock else 8.0
            self.rate_limiter = get_shared_rate_limiter(
                ctx.credentials.kis_app_key, ctx.is_mock, calls_per_second=default_cps
            )
        self._token_path: Path = ctx.resolve_user_path(token_filename)
        self._token_lock = threading.Lock()
        self._access_token: Optional[str] = None
        self._token_expires_at: Optional[datetime] = None
        self._session = session if session is not None else self._build_session()
        self._us_exchange_cache_path: Path = ctx.base_data_dir / "shared" / "us_exchange_cache.json"
        self._us_exchange_cache: Dict[str, str] = self._load_us_exchange_cache()

    def _http_get(self, url: str, **kwargs: Any) -> Any:
        return self._session.get(url, **kwargs)

    def _http_post(self, url: str, **kwargs: Any) -> Any:
        return self._session.post(url, **kwargs)

    def _load_us_exchange_cache(self) -> Dict[str, str]:
        with _EXCHANGE_CACHE_LOCK:
            if not self._us_exchange_cache_path.exists():
                return {}
            try:
                raw = json.loads(self._us_exchange_cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {str(k).upper(): str(v).upper() for k, v in raw.items() if k and v}
            except Exception:
                return {}
            return {}

    def _save_us_exchange_cache(self, sym: str, excd: str) -> None:
        sym_u = sym.upper()
        excd_u = excd.upper()
        if self._us_exchange_cache.get(sym_u) == excd_u:
            return
        self._us_exchange_cache[sym_u] = excd_u
        with _EXCHANGE_CACHE_LOCK:
            try:
                self._us_exchange_cache_path.parent.mkdir(parents=True, exist_ok=True)
                merged: Dict[str, str] = {}
                if self._us_exchange_cache_path.exists():
                    try:
                        prev = json.loads(self._us_exchange_cache_path.read_text(encoding="utf-8"))
                        if isinstance(prev, dict):
                            merged.update({str(k).upper(): str(v).upper() for k, v in prev.items() if k and v})
                    except Exception:
                        pass
                merged[sym_u] = excd_u
                tmp_path = self._us_exchange_cache_path.with_suffix(".json.tmp")
                tmp_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
                tmp_path.replace(self._us_exchange_cache_path)
            except Exception as exc:
                logger.debug("Could not persist US exchange cache: %s", exc)

    def _load_cached_token(self) -> Optional[str]:
        if not self._token_path.exists():
            return None
        try:
            data = json.loads(self._token_path.read_text(encoding="utf-8"))
            if data.get("is_mock") != self.ctx.is_mock:
                return None
            exp = datetime.fromisoformat(data["expires_at"])
            if exp > datetime.now(timezone.utc) + timedelta(minutes=5):
                self._access_token = data["access_token"]
                self._token_expires_at = exp
                return self._access_token
        except Exception:
            return None
        return None

    def _save_cached_token(self, token: str, expires_at: datetime) -> None:
        payload = {
            "user_id": self.ctx.user_id,
            "is_mock": self.ctx.is_mock,
            "access_token": token,
            "expires_at": expires_at.isoformat(),
        }
        self._token_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_access_token(self) -> str:
        if self._access_token and self._token_expires_at and self._token_expires_at > datetime.now(timezone.utc) + timedelta(minutes=5):
            return self._access_token

        with self._token_lock:
            if self._access_token and self._token_expires_at and self._token_expires_at > datetime.now(timezone.utc) + timedelta(minutes=5):
                return self._access_token

            cached = self._load_cached_token()
            if cached:
                return cached

            if not self.ctx.credentials.kis_app_key or not self.ctx.credentials.kis_app_secret:
                raise RuntimeError(f"KIS credentials missing for user '{self.ctx.user_id}'")

            self.rate_limiter.acquire()
            url = f"{self.base_url}/oauth2/tokenP"
            resp = self._http_post(
                url,
                json={
                    "grant_type": "client_credentials",
                    "appkey": self.ctx.credentials.kis_app_key,
                    "appsecret": self.ctx.credentials.kis_app_secret,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json()
            token = body["access_token"]
            expires_in = int(body.get("expires_in", 86400))
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
            self._access_token = token
            self._token_expires_at = expires_at
            self._save_cached_token(token, expires_at)
            return token

    def _headers(self, tr_id: str) -> Dict[str, str]:
        return {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self.get_access_token()}",
            "appkey": self.ctx.credentials.kis_app_key,
            "appsecret": self.ctx.credentials.kis_app_secret,
            "tr_id": tr_id,
        }

    def _paged_get(
        self,
        url: str,
        tr_id: str,
        params: Dict[str, Any],
        ctx_keys: Tuple[str, str],
        out_key: str,
        max_pages: int = KIS_MAX_PAGES,
        max_snapshot_retries: int = 2,
        stop_when: Optional[Callable[[List[Dict[str, Any]]], bool]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        GET with KIS continuation paging (response header tr_cont F/M -> request again with tr_cont=N
        and CTX_AREA_FK/NK from the body). Returns (all rows of `out_key`, first-page body).
        Preserves raw CTX_AREA_FK/NK padding and retries from page 1 on KIS SYDB0050 snapshot drift.
        Raises instead of silently truncating when the page limit is exceeded.
        """
        fk, nk = ctx_keys
        for attempt in range(max_snapshot_retries + 1):
            req_params = dict(params)
            tr_cont = ""
            rows: List[Dict[str, Any]] = []
            first_body: Dict[str, Any] = {}
            retry_from_start = False
            for page in range(max_pages):
                self.rate_limiter.acquire()
                headers = self._headers(tr_id)
                headers["tr_cont"] = tr_cont
                resp = self._http_get(url, headers=headers, params=req_params, timeout=self.timeout)
                resp.raise_for_status()
                body = resp.json()
                if body.get("rt_cd") not in (None, "0"):
                    msg_cd = str(body.get("msg_cd", "") or "").strip()
                    if msg_cd == "SYDB0050" and attempt < max_snapshot_retries:
                        logger.info(
                            "KIS %s returned SYDB0050 on page %d (attempt %d/%d); restarting pagination from page 1",
                            tr_id,
                            page + 1,
                            attempt + 1,
                            max_snapshot_retries + 1,
                        )
                        retry_from_start = True
                        break
                    raise RuntimeError(f"KIS {tr_id} error ({msg_cd}): {body.get('msg1', '')}")
                if page == 0:
                    first_body = body
                rows.extend(body.get(out_key, []) or [])
                if stop_when is not None and stop_when(rows):
                    return rows, first_body
                resp_headers = getattr(resp, "headers", None) or {}
                cont = str(resp_headers.get("tr_cont", "") or "").strip().upper()
                raw_fk = body.get(fk.lower())
                raw_nk = body.get(nk.lower())
                next_fk = "" if raw_fk is None else str(raw_fk)
                next_nk = "" if raw_nk is None else str(raw_nk)
                if cont not in {"F", "M"} or not (next_fk.strip() or next_nk.strip()):
                    return rows, first_body
                req_params[fk] = next_fk
                req_params[nk] = next_nk
                tr_cont = "N"
            if retry_from_start:
                time.sleep(0.25)
                continue
            raise RuntimeError(f"KIS {tr_id} pagination exceeded {max_pages} pages; refusing truncated result")
        raise RuntimeError(f"KIS {tr_id} error (SYDB0050): pagination retry exhausted")

    @staticmethod
    def _apply_kis_sign(value: float, sign: str) -> float:
        if sign in {"4", "5"} and value > 0:
            return -value
        if sign in {"1", "2"} and value < 0:
            return abs(value)
        if sign == "3":
            return 0.0
        return value

    _TRANSIENT_QUOTE_STATUS = frozenset({500, 502, 503, 504})

    @staticmethod
    def _format_http_error_detail(resp: Any) -> str:
        """Extract concise KIS error code/message (or truncated text) from a failed response."""
        try:
            data = resp.json()
            if isinstance(data, dict):
                code = str(data.get("msg_cd") or data.get("rt_cd") or "").strip()
                msg = str(data.get("msg1") or data.get("error_description") or "").strip()
                if code or msg:
                    return f"[{code}] {msg}".strip()
        except Exception:
            pass
        text = str(getattr(resp, "text", "") or "").strip().replace("\n", " ")
        return text[:200] if text else ""

    def _quote_get_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        params: Dict[str, Any],
        *,
        max_retries: int = 1,
        backoff_seconds: float = 0.4,
    ) -> Any:
        """GET a quote endpoint with bounded retry on transient 5xx responses and detailed error reporting."""
        attempt = 0
        while True:
            self.rate_limiter.acquire()
            resp = self._http_get(url, headers=headers, params=params, timeout=self.quote_timeout)
            status = int(getattr(resp, "status_code", 200) or 200)
            if status in self._TRANSIENT_QUOTE_STATUS and attempt < max_retries:
                attempt += 1
                time.sleep(backoff_seconds)
                continue
            try:
                resp.raise_for_status()
            except requests.HTTPError as exc:
                detail = self._format_http_error_detail(resp)
                if detail:
                    raise requests.HTTPError(f"{exc} | KIS: {detail}", response=resp) from exc
                raise
            return resp

    def get_current_price(self, symbol: str, market: str = "KR", exchange: str = "NAS") -> Optional[Dict[str, Any]]:
        """Fetch real-time quote for a single symbol (Stage 2 only)."""
        if market.upper() == "KR":
            url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"
            headers = self._headers("FHKST01010100")
            params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol}
            resp = self._quote_get_with_retry(url, headers=headers, params=params)
            out = resp.json().get("output", {})
            price = float(out.get("stck_prpr", 0) or 0)
            if price <= 0:
                return None

            sign = str(out.get("prdy_vrss_sign", "") or "").strip()
            prev_close = float(out.get("stck_sdpr", 0) or 0)
            raw_change = out.get("prdy_vrss")
            raw_change_pct = out.get("prdy_ctrt")

            day_change: Optional[float] = None
            if raw_change not in (None, ""):
                day_change = self._apply_kis_sign(float(raw_change), sign)
            elif prev_close > 0:
                day_change = price - prev_close

            if prev_close <= 0 and day_change is not None:
                prev_close = price - day_change

            day_change_pct: Optional[float] = None
            if raw_change_pct not in (None, ""):
                day_change_pct = self._apply_kis_sign(float(raw_change_pct), sign)
            elif day_change is not None and prev_close > 0:
                day_change_pct = (day_change / prev_close) * 100.0

            return {
                "symbol": symbol,
                "price": price,
                "open": float(out.get("stck_oprc", price) or price),
                "high": float(out.get("stck_hgpr", price) or price),
                "low": float(out.get("stck_lwpr", price) or price),
                "volume": float(out.get("acml_vol", 0) or 0),
                "prev_close": prev_close,
                "day_change": day_change,
                "day_change_pct": day_change_pct,
            }

        sym = symbol.upper()
        url = f"{self.base_url}/uapi/overseas-price/v1/quotations/price"
        headers = self._headers("HHDFS00000300")

        candidates: List[str] = []
        cached_excd = self._us_exchange_cache.get(sym)
        for excd in (cached_excd, exchange, *US_QUOTE_EXCHANGES):
            if excd and excd not in candidates:
                candidates.append(excd)

        for excd in candidates:
            params = {"AUTH": "", "EXCD": excd, "SYMB": sym}
            resp = self._quote_get_with_retry(url, headers=headers, params=params)
            out = resp.json().get("output", {})
            price = float(out.get("last", 0) or out.get("base", 0) or 0)
            if price > 0:
                self._save_us_exchange_cache(sym, excd)
                prev_close = float(out.get("base", 0) or 0)
                sign = str(out.get("sign", "") or "").strip()
                day_change = None
                day_change_pct = None
                if prev_close > 0:
                    day_change = price - prev_close
                    day_change_pct = (day_change / prev_close) * 100.0
                else:
                    raw_diff = out.get("diff")
                    raw_rate = out.get("rate")
                    if raw_diff not in (None, ""):
                        day_change = self._apply_kis_sign(float(raw_diff), sign)
                    if raw_rate not in (None, ""):
                        day_change_pct = self._apply_kis_sign(float(raw_rate), sign)
                return {
                    "symbol": sym,
                    "exchange": excd,
                    "price": price,
                    "open": float(out.get("open", price) or price),
                    "high": float(out.get("high", price) or price),
                    "low": float(out.get("low", price) or price),
                    "volume": float(out.get("tvol", 0) or 0),
                    "prev_close": prev_close,
                    "day_change": day_change,
                    "day_change_pct": day_change_pct,
                }
        return None

    def inquire_balance(self, market: str = "KR", exchange: str = "NASD") -> List[Dict[str, Any]]:
        """Return actual broker holdings: [{symbol, market, qty, avg_price, current_price}] (all pages)."""
        holdings, _ = self._inquire_balance_with_summary(market=market, exchange=exchange)
        return holdings

    def _inquire_balance_with_summary(
        self, market: str = "KR", exchange: str = "NASD"
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if market.upper() == "KR":
            tr_id = "VTTC8434R" if self.ctx.is_mock else "TTTC8434R"
            url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-balance"
            params = {
                "CANO": self.ctx.credentials.account_prefix,
                "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
                "AFHR_FLPR_YN": "N",
                "OFL_YN": "",
                "INQR_DVSN": "02",
                "UNPR_DVSN": "01",
                "FUND_STTL_ICLD_YN": "N",
                "FNCG_AMT_AUTO_RDPT_YN": "N",
                "PRCS_DVSN": "00",
                "CTX_AREA_FK100": "",
                "CTX_AREA_NK100": "",
            }
            items, first_body = self._paged_get(url, tr_id, params, ("CTX_AREA_FK100", "CTX_AREA_NK100"), "output1")
            out2 = first_body.get("output2", [])
            summary = (out2[0] if isinstance(out2, list) and out2 else out2) or {}
            holdings: List[Dict[str, Any]] = []
            for it in items:
                qty = int(float(it.get("hldg_qty", 0) or 0))
                if qty <= 0:
                    continue
                holdings.append(
                    {
                        "symbol": str(it.get("pdno", "")).strip(),
                        "name": str(it.get("prdt_name", "")).strip(),
                        "market": "KR",
                        "qty": qty,
                        "avg_price": float(it.get("pchs_avg_pric", 0) or 0),
                        "current_price": float(it.get("prpr", 0) or 0),
                    }
                )
            return holdings, dict(summary)

        tr_id = "VTTS3012R" if self.ctx.is_mock else "TTTS3012R"
        url = f"{self.base_url}/uapi/overseas-stock/v1/trading/inquire-balance"
        params = {
            "CANO": self.ctx.credentials.account_prefix,
            "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
            "OVRS_EXCG_CD": exchange,
            "TR_CRCY_CD": "USD",
            "CTX_AREA_FK200": "",
            "CTX_AREA_NK200": "",
        }
        items, first_body = self._paged_get(url, tr_id, params, ("CTX_AREA_FK200", "CTX_AREA_NK200"), "output1")
        holdings = []
        for it in items:
            qty = int(float(it.get("ovrs_cblc_qty", 0) or 0))
            if qty <= 0:
                continue
            sym = str(it.get("ovrs_pdno", "")).strip().upper()
            excg = str(it.get("ovrs_excg_cd", "")).strip().upper()
            if sym and excg in _US_ORDER_EXCG_TO_EXCD:
                self._us_exchange_cache[sym] = _US_ORDER_EXCG_TO_EXCD[excg]
            holdings.append(
                {
                    "symbol": sym,
                    "name": str(it.get("ovrs_item_name", "")).strip(),
                    "market": "US",
                    "qty": qty,
                    "avg_price": float(it.get("pchs_avg_pric", 0) or 0),
                    "current_price": float(it.get("now_pric2", 0) or 0),
                    "eval_amount": float(it.get("ovrs_stck_evlu_amt", 0) or 0),
                    "exchange": excg,
                }
            )
        out2 = first_body.get("output2", {})
        summary = (out2[0] if isinstance(out2, list) and out2 else out2) or {}
        return holdings, dict(summary)

    def inquire_kr_buyable_cash(self, symbol: str = "005930", price: float = 0.0) -> Dict[str, Any]:
        """KRW buying power (KIS 국내주식 매수가능조회, TTTC8908R / VTTC8908R)."""
        sym = (symbol or "005930").strip()
        ord_unpr = max(0, int(round(float(price or 0.0))))
        tr_id = "VTTC8908R" if self.ctx.is_mock else "TTTC8908R"
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-psbl-order"
        params = {
            "CANO": self.ctx.credentials.account_prefix,
            "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
            "PDNO": sym,
            "ORD_UNPR": str(ord_unpr),
            "ORD_DVSN": "00" if ord_unpr > 0 else "01",
            "CMA_EVLU_AMT_ICLD_YN": "Y",
            "OVRS_ICLD_YN": "Y",
        }
        self.rate_limiter.acquire()
        resp = self._http_get(url, headers=self._headers(tr_id), params=params, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        if body.get("rt_cd") not in (None, "0"):
            raise RuntimeError(f"KIS {tr_id} error ({body.get('msg_cd', '')}): {body.get('msg1', '')}")
        out = body.get("output", {}) or {}
        return {
            "ord_psbl_cash": float(out.get("ord_psbl_cash", 0) or 0),
            "ord_psbl_sbst": float(out.get("ord_psbl_sbst", 0) or 0),
            "ruse_psbl_amt": float(out.get("ruse_psbl_amt", 0) or 0),
            "nrcvb_buy_amt": float(out.get("nrcvb_buy_amt", 0) or 0),
            "nrcvb_buy_qty": int(float(out.get("nrcvb_buy_qty", 0) or 0)),
            "max_buy_amt": float(out.get("max_buy_amt", 0) or 0),
            "max_buy_qty": int(float(out.get("max_buy_qty", 0) or 0)),
            "cma_evlu_amt": float(out.get("cma_evlu_amt", 0) or 0),
            "ovrs_re_use_amt_wcrc": float(out.get("ovrs_re_use_amt_wcrc", 0) or 0),
            "ord_psbl_frcr_amt_wcrc": float(out.get("ord_psbl_frcr_amt_wcrc", 0) or 0),
        }

    def inquire_us_buyable_cash_detail(
        self, exchange: str = "NASD", symbol: str = "", price: float = 0.0
    ) -> Dict[str, Any]:
        """Detailed USD buying power (KIS 해외주식 매수가능금액조회, TTTS3007R / VTTS3007R)."""
        sym = symbol.strip().upper()
        resolved_exchange = exchange
        if sym and exchange == "NASD":
            cached_excd = self._us_exchange_cache.get(sym)
            if not cached_excd:
                try:
                    self.get_current_price(sym, market="US")
                    cached_excd = self._us_exchange_cache.get(sym)
                except Exception:
                    cached_excd = None
            if cached_excd:
                resolved_exchange = _US_EXCD_TO_ORDER_EXCG.get(cached_excd, exchange)

        candidates: List[str] = [resolved_exchange]
        if sym:
            for alt in ("NASD", "AMEX", "NYSE"):
                if alt not in candidates:
                    candidates.append(alt)

        tr_id = "VTTS3007R" if self.ctx.is_mock else "TTTS3007R"
        url = f"{self.base_url}/uapi/overseas-stock/v1/trading/inquire-psamount"
        last_err: Optional[Exception] = None
        for excg in candidates:
            self.rate_limiter.acquire()
            params = {
                "CANO": self.ctx.credentials.account_prefix,
                "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
                "OVRS_EXCG_CD": excg,
                "OVRS_ORD_UNPR": f"{max(0.0, float(price)):.2f}",
                "ITEM_CD": sym,
            }
            resp = self._http_get(url, headers=self._headers(tr_id), params=params, timeout=self.timeout)
            resp.raise_for_status()
            body = resp.json()
            if body.get("rt_cd") in (None, "0"):
                out = body.get("output", {}) or {}
                frcr1 = float(out.get("frcr_ord_psbl_amt1", 0) or 0)
                ovrs = float(out.get("ovrs_ord_psbl_amt", 0) or 0)
                pure_usd = float(out.get("ord_psbl_frcr_amt", 0) or 0)
                return {
                    "buyable_usd": max(frcr1, ovrs, pure_usd),
                    "ord_psbl_frcr_amt": pure_usd,
                    "frcr_ord_psbl_amt1": frcr1,
                    "ovrs_ord_psbl_amt": ovrs,
                    "ord_psbl_qty": int(float(out.get("ord_psbl_qty", 0) or 0)),
                    "max_ord_psbl_qty": int(float(out.get("max_ord_psbl_qty", 0) or 0)),
                    "exrt": float(out.get("exrt", 0) or 0),
                    "exchange": excg,
                }
            last_err = RuntimeError(f"KIS {tr_id} error ({body.get('msg_cd', '')}): {body.get('msg1', '')}")
        raise last_err or RuntimeError(f"KIS {tr_id} failed for {sym}")

    def inquire_us_buyable_cash(self, exchange: str = "NASD", symbol: str = "", price: float = 0.0) -> float:
        """USD buying power (KIS 해외주식 매수가능금액조회, includes 통합증거금 when available)."""
        return float(
            self.inquire_us_buyable_cash_detail(exchange=exchange, symbol=symbol, price=price)["buyable_usd"]
        )

    def inquire_buyable_cash_overview(self) -> Dict[str, Any]:
        """Fetch KR and US deposit / buying-power breakdown with per-market error isolation."""
        result: Dict[str, Any] = {"kr": None, "us": None, "kr_error": None, "us_error": None}

        # KR
        try:
            _, summary = self._inquire_balance_with_summary(market="KR")
            dnca = float(summary.get("dnca_tot_amt", 0) or 0)
            nxdy = float(summary.get("nxdy_excc_amt", 0) or 0)
            d2 = float(summary.get("prvs_rcdl_excc_amt", 0) or 0)
            stock_eval = float(summary.get("scts_evlu_amt", 0) or 0)
            tot_eval = float(summary.get("tot_evlu_amt", 0) or 0)
            psbl: Dict[str, Any] = {}
            psbl_error: Optional[str] = None
            try:
                psbl = self.inquire_kr_buyable_cash(symbol="005930", price=0.0)
            except Exception as exc:
                psbl_error = str(exc)
            ord_psbl_cash = float(psbl.get("ord_psbl_cash", 0) or 0) if psbl else (d2 or dnca)
            nrcvb_buy_amt = float(psbl.get("nrcvb_buy_amt", 0) or 0) if psbl else ord_psbl_cash
            max_buy_amt = float(psbl.get("max_buy_amt", 0) or 0) if psbl else ord_psbl_cash
            result["kr"] = {
                "ord_psbl_cash": ord_psbl_cash,
                "nrcvb_buy_amt": nrcvb_buy_amt,
                "max_buy_amt": max_buy_amt,
                "ruse_psbl_amt": float(psbl.get("ruse_psbl_amt", 0) or 0),
                "cma_evlu_amt": float(psbl.get("cma_evlu_amt", 0) or 0),
                "dnca_tot_amt": dnca,
                "nxdy_excc_amt": nxdy,
                "prvs_rcdl_excc_amt": d2,
                "stock_eval_amt": stock_eval,
                "tot_evlu_amt": tot_eval,
                "psbl_error": psbl_error,
            }
        except Exception as exc:
            result["kr_error"] = str(exc)

        # US
        try:
            us_detail = self.inquire_us_buyable_cash_detail(exchange="NASD", symbol="AAPL", price=100.0)
            stock_eval_usd = 0.0
            try:
                us_holdings, _ = self._inquire_balance_with_summary(market="US")
                for h in us_holdings:
                    qty = int(h.get("qty", 0) or 0)
                    curr = float(h.get("current_price", 0) or 0)
                    stock_eval_usd += float(h.get("eval_amount", 0) or 0) or (qty * curr)
            except Exception:
                stock_eval_usd = 0.0
            result["us"] = {
                **us_detail,
                "stock_eval_usd": stock_eval_usd,
                "tot_eval_usd": stock_eval_usd + float(us_detail["buyable_usd"]),
            }
        except Exception as exc:
            result["us_error"] = str(exc)

        return result

    def inquire_account_summary(self, market: str = "KR", symbol: str = "", price: float = 0.0) -> Dict[str, Any]:
        """
        Account-level risk inputs for RiskManager (audit H-4):
        {total_value, cash, daily_pnl_pct (None if unavailable)} in the market's currency.
        Raises on API failure so callers can fail closed.
        """
        mkt = market.upper()
        holdings, summary = self._inquire_balance_with_summary(market=mkt)
        if mkt == "KR":
            total = float(summary.get("tot_evlu_amt", 0) or 0)
            cash = float(summary.get("prvs_rcdl_excc_amt", 0) or summary.get("dnca_tot_amt", 0) or 0)
            prev_total = float(summary.get("bfdy_tot_asst_evlu_amt", 0) or 0)
            daily = ((total - prev_total) / prev_total) if prev_total > 0 and total > 0 else None
            return {"total_value": total, "cash": cash, "daily_pnl_pct": daily}

        cash = self.inquire_us_buyable_cash(symbol=symbol, price=price)
        stock_value = 0.0
        day_change = 0.0
        prev_value = 0.0
        daily_known = True
        for h in holdings:
            qty = int(h.get("qty", 0) or 0)
            curr = float(h.get("current_price", 0) or 0)
            stock_value += float(h.get("eval_amount", 0) or 0) or qty * curr
            try:
                quote = self.get_current_price(str(h["symbol"]), market="US")
            except Exception:
                quote = None
            prev_close = float((quote or {}).get("prev_close", 0) or 0)
            last = float((quote or {}).get("price", 0) or curr)
            if prev_close <= 0:
                daily_known = False
                continue
            day_change += qty * (last - prev_close)
            prev_value += qty * prev_close
        total = stock_value + cash
        base = prev_value + cash
        daily = (day_change / base) if (daily_known and base > 0) else None
        return {"total_value": total, "cash": cash, "daily_pnl_pct": daily}

    def _order_headers(self, tr_id: str) -> Dict[str, str]:
        """Build order headers before sending; any failure here means the order was never sent."""
        try:
            return self._headers(tr_id)
        except Exception as exc:
            raise KISOrderNotSentError(f"주문 전송 전 인증/헤더 준비 실패: {exc}") from exc

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float,
        market: str = "KR",
        price_type: str = "지정가",
        exchange: str = "NASD",
    ) -> Dict[str, Any]:
        """
        Submit KR or US order to KIS API.
        Raises KISOrderNotSentError for pre-send failures; any other exception (timeout, 5xx, connection reset)
        means the broker outcome is UNKNOWN and must not be blindly retried.
        """
        self.rate_limiter.acquire()
        side_u = side.upper()
        if market.upper() == "KR":
            if side_u == "BUY":
                tr_id = "VTTC0012U" if self.ctx.is_mock else "TTTC0012U"
            else:
                tr_id = "VTTC0011U" if self.ctx.is_mock else "TTTC0011U"
            ord_dvsn = KR_ORD_DVSN.get(price_type)
            if ord_dvsn is None:
                return {"success": False, "order_no": "", "message": f"국내 주식에서 지원하지 않는 주문유형: {price_type}"}
            headers = self._order_headers(tr_id)
            send_price = ord_dvsn in KR_PRICED_ORD_DVSN
            body = {
                "CANO": self.ctx.credentials.account_prefix,
                "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
                "PDNO": symbol,
                "ORD_DVSN": ord_dvsn,
                "ORD_QTY": str(int(qty)),
                "ORD_UNPR": str(int(round(price))) if send_price else "0",
                "EXCG_ID_DVSN_CD": "KRX",
            }
            url = f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash"
            resp = self._http_post(url, headers=headers, json=body, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            ok = data.get("rt_cd") == "0"
            return {
                "success": ok,
                "order_no": data.get("output", {}).get("ODNO", ""),
                "message": data.get("msg1", ""),
            }

        sym = symbol.upper()
        resolved_exchange = exchange
        if exchange == "NASD" and sym in self._us_exchange_cache:
            resolved_exchange = _US_EXCD_TO_ORDER_EXCG.get(self._us_exchange_cache[sym], exchange)

        if price_type == US_DAYTIME_PRICE_TYPE:
            if self.ctx.is_mock:
                return {
                    "success": False,
                    "order_no": "",
                    "message": "KIS 모의투자 계좌에서는 미국 주간거래 주문을 지원하지 않습니다 (실전 계좌 전용).",
                }
            tr_id = "TTTS6036U" if side_u == "BUY" else "TTTS6037U"
            body = {
                "CANO": self.ctx.credentials.account_prefix,
                "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
                "OVRS_EXCG_CD": resolved_exchange,
                "PDNO": sym,
                "ORD_QTY": str(int(qty)),
                "OVRS_ORD_UNPR": f"{price:.2f}",
                "CTAC_TLNO": "",
                "MGCO_APTM_ODNO": "",
                "ORD_SVR_DVSN_CD": "0",
                "ORD_DVSN": "00",
            }
            url = f"{self.base_url}/uapi/overseas-stock/v1/trading/daytime-order"
            resp = self._http_post(url, headers=self._order_headers(tr_id), json=body, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            ok = data.get("rt_cd") == "0"
            return {
                "success": ok,
                "order_no": data.get("output", {}).get("ODNO", ""),
                "message": data.get("msg1", ""),
            }

        if side_u == "BUY":
            tr_id = "VTTT1002U" if self.ctx.is_mock else "TTTT1002U"
        else:
            tr_id = "VTTT1006U" if self.ctx.is_mock else "TTTT1006U"
        ord_dvsn = US_ORD_DVSN.get((side_u, price_type))
        if ord_dvsn is None:
            return {"success": False, "order_no": "", "message": f"미국 주식 {side_u}에서 지원하지 않는 주문유형: {price_type}"}
        if ord_dvsn in {"31", "33"}:  # MOO / MOC: price is broker-determined
            price = 0.0
        body = {
            "CANO": self.ctx.credentials.account_prefix,
            "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
            "OVRS_EXCG_CD": resolved_exchange,
            "PDNO": sym,
            "ORD_QTY": str(int(qty)),
            "OVRS_ORD_UNPR": f"{price:.2f}",
            "ORD_SVR_DVSN_CD": "0",
            "ORD_DVSN": ord_dvsn,
        }
        url = f"{self.base_url}/uapi/overseas-stock/v1/trading/order"
        resp = self._http_post(url, headers=self._order_headers(tr_id), json=body, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        ok = data.get("rt_cd") == "0"
        return {
            "success": ok,
            "order_no": data.get("output", {}).get("ODNO", ""),
            "message": data.get("msg1", ""),
        }

    def inquire_ccnl(
        self,
        order_no: str = "",
        market: str = "KR",
        lookback_days: int = 5,
        symbol: str = "",
    ) -> List[Dict[str, Any]]:
        """Query executions across a lookback window so timezone/LOC next-day fills are captured (R5.5).
        When `symbol` is given, filters server-side via PDNO to keep queries single-page and avoid SYDB0050;
        when `order_no` is given, stops pagination as soon as the target order_no is found."""
        mkt = market.upper()
        # KIS inquire-daily-ccld / overseas inquire-ccnl both interpret ORD_STRT_DT/ORD_END_DT in KST.
        now_kst = market_now("KR")
        start_str = (now_kst - timedelta(days=max(0, int(lookback_days)))).strftime("%Y%m%d")
        end_str = now_kst.strftime("%Y%m%d")

        sym_filter = str(symbol or "").strip().upper()
        if mkt == "KR" and sym_filter.isdigit() and len(sym_filter) < 6:
            sym_filter = sym_filter.zfill(6)

        target_odno = str(order_no or "").strip().lstrip("0")

        def _has_target_order(acc_rows: List[Dict[str, Any]]) -> bool:
            if not target_odno:
                return False
            return any(str(r.get("odno", "") or "").strip().lstrip("0") == target_odno for r in acc_rows)

        stop_fn = _has_target_order if target_odno else None

        def _fmt_ord_dt(raw_dt: Any) -> str:
            s = str(raw_dt or "").strip()
            if len(s) == 8 and s.isdigit():
                return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
            return s

        def _fmt_side(raw_code: Any) -> str:
            code = str(raw_code or "").strip()
            if code == "02":
                return "BUY"
            if code == "01":
                return "SELL"
            return ""

        if mkt == "KR":
            tr_id = "VTTC0081R" if self.ctx.is_mock else "TTTC0081R"
            url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
            # Leave ODNO blank in KIS query because passing ODNO without ORD_GNO_BRNO
            # or with stripped leading zeros causes KIS to return 0 rows; caller matches order_no in Python.
            params = {
                "CANO": self.ctx.credentials.account_prefix,
                "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
                "INQR_STRT_DT": start_str,
                "INQR_END_DT": end_str,
                "SLL_BUY_DVSN_CD": "00",
                "INQR_DVSN": "00",
                "PDNO": sym_filter,
                "CCLD_DVSN": "00",
                "ORD_GNO_BRNO": "",
                "ODNO": "",
                "INQR_DVSN_3": "00",
                "INQR_DVSN_1": "",
                "CTX_AREA_FK100": "",
                "CTX_AREA_NK100": "",
                "EXCG_ID_DVSN_CD": "KRX" if self.ctx.is_mock else "ALL",
            }
            rows, _ = self._paged_get(
                url, tr_id, params, ("CTX_AREA_FK100", "CTX_AREA_NK100"), "output1", stop_when=stop_fn
            )
            return [
                {
                    "order_no": str(r.get("odno", "")).strip(),
                    "ord_dt": _fmt_ord_dt(r.get("ord_dt", "")),
                    "symbol": str(r.get("pdno", "")).strip(),
                    "side": _fmt_side(r.get("sll_buy_dvsn_cd", "")),
                    "ord_qty": int(float(r.get("ord_qty", 0) or 0)),
                    "filled_qty": int(float(r.get("tot_ccld_qty", 0) or 0)),
                    "unfilled_qty": int(float(r.get("rmn_qty", 0) or 0)),
                    "avg_price": float(r.get("avg_prvs", 0) or 0),
                }
                for r in rows
            ]
        # US overseas stock execution inquiry (5-day lookback covers KST/EST offset & next-day LOC settlement)
        # Leave ODNO blank (same as KR TTTC0081R) because passing ODNO without ORD_GNO_BRNO/ORD_DT
        # or with stripped leading zeros causes KIS TTTS3035R to return 0 rows; caller matches in Python.
        tr_id = "VTTS3035R" if self.ctx.is_mock else "TTTS3035R"
        url = f"{self.base_url}/uapi/overseas-stock/v1/trading/inquire-ccnl"
        params = {
            "CANO": self.ctx.credentials.account_prefix,
            "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
            "PDNO": sym_filter,
            "ORD_STRT_DT": start_str,
            "ORD_END_DT": end_str,
            "SLL_BUY_DVSN": "00",
            "CCLD_NCCS_DVSN": "00",
            "OVRS_EXCG_CD": "",
            "SORT_SQN": "DS",
            "ORD_DT": "",
            "ORD_GNO_BRNO": "",
            "ODNO": "",
            "CTX_AREA_NK200": "",
            "CTX_AREA_FK200": "",
        }
        rows, _ = self._paged_get(
            url, tr_id, params, ("CTX_AREA_FK200", "CTX_AREA_NK200"), "output", stop_when=stop_fn
        )
        return [
            {
                "order_no": str(r.get("odno", "")).strip(),
                "ord_dt": _fmt_ord_dt(r.get("ord_dt", "")),
                "symbol": str(r.get("pdno", "")).strip().upper(),
                "side": _fmt_side(r.get("sll_buy_dvsn_cd", "")),
                "ord_qty": int(float(r.get("ft_ord_qty", 0) or 0)),
                "filled_qty": int(float(r.get("ft_ccld_qty", 0) or 0)),
                "unfilled_qty": int(float(r.get("nccs_qty", 0) or 0)),
                "avg_price": float(r.get("ft_ccld_unpr3", 0) or 0),
            }
            for r in rows
        ]

    def inquire_us_period_transactions(
        self,
        symbol: str = "",
        start_date: str = "",
        end_date: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Query full overseas stock period transaction history via CTOS4001R/VCTS4001R
        (`/uapi/overseas-stock/v1/trading/inquire-period-trans`).
        Unlike TTTS3035R (`inquire-ccnl`, which only returns the current week),
        CTOS4001R returns the complete history across `start_date`..`end_date` (YYYYMMDD or YYYY-MM-DD).
        """
        # Default window uses the KIS business date (KST), like inquire_ccnl, not the host clock.
        now_dt = market_now("KR")
        s_dt = (start_date or (now_dt - timedelta(days=90)).strftime("%Y%m%d")).replace("-", "")[:8]
        e_dt = (end_date or now_dt.strftime("%Y%m%d")).replace("-", "")[:8]
        sym_u = str(symbol or "").strip().upper()

        tr_id = "VCTS4001R" if self.ctx.is_mock else "CTOS4001R"
        url = f"{self.base_url}/uapi/overseas-stock/v1/trading/inquire-period-trans"
        params = {
            "CANO": self.ctx.credentials.account_prefix,
            "ACNT_PRDT_CD": self.ctx.credentials.account_suffix,
            "ERLM_STRT_DT": s_dt,
            "ERLM_END_DT": e_dt,
            "OVRS_EXCG_CD": "",
            "PDNO": sym_u,
            "SLL_BUY_DVSN_CD": "00",
            "LOAN_DVSN_CD": "",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }
        rows, _ = self._paged_get(url, tr_id, params, ("CTX_AREA_FK100", "CTX_AREA_NK100"), "output1")

        out: List[Dict[str, Any]] = []
        for r in rows:
            item_sym = str(r.get("pdno") or r.get("ovrs_pdno") or r.get("symb") or "").strip().upper()
            if sym_u and item_sym and item_sym != sym_u:
                continue
            code = str(r.get("sll_buy_dvsn_cd", "") or "").strip()
            name = str(r.get("sll_buy_dvsn_name", "") or "").strip()
            if code in ("02", "2") or "매수" in name:
                side = "BUY"
            elif code in ("01", "1") or "매도" in name:
                side = "SELL"
            else:
                continue
            raw_dt = str(r.get("trad_dt") or r.get("ord_dt") or "").strip()
            fmt_dt = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}" if len(raw_dt) == 8 and raw_dt.isdigit() else raw_dt
            filled_qty = int(float(r.get("ccld_qty") or r.get("ft_ccld_qty") or 0))
            avg_price = float(
                r.get("ft_ccld_unpr2")
                or r.get("ft_ccld_unpr")
                or r.get("ft_ccld_unpr3")
                or r.get("ovrs_stck_ccld_unpr")
                or 0.0
            )
            if filled_qty <= 0 or avg_price <= 0:
                continue
            out.append(
                {
                    "order_no": str(r.get("odno", r.get("ord_no", "")) or "").strip(),
                    "ord_dt": fmt_dt,
                    "symbol": item_sym,
                    "side": side,
                    "filled_qty": filled_qty,
                    "avg_price": avg_price,
                }
            )
        return out


class MockKISClient:
    """In-memory mock KIS client for offline/unit/E2E testing without live broker calls."""

    def __init__(self, ctx: UserContext) -> None:
        self.ctx = ctx
        self.quotes: Dict[str, Dict[str, Any]] = {}
        self.holdings: List[Dict[str, Any]] = []
        self.placed_orders: List[Dict[str, Any]] = []
        self.confirmed_fills: Dict[str, Dict[str, Any]] = {}
        self.quote_call_count: int = 0
        self._order_seq = 1
        # Simulated buying power / previous-day total per market for RiskManager checks
        self.cash: Dict[str, float] = {"KR": 1_000_000_000.0, "US": 1_000_000.0}
        self.prev_total_value: Dict[str, Optional[float]] = {"KR": None, "US": None}

    def get_current_price(self, symbol: str, market: str = "KR", exchange: str = "NAS") -> Optional[Dict[str, Any]]:
        self.quote_call_count += 1
        return self.quotes.get(symbol.upper()) or self.quotes.get(symbol)

    def inquire_balance(self, market: str = "KR", exchange: str = "NASD") -> List[Dict[str, Any]]:
        return [dict(h) for h in self.holdings if h.get("market", "KR").upper() == market.upper()]

    def inquire_kr_buyable_cash(self, symbol: str = "005930", price: float = 0.0) -> Dict[str, Any]:
        cash = float(self.cash.get("KR", 0.0))
        qty = int(cash // price) if price and price > 0 else 0
        return {
            "ord_psbl_cash": cash,
            "ord_psbl_sbst": 0.0,
            "ruse_psbl_amt": 0.0,
            "nrcvb_buy_amt": cash,
            "nrcvb_buy_qty": qty,
            "max_buy_amt": cash,
            "max_buy_qty": qty,
            "cma_evlu_amt": 0.0,
            "ovrs_re_use_amt_wcrc": 0.0,
            "ord_psbl_frcr_amt_wcrc": 0.0,
        }

    def inquire_us_buyable_cash_detail(
        self, exchange: str = "NASD", symbol: str = "", price: float = 0.0
    ) -> Dict[str, Any]:
        cash = float(self.cash.get("US", 0.0))
        qty = int(cash // price) if price and price > 0 else 0
        return {
            "buyable_usd": cash,
            "ord_psbl_frcr_amt": cash,
            "frcr_ord_psbl_amt1": cash,
            "ovrs_ord_psbl_amt": cash,
            "ord_psbl_qty": qty,
            "max_ord_psbl_qty": qty,
            "exrt": 1350.0,
            "exchange": exchange,
        }

    def inquire_us_buyable_cash(self, exchange: str = "NASD", symbol: str = "", price: float = 0.0) -> float:
        return float(self.cash.get("US", 0.0))

    def inquire_buyable_cash_overview(self) -> Dict[str, Any]:
        kr_stock = sum(
            int(h.get("qty", 0) or 0) * float(h.get("current_price", 0) or h.get("avg_price", 0) or 0)
            for h in self.inquire_balance(market="KR")
        )
        us_stock = sum(
            int(h.get("qty", 0) or 0) * float(h.get("current_price", 0) or h.get("avg_price", 0) or 0)
            for h in self.inquire_balance(market="US")
        )
        kr_cash = float(self.cash.get("KR", 0.0))
        us_cash = float(self.cash.get("US", 0.0))
        return {
            "kr": {
                "ord_psbl_cash": kr_cash,
                "nrcvb_buy_amt": kr_cash,
                "max_buy_amt": kr_cash,
                "ruse_psbl_amt": 0.0,
                "cma_evlu_amt": 0.0,
                "dnca_tot_amt": kr_cash,
                "nxdy_excc_amt": kr_cash,
                "prvs_rcdl_excc_amt": kr_cash,
                "stock_eval_amt": kr_stock,
                "tot_evlu_amt": kr_stock + kr_cash,
                "psbl_error": None,
            },
            "us": {
                "buyable_usd": us_cash,
                "ord_psbl_frcr_amt": us_cash,
                "frcr_ord_psbl_amt1": us_cash,
                "ovrs_ord_psbl_amt": us_cash,
                "ord_psbl_qty": 0,
                "max_ord_psbl_qty": 0,
                "exrt": 1350.0,
                "exchange": "NASD",
                "stock_eval_usd": us_stock,
                "tot_eval_usd": us_stock + us_cash,
            },
            "kr_error": None,
            "us_error": None,
        }

    def inquire_account_summary(self, market: str = "KR", symbol: str = "", price: float = 0.0) -> Dict[str, Any]:
        mkt = market.upper()
        stock_value = sum(
            int(h.get("qty", 0) or 0) * float(h.get("current_price", 0) or h.get("avg_price", 0) or 0)
            for h in self.inquire_balance(market=mkt)
        )
        cash = float(self.cash.get(mkt, 0.0))
        total = stock_value + cash
        prev = self.prev_total_value.get(mkt)
        daily = ((total - prev) / prev) if prev else 0.0
        return {"total_value": total, "cash": cash, "daily_pnl_pct": daily}

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float,
        market: str = "KR",
        price_type: str = "지정가",
        exchange: str = "NASD",
    ) -> Dict[str, Any]:
        order_no = f"MOCK_{self.ctx.safe_user_id}_{self._order_seq:04d}"
        self._order_seq += 1
        record = {
            "order_no": order_no,
            "symbol": symbol,
            "side": side.upper(),
            "qty": int(qty),
            "price": float(price),
            "market": market.upper(),
            "price_type": price_type,
        }
        self.placed_orders.append(record)
        self.confirmed_fills[order_no] = {
            "order_no": order_no,
            # Real KIS stamps ord_dt with the Korean business date for both KR and overseas orders.
            "ord_dt": market_now("KR").strftime("%Y-%m-%d"),
            "symbol": symbol,
            "side": side.upper(),
            "ord_qty": int(qty),
            "filled_qty": int(qty),
            "unfilled_qty": 0,
            "avg_price": float(price),
        }
        return {"success": True, "order_no": order_no, "message": "MOCK_OK"}

    def inquire_ccnl(
        self,
        order_no: str = "",
        market: str = "KR",
        lookback_days: int = 5,
        symbol: str = "",
    ) -> List[Dict[str, Any]]:
        if order_no and order_no in self.confirmed_fills:
            return [dict(self.confirmed_fills[order_no])]
        rows = [dict(v) for v in self.confirmed_fills.values()]
        if symbol:
            sym_u = str(symbol).strip().upper()
            rows = [r for r in rows if str(r.get("symbol", "")).strip().upper() == sym_u]
        return rows

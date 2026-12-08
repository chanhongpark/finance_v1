# `finance_v1` 설치 및 지인별 개별 배포 가이드 (SETUP_GUIDE)

## 1. 기본 구조
- **코드 공유**: 원본 저장소를 **Fork**하여 사용합니다. 원본이 업데이트되면 GitHub의 **`Sync fork`** 버튼으로 충돌 없이 최신 알고리즘을 반영할 수 있습니다.
- **데이터 완전 분리**: 상태 JSON을 Git에 커밋하지 않으며, 모든 매매 원장(`Settings`, `Algorithms`, `Lots`, `Fills`, `Signals`, `Audit`)은 **본인의 개인 Google Spreadsheet**에만 저장됩니다.
- **시장 및 실행 환경**:
  - **국내 주식 (KR)**: Streamlit Cloud에서 월간추세, 컵앤핸들, 후지모토 1:2:6 추천 조회 및 확인 후 주문
  - **미국 무한매수 (US)**: 본인이 Fork한 저장소의 GitHub Actions에서 매일 자동 실행

---

## 2. 개인 Google Sheet 준비
1. 본인 Google Drive에서 빈 Google Spreadsheet를 1개 생성합니다.
2. URL(`https://docs.google.com/spreadsheets/d/<SHEET_ID>/edit`)에서 `<SHEET_ID>` 부분을 복사합니다.
3. 우측 상단 **공유(Share)**를 눌러 Google Cloud 서비스 계정 이메일(`client_email`)에 **편집자(Editor)** 권한을 부여합니다.
4. 앱이 최초 실행될 때 필요한 6개 탭과 헤더 스키마를 자동으로 생성합니다.

---

## 3. Streamlit Cloud 배포 (Fork 저장소 실행)
1. [share.streamlit.io](https://share.streamlit.io)에 본인 GitHub 계정으로 로그인 → **`Create app`** 클릭
2. 본인이 Fork한 저장소(`finance_v1`)와 `app.py`를 선택합니다.
3. **`Advanced settings` → `Secrets`** 에 [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) 형식으로 본인 키 1세트를 입력하고 **`Deploy`** 를 누릅니다.

---

## 4. GitHub Actions 활성화 (미국 무한매수 자동매매)

### 방법 A (권장): Fork 없이 개인 Private 저장소에서 공용 워크플로우 호출 (`workflow_call`)
원본(`chanhongpark/finance_v1`)에 코드가 업데이트될 때 **`Sync fork` 없이 항상 최신 코드가 자동 반영**되며, 각자의 키는 본인 Private 저장소에만 안전하게 격리됩니다.

1. 본인 GitHub 계정에 **Private** 빈 저장소(예: `my-us-infinite`)를 생성합니다.
2. 아래 내용으로 `.github/workflows/run.yml` 파일 1개만 추가합니다:
   ```yaml
   name: My US Infinite Trader

   on:
     workflow_dispatch:
       inputs:
         force_run:
           description: "휴장일/장마감 무시 강제 실행 (true/false)"
           required: false
           default: "false"
           type: string

   jobs:
     run:
       uses: chanhongpark/finance_v1/.github/workflows/us_infinite_trader.yml@main
       with:
         force_run: ${{ github.event.inputs.force_run || 'false' }}
       secrets:
         USER_ID: ${{ secrets.USER_ID }}
         SHEET_ID: ${{ secrets.SHEET_ID }}
         KIS_APP_KEY: ${{ secrets.KIS_APP_KEY }}
         KIS_APP_SECRET: ${{ secrets.KIS_APP_SECRET }}
         KIS_ACCOUNT_NO: ${{ secrets.KIS_ACCOUNT_NO }}
         IS_MOCK: ${{ secrets.IS_MOCK }}
         TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
         TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
         GCP_SERVICE_ACCOUNT_JSON: ${{ secrets.GCP_SERVICE_ACCOUNT_JSON }}
         US_INFINITE_SYMBOLS: ${{ secrets.US_INFINITE_SYMBOLS }}
   ```
3. 본인 Private 저장소의 **`Settings` → `Secrets and variables` → `Actions`** 에 아래 Repository Secrets를 등록합니다:
   - `USER_ID`, `SHEET_ID`, `KIS_APP_KEY`, `KIS_APP_SECRET`, `KIS_ACCOUNT_NO`, `IS_MOCK` (`true` 또는 `false`)
   - `GCP_SERVICE_ACCOUNT_JSON` (서비스 계정 JSON 전체 문자열)
   - `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` (선택)
   - `US_INFINITE_SYMBOLS` (예: `TQQQ,SOXL`)
4. 외부 스케줄러(`cron-job.org` 등)에서 본인 저장소의 `run.yml`을 장초반(예: 22:10 KST)과 장마감 후 정산(예: 07:05 KST) 2회 호출하도록 연결합니다.

### 방법 B: Fork 저장소에서 직접 실행
> **주의**: GitHub 정책상 Fork한 저장소는 처음에 Actions가 비활성화되어 있습니다.
1. 본인 Fork 저장소의 **`Actions`** 탭으로 이동 → 녹색 버튼 **`I understand my workflows, go ahead and enable them`** 을 1회 클릭합니다.
2. 위와 동일하게 **`Settings` → `Secrets and variables` → `Actions`** 에 Repository Secrets를 등록합니다.

---

## 5. 기존 보유 종목(히스토리 없음) 초기 등록 방법
1. Streamlit 앱의 **① 대시보드**에서 **`🔄 KIS 보유잔고 불러오기 / 대사`** 를 클릭합니다.
2. 원장에 없던 기존 보유 종목이 `manual`(미할당) Lot으로 자동 생성됩니다.
3. 카드 우측의 **`알고리즘 연결`** 버튼을 눌러 최초 매수일, 담당 알고리즘(월간추세/컵앤핸들/후지모토 1:2:6/미국 무한매수), 그리고 단계/진행 회차(T값)를 저장하면 다음 거래일부터 선택한 알고리즘이 청산 및 추가매수를 이어받습니다.

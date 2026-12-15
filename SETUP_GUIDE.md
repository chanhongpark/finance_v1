# `finance_v1` 설치 및 다중 사용자 배포 가이드 (SETUP_GUIDE)

## 1. 기본 구조 (Fork 없는 공용 저장소 + Streamlit Cloud 다중 사용자)
- **코드 공유 (Fork 불필요)**: 원본 저장소(`chanhongpark/finance_v1`)를 **Fork 없이** 그대로 사용합니다. 원본이 업데이트되면 Streamlit Cloud 앱과 GitHub Actions(`workflow_call`) 모두 별도 동기화 없이 최신 코드가 자동 반영됩니다.
- **사용자 구분 (Streamlit Cloud)**: 앱 1개를 원본 저장소로 배포하고, Streamlit Cloud Secrets의 `[users.<아이디>]` 설정으로 사용자별 로그인을 분리합니다. 로그인 시 각 사용자의 `SHEET_ID`, KIS API 키, 텔레그램 설정, 로컬 캐시(`data/<USER_ID>/`)가 완전히 격리됩니다.
- **데이터 완전 분리**: 상태 JSON을 Git에 커밋하지 않으며, 모든 매매 원장 **7개 탭**(`Settings`, `Algorithms`, `Lots`, `Fills`, `Signals`, `Audit`, `PendingOrders`)은 **각자의 개인 Google Spreadsheet**에만 저장됩니다.
- **시장 및 실행 환경**:
  - **국내 주식 (KR) / 미국 주식 (US) 일반 전략**: Streamlit Cloud에서 월간추세, 컵앤핸들, 후지모토 1:2:6 추천 조회 및 확인 후 주문
  - **미국 무한매수 (US, V4.0)**: Streamlit Cloud 추천 탭에서 당일 LOC/지정가 미리보기·수동 승인 주문 가능 (매일 자동 실행은 각자의 개인 Private GitHub 저장소에서 `workflow_call`로 실행)

---

## 2. 개인 Google Sheet 준비
> **사전 조건 (관리자 1회)**: Google Cloud 프로젝트에서 **Google Sheets API**와 **Google Drive API**를 활성화하고 서비스 계정 JSON 키를 발급합니다.

1. 각 사용자가 본인 Google Drive에서 빈 Google Spreadsheet를 1개 생성합니다.
2. URL(`https://docs.google.com/spreadsheets/d/<SHEET_ID>/edit`)에서 `<SHEET_ID>` 부분을 복사합니다.
3. 우측 상단 **공유(Share)**를 눌러 서비스 계정 이메일(`client_email`)에 **편집자(Editor)** 권한을 부여합니다.
4. 앱에 최초 로그인할 때 필요한 **7개 탭**과 헤더 스키마가 자동으로 생성됩니다.

---

## 3. Streamlit Cloud 배포 (원본 저장소 1개 · 다중 사용자 구분)
1. [share.streamlit.io](https://share.streamlit.io)에 로그인 → **`Create app`** 클릭
2. 원본 저장소(`chanhongpark/finance_v1`), 브랜치(`main`), 메인 파일(`app.py`)을 선택합니다.
3. **`Advanced settings` → `Secrets`** 에 [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)을 참고하여 공용 서비스 계정과 사용자별 `[users.<아이디>]` 섹션을 입력하고 **`Deploy`** 를 누릅니다.

```toml
# 공용 Google Cloud 서비스 계정 (각 [users.<아이디>]에 생략 시 자동 상속)
[gcp_service_account]
type = "service_account"
project_id = "your-gcp-project"
private_key_id = "..."
private_key = "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n"
client_email = "kis-trader@your-gcp-project.iam.gserviceaccount.com"
client_id = "..."
auth_uri = "https://accounts.google.com/o/oauth2/auth"
token_uri = "https://oauth2.googleapis.com/token"

[users.user_a]
password = "user_a_password"            # 평문 또는 "sha256:<해시값>" 지원
ALLOWED_EMAIL = "user_a@example.com"    # 선택: 이메일로도 로그인 허용
SHEET_ID = "1abc..._user_a_sheet_id"    # 사용자마다 반드시 서로 다른 ID 사용
KIS_APP_KEY = "PS..."
KIS_APP_SECRET = "..."
KIS_ACCOUNT_NO = "12345678-01"          # 계좌번호 8자리-상품코드 2자리
IS_MOCK = true                          # true: 모의투자(VTS, 기본값), false: 실전투자(REAL)
TELEGRAM_BOT_TOKEN = ""                 # 선택
TELEGRAM_CHAT_ID = ""                   # 선택

[users.user_b]
password = "user_b_password"
SHEET_ID = "1xyz..._user_b_sheet_id"
KIS_APP_KEY = "PS..."
KIS_APP_SECRET = "..."
KIS_ACCOUNT_NO = "87654321-01"
IS_MOCK = false
```

> **주의사항**
> - 서로 다른 사용자에게 동일한 `SHEET_ID`가 중복 입력되면 데이터 혼선을 막기 위해 앱이 자동으로 실행을 차단합니다.
> - 다중 사용자 모드(`[users.<아이디>]`)에서는 보안 격리를 위해 OS 환경변수(`.env` 포함)가 병합되지 않으므로, 공용 서비스 계정(`[gcp_service_account]` 또는 `GCP_SERVICE_ACCOUNT_JSON`)은 **반드시 `secrets.toml` 안에 등록**해야 합니다.
> - 다중 사용자 모드(`[users.<아이디>]`)에서는 미등록 투자일임 방지를 위해 Streamlit UI 설정 화면에서 **완전자동(`FULL_AUTO`) 실행 모드가 비활성화**되며, `제안만(PROPOSE_ONLY)` / `반자동(SEMI_AUTO)`(본인 확인 모달 승인 후 주문)만 선택할 수 있습니다.

---

## 4. GitHub Actions 활성화 (선택: 미국 무한매수 자동매매)
Fork 없이 각자의 **개인 Private 저장소**에서 원본 저장소의 공용 워크플로우(`workflow_call`)를 호출합니다. 원본 코드가 업데이트되면 자동으로 최신 로직이 적용되며, 각자의 API 키는 본인 Private 저장소에만 안전하게 격리됩니다.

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
   - **필수**: `SHEET_ID`, `KIS_APP_KEY`, `KIS_APP_SECRET`, `KIS_ACCOUNT_NO` (`12345678-01` 형식), `GCP_SERVICE_ACCOUNT_JSON` (서비스 계정 JSON 전체 문자열)
   - **선택**: `USER_ID`, `IS_MOCK` (`true` 또는 `false`, 미지정 시 `true` 모의투자), `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `US_INFINITE_SYMBOLS` (예: `TQQQ,SOXL`)
   - > **참고**: 대상 티커는 `US_INFINITE_SYMBOLS` Secret보다 **앱(추천 → 미국 무한매수 현황)에서 개인 Sheet에 저장한 티커 목록(`us_infinite_symbols`)이 우선** 적용됩니다.
4. **실행 모드(`FULL_AUTO`) 확인**:
   - 신규 시트의 기본 실행 모드는 `SEMI_AUTO`(반자동)이며, 이 상태에서는 GitHub Actions가 실행되어도 실주문이 나가지 않고 `PROPOSED`(승인대기)로만 기록됩니다.
   - GitHub Actions에서 실제 자동 주문을 실행하려면 본인 개인 Google Sheet의 `Settings` 탭에서 `execution_mode` 값을 `FULL_AUTO`로 설정해야 합니다. (다중 사용자 Streamlit UI에서는 `FULL_AUTO` 선택이 잠겨 있으므로, 본인 자동매매 시트에서 직접 설정하거나 단독 앱에서 변경합니다.)
5. **외부 스케줄러(`cron-job.org` 등) 연결**:
   - 공용 워크플로우에는 자체 `schedule` 트리거가 없으므로 외부 스케줄러에서 GitHub REST API로 `run.yml`을 호출합니다.
   - **요청 URL**: `POST https://api.github.com/repos/<본인GitHub_ID>/<Private저장소명>/actions/workflows/run.yml/dispatches`
   - **헤더**: `Authorization: Bearer <Fine-grained PAT (Actions: Read and write 권한)>`, `Accept: application/vnd.github+json`
   - **본문 (JSON)**: `{"ref": "main"}`
   - **권장 호출 시각 (평일 2회)**:
     - **장초반 주문 (예: 22:10 KST)**: 잔고 대사 후 당일 LOC/지정가 주문 제출
     - **장마감 후 정산 (예: 07:05 KST)**: 미국 동부시간 16:00 이후 실행되므로 체결 정산·잔고 대사만 수행하고 신규 주문은 자동 생략됩니다.

---

## 5. 기존 보유 종목(히스토리 없음) 초기 등록 방법
1. Streamlit 앱의 **대시보드** 우측 상단에서 **`KIS 잔고 동기화`** 버튼을 클릭합니다. (직접 수동 입력이 필요하면 옆의 **`보유종목 수동 등록`** 버튼을 사용합니다.)
2. 원장에 없던 기존 보유 종목이 `manual`(미할당) Lot으로 자동 생성되며, 불일치 감지 안전장치로 **킬스위치**가 자동 발동됩니다.
3. 카드 우측의 **`알고리즘 연결`** 버튼을 눌러 최초 매수일, 담당 알고리즘(월간추세/컵앤핸들/후지모토 1:2:6/미국 무한매수), 그리고 진행 단계/회차(T값)를 저장합니다.
4. 원장과 KIS 실제 보유 잔고가 일치하는지 확인한 뒤, **설정** 페이지 상단의 확인 체크박스를 체크하고 **`킬스위치 해제`** 버튼을 눌러야 신규 매수 및 자동 주문이 정상 동작합니다.

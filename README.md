# parallel-warehouse-order-fulfillment

## Benchmark

`mai.py` compares a serial loop, `multiprocessing.Pool.map`, and a four-thread
pipeline using bounded `queue.Queue` instances. It uses the standard library;
no third-party packages are required.

Run the full experiment (default `N = 51,000,000`):

```bash
python mai.py
```

For a smaller validation run:

```bash
python mai.py --size 40000 --repeats 1 --workers 4
```

Optional arguments are `--seed`, `--repeats`, `--workers`,
`--pipeline-chunk-size`, and `--output-dir`. The full run tests Pool worker
counts 1, 2, 4, and the selected worker count (by default, all CPUs available
to the process), with `Pool.map` chunksizes 1 and `N/(4 * CPU count)`. The
pipeline uses queue capacities 16 and 1024.

The script also benchmarks sizes `N/4`, `N/2`, and `N`. Input generation and
correctness checks are outside the timed operation. Every output is checked
against the serial result by comparing BLAKE2b digests of the complete
double-precision arrays. Results are written to `benchmark_results/`:

- `benchmark_report.md` — timing tables, throughput, speedup, efficiency, and
  interpretation;
- `benchmark_results.csv` — all measured configurations;
- `benchmark_scaling.svg` — execution-time and speedup plots across sizes.

## Fraud Detection Model

Install the dependencies and train the model offline:

```bash
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m app.ml.train --workers 8 --neg-ratio 20
```

The trainer uses only the same six raw features supplied by the API:
`step`, `amount`, `oldbalanceOrg`, `oldbalanceDest`, `isFlaggedFraud`, and
`type`. It filters to `TRANSFER` and `CASH_OUT`, then creates
`amount_log`, `amount_to_balance`, `balance_after_transfer`, `drains_account`,
`dest_is_empty`, and `hour_of_day` inside the saved scikit-learn pipeline.
Each bag includes all fraud rows and a different random sample of legitimate
rows (20:1 by default).

CSV input is loaded with PyArrow and reduced dtypes. A filtered Parquet cache
is created beside the input and reused while its source file path, size, and
modification time remain unchanged. Disable the cache with `--no-cache`.
Training uses stratified 80/20 train/test and a further 80/20
train/validation split. The validation set selects the threshold that
maximizes F1; that threshold is saved to `app/ml/model_meta.json`.
`app/ml/model.pkl` contains a list of fitted sklearn pipelines.

Examples from the project root:

```bash
venv/bin/python -m app.ml.train --workers 8 --neg-ratio 20
venv/bin/python -m app.ml.train --data /path/to/synthetic.csv --workers 2 --neg-ratio 3 --no-cache
venv/bin/python -m app.ml.train --benchmark --workers 8
```

`--workers` defaults to the available physical CPU count and limits
OpenMP/BLAS threads in each process to avoid CPU oversubscription. The
`--benchmark` mode runs the same number of bags with 1, 2, 4, … workers and
writes speedup/efficiency results to `benchmark_results/train_scaling.csv`;
it does not overwrite the model artifacts. The trainer prints load, split,
bag, fit, predict, and total timings plus ROC-AUC, PR-AUC, precision, recall,
F1, and confusion matrices for both threshold 0.50 and the selected threshold.

`app.ml.predict.predict_transaction(data)` loads `app/ml/model.pkl` on first
use and returns the raw model probability (`model_risk_score`), fraud
threshold (`fraud_threshold`), contextual risk (`contextual_risk_score`),
combined review risk (`risk_score`), and the model-only `is_fraud` decision.
The CPU model uses the PaySim fields shared with the transaction API:
`step`, `amount`, `oldbalanceOrg`, `oldbalanceDest`, `isFlaggedFraud`, and
categorical `type`. Currency, country, city, recent transaction count, and
device status are contextual inputs rather than learned model inputs.
The response includes up to three model-based reasons, each identifying the
feature, its transaction value, the comparison baseline, and its impact on the
risk score. The frontend shows these under “Shubhalilikka ta’sir qilgan
xususiyatlar”. These indicate model influence, not proof of fraud or causal
explanations.
`POST /transaction/add/` accepts sender/receiver cards and transaction
context. The API obtains `oldbalanceOrg` and `oldbalanceDest` from the sender
and receiver card balances, sets the transfer type and PaySim-range hour
bucket itself, and does not accept caller-supplied fraud flags or device/
velocity values. Its response returns model probability, contextual score,
combined risk, both thresholds, and the final review status. It counts this
user's transactions in the previous ten
minutes from the database and compares a stable browser device ID (sent in
`X-Device-ID`) against hashed, per-user device records. The user agent is
stored as the device label; the browser ID itself is not stored. A new device
and recent attempts contribute a documented contextual risk overlay. The
current trained model still consumes only its PaySim training features; these
additional context signals are applied outside the model until a model is
retrained on representative device/velocity data. The `step` value is
generated from the current UTC hour and wrapped into the model's 1–744 range.
The overlay score is the
maximum of the model probability and a capped context score: 0.20 for a new
device plus 0.10 per preceding transaction in the last ten minutes (maximum
0.70). Scores of 0.50 or higher are held for review; model-positive transfers
are always held.

The recipient-card lookup endpoint returns only the cardholder's first name
and last-name initial. The dashboard displays that name after a valid card
number is entered.

### Admin review panel

```text
ADMIN_USERNAME=<admin login>
ADMIN_PASSWORD=<private password, at least 12 characters>
```

Add these values to the private project `.env` file. Set a strong
`JWT_SECRET_KEY` there as well, and restrict `.env` permissions (for example,
`chmod 600 .env`). Open `/admin/` and sign in with the configured admin
credentials. The panel lists pending transactions and refreshes every 30
seconds; an admin can review the sender's phone, masked card suffixes,
location, recent transaction count, risk score, and model reasons.

The admin must independently contact and verify the customer before approving.
Approval atomically debits and credits the internal account balances; rejecting
a transaction does not move funds. Decisions are recorded with the admin
username. Admin credentials are separate from regular user accounts.

The admin panel does not need Telegram, a Telegram webhook, or a public domain.
It can be used over localhost or a private network. Do not expose the login or
financial details over plain HTTP on the public internet; use HTTPS or restrict
access to a trusted VPN/private network.

This repository implements a local demo ledger, not settlement through a
real bank or card network. Admin approval must not be used to move real funds
without a bank's authenticated identity-verification process, authorization
controls, and payment-rail integration.

### User login and banking dashboard

Users register with a phone number and password; the API stores the password
as a PBKDF2-SHA256 hash and creates a default card. They log in with their
phone number and password at `POST /user/login/`, which accepts JSON and
returns a 30-minute bearer token. The protected dashboard uses
`GET /user/profile/` for profile details, `GET /user/cards/` for the logged-in
user's active card numbers, cardholder names, and balances, and
`GET /user/balance/` for the combined active-card balance. `GET /user/me/` and
`GET /user/get/profil` are profile aliases.
`GET /transaction/history/` returns recent incoming and outgoing transfers.
Transfers send the selected `sender_card_id` to `POST /transaction/add/`.
The frontend has separate `/login/` and `/register/` pages; the protected
dashboard is served at `/`.
Registration and login pages display `+998` as a fixed phone prefix and ask
the user to enter only the remaining nine digits; both submit the normalized
`+998XXXXXXXXX` number to the API.
Set a private `JWT_SECRET_KEY` in the project `.env` before starting the API;
generate a strong value with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
The token is required for transfers and transaction-detail requests, and a
transfer can only be sent from the logged-in user's own card.

## Docker deploy

Model fayli tayyor bo‘lgach Docker image va xizmatni ishga tushiring:

```bash
docker compose -f docker--compose.yml up -d --build
```

Ilova `http://localhost:8000` manzilida ochiladi. Deploy holatini tekshirish:

```bash
curl http://localhost:8000/health
```

JavaScript frontend, login, register va admin panel sahifalari FastAPI orqali
`/`, `/login/`, `/register/` va `/admin/` yo‘llarida ochiladi.

Kalitlarni va admin hisob ma’lumotlarini `.env` ichida saqlang; Docker image
ichiga `.env` nusxalanmaydi. Admin panel `/admin/` manzilida ochiladi.
Compose host portini faqat `127.0.0.1` ga bog‘laydi; internetga vaqtincha
HTTPS tunnel ochish uchun, Docker Compose ishlayotgan Linux serverda alohida
terminal ochib quyidagini bajaring:

```bash
docker run --rm --network host cloudflare/cloudflared:latest tunnel --url http://127.0.0.1:8000
```

Terminalda ko‘rsatilgan `https://....trycloudflare.com` manzili orqali
`/admin/` sahifasini oching. Tunnel ishlashi uchun terminal ochiq turishi
kerak; qayta ishga tushirganda vaqtinchalik URL o‘zgaradi. Quick Tunnel
demo/test uchun mo‘ljallangan, barqaror production manzili emas. U butun
ilovani ochadi, faqat admin sahifasinigina emas. Kuchli admin parol ishlating
va haqiqiy mijoz ma’lumotlarini vaqtinchalik uchinchi tomon tunnelidan
o‘tkazmang; production uchun boshqariladigan tunnel va domen/TLS sozlamalarini
ko‘rib chiqing.

SQLite ma’lumotlar `api-data` Docker volume’ida saqlanadi:

```bash
docker compose -f docker--compose.yml logs -f api
docker compose -f docker--compose.yml down
docker compose -f docker--compose.yml down -v
```
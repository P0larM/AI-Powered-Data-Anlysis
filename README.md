
# AI Data Analyst
<img width="2540" height="1320" alt="AI-Demo-pt2" src="https://github.com/user-attachments/assets/485d37df-46f2-40b7-b365-15c16fb26359" />
Upload a CSV, ask questions in plain English, and get answers backed by real SQL and real statistics. Every answer shows the exact query that produced it.

## Try it live

**👉 [LIVE_URL](https://ai-powered-data-anlysis.onrender.com/)**

1. Sign up with an email, a password (8+ characters) and your own [Cohere API key](https://dashboard.cohere.com/api-keys) (a free trial key works). The app uses your key for your questions.
2. Click **Verify now (demo)**. No email is actually sent (see [Known limitations](#known-limitations)).
3. Log in, upload a CSV, and ask a question.

Due to API keys not being concealed (see [Known limitations](#known-limitations)), try it out with a demo account, although AI calls are limited!
- email: diojoofficial@gmail.com
- password: 12345678

It runs on Render's free plan, so the first visit after a quiet spell can take up to a minute while the server wakes up.

## What it does

- **Upload data.** CSV/TSV files are cleaned (whitespace, `?`/`NA`/`null` markers become real NULLs, numeric columns are detected, column names are made SQL-safe), profiled, and loaded into PostgreSQL.
- **Ask in plain English.** A Cohere model writes SQL, runs it, reads any error, and fixes its own mistakes.
- **Run real statistics.** The model can call seven tested tools:

  | Tool | What it does |
    |---|---|
  | `run_regression` | Linear regression with robust standard errors, VIF, heteroscedasticity test |
  | `run_logistic_regression` | Odds ratios, McFadden R², AUC, accuracy vs. baseline |
  | `run_correlations` | Pearson/Spearman with Bonferroni and Benjamini-Hochberg corrections |
  | `run_categorical_test` | Chi-square tests with Cramér's V effect sizes |
  | `compare_groups` | Welch t-test + Mann-Whitney (2 groups), ANOVA + Kruskal-Wallis (3+), with effect sizes |
  | `run_predictive_model` | Compares a linear reference, a decision tree, a random forest, gradient boosting and XGBoost on the same held-out rows, against a no-model baseline. Returns permutation feature importance and readable tree rules. Text features are encoded automatically |
  | `run_forecast` | Time-series forecasting: naive and seasonal-naive baselines, exponential smoothing (ETS), ARIMA/SARIMA and Theta, scored on the most recent periods (MASE) and forecasting ahead with 95% intervals |

- **Validate every result.** Each statistics result passes through a validation layer (`app/statistical_analysis/validation.py`) before the model sees it. It asks whether the result means what it seems to mean: a tiny p-value from a huge sample with a negligible effect size (it computes the smallest effect that would be "significant" at that n), non-significant results on samples too small to detect anything, p-values just under 0.05, false positives from multiple testing, heavy missing data, t-test vs. Mann-Whitney disagreement, skewed data under Pearson, overfitting, multicollinearity, separation, and models no better than guessing. The result is a verdict (*reliable* / *use with caution* / *unreliable*), a one-line summary, and suggested fixes the model can act on (e.g. re-run with Spearman). The model is told to build its answer around that verdict, and the UI shows it on each analysis card.
- **Remember the conversation.** Follow-ups like "now split that by sex" or "redo it with separate class columns" work.
- **Accounts.** Sign-up and login with hashed passwords (bcrypt) and JWT tokens. Each user brings their own Cohere API key and only ever sees their own datasets.
- **Dataset dashboard.** Per-dataset statistics, correlations and simple regressions for any chosen outcome column. Datasets can be renamed and deleted.
- **Browser UI.** Dataset picker, upload, formatted answers, highlighted SQL, data tables, bar charts, statistics cards, dark mode, mobile layout.

## How it works

```mermaid
flowchart LR
    A[CSV upload] --> B[Clean + profile]
    B --> C[(PostgreSQL<br/>one schema per user)]
    Q[Question] --> L[Cohere model]
    L -->|run_sql or stats tool| V[SQL validator]
    V --> R[Read-only role<br/>for that user]
    R --> C
    C --> L
    L --> ANS[Answer + SQL + analysis]
```

The model never executes code. It can only call the fixed tools above, and every query goes through the safety layers below.

## Safety design

AI-generated SQL is treated as untrusted. Layers, from outermost to innermost:

1. **SQL validator** (`sqlglot`): exactly one `SELECT`; no writes or DDL; no schema-qualified names; only the user's own tables; no table-valued functions; dangerous functions (`pg_*`, `set_config`, `dblink`, ...) blocked.
2. **Per-user database role.** Each user gets a schema (`user_<id>`) and a `NOLOGIN` role that can only `SELECT` from it. Queries run after `SET LOCAL ROLE`, so Postgres itself blocks cross-user access even if the validator were bypassed.
3. **Read-only transaction, statement timeout (10 s; 30 s for statistics), and a server-side cursor** capped at 1,000 rows (200,000 for statistics) so a huge result never loads into memory.
4. **Separate database logins.** The query login has no privileges of its own and is read-only by default; ingestion uses a different login.
5. **Prompt-injection guidance.** Text inside uploaded data is treated as data, never as instructions.

`python -m app.isolation_check` demonstrates layer 2 by bypassing the validator on purpose.

## Quick start

**Requirements:** Python 3.10+, PostgreSQL 15+, a [Cohere](https://dashboard.cohere.com/api-keys) API key.

```bash
git clone <your-repo-url>
cd Ai-Data-Analyst
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**1. Create the database and roles.** Edit the two passwords in `app/database/setup.sql`, then run it as a Postgres superuser. It has two steps: step 1 on your default database, step 2 after reconnecting to `ai_data_analyst` (in `psql`: `\c ai_data_analyst`).

**2. Configure.** Copy `.env.example` to `.env` and fill it in:

| Variable | Purpose |
|---|---|
| `INGEST_DATABASE_URL` | Login that creates schemas/tables and loads data |
| `QUERY_DATABASE_URL` | Login used for AI-generated queries (read-only) |
| `QUERY_DB_ROLE` | Name of the query login (default `app_query`) |
| `JWT_SECRET_KEY` | Long random string used to sign login tokens. Generate one with `python -c "import secrets; print(secrets.token_hex(32))"`. Optional locally (falls back to a development key), **required in production** |
| `COHERE_API_KEY` | Your Cohere key, used by the terminal chat and the evals. The web app uses the key each user enters at sign-up |
| `COHERE_MODEL` | Optional; default `command-a-03-2025` |

Special characters in database passwords must be percent-encoded in the URLs (for example `$` becomes `%24`). `.env` is git-ignored; never commit it.

**3. Load the sample data.** Download the [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult), put `adult.data` in `datasets/`, then:

```bash
python -m app.db_demo
```

This loads it for user `demo` and runs a few good and deliberately bad queries to show the safety layers working.

**4. Start the app.**

```bash
uvicorn app.api.server:app --reload
```

Open <http://127.0.0.1:8000/>. Interactive API docs are at `/docs`. For a terminal chat instead: `python -m app.ai.assistant`.

## Deployment

The live demo runs on [Render](https://render.com) (web service) with a [Neon](https://neon.tech) PostgreSQL database.

**Database (Neon).** Create a project, then run the role setup in Neon's SQL Editor. It is `setup.sql` without the `CREATE DATABASE` line, using Neon's database (`neondb`) instead of `ai_data_analyst`:

```sql
CREATE ROLE app_ingest LOGIN PASSWORD '<ingest-password>' CREATEROLE;
CREATE ROLE app_query  LOGIN PASSWORD '<query-password>'  NOINHERIT;

GRANT CREATE  ON DATABASE neondb TO app_ingest;
GRANT CONNECT ON DATABASE neondb TO app_query;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
ALTER ROLE app_query SET default_transaction_read_only = on;
```

Build both database URLs from Neon's **direct** connection string (connection pooling off, no `-pooler` in the host), because queries rely on `SET LOCAL ROLE`:

```
postgresql://app_ingest:<ingest-password>@<neon-host>/neondb?sslmode=require
postgresql://app_query:<query-password>@<neon-host>/neondb?sslmode=require
```

**Web service (Render).** Create a web service from this repo:

| Setting | Value |
|---|---|
| Root directory | *(blank)* |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app.api.server:app --host 0.0.0.0 --port $PORT` |

Environment variables: `INGEST_DATABASE_URL`, `QUERY_DATABASE_URL`, `JWT_SECRET_KEY`, `COHERE_API_KEY`, and `PYTHON_VERSION` (e.g. `3.12.7`). The auth tables are created automatically on first start.

## Try these questions

| Dataset | Question |
|---|---|
| Titanic | What percentage of passengers survived in each class, split by sex? |
| Titanic | What predicts survival? Use age, fare, passenger class and being female. |
| Adult | Do men work more hours per week than women? |
| Adult | Which categorical columns are most associated with income? |
| Adult | What is the average income in dollars? *(the data only has brackets; it should say so)* |

## API

Dataset and question endpoints need a login token: `Authorization: Bearer <token>` from `POST /auth/login`.

| Endpoint | Description |
|---|---|
| `GET /` | The web UI |
| `GET /health` | Health check |
| `POST /auth/register` | `{"email", "password", "cohere_api_key"}` creates an account |
| `POST /auth/verify` | `?email=...` marks the account verified (demo placeholder; no email is sent) |
| `POST /auth/login` | Form fields `username` (email) and `password`; returns a bearer token |
| `POST /datasets` | Upload a file (`file`, optional `table_name`, `has_header`, `replace`). Max 50 MB. |
| `GET /datasets` | List your tables. `?include_profile=true` adds full column statistics. |
| `PATCH /datasets/{table}` | Rename a dataset |
| `DELETE /datasets/{table}` | Permanently delete a dataset |
| `GET /datasets/{table}/dashboard` | Dashboard statistics for a dataset |
| `GET /datasets/{table}/variables/{column}/models` | Simple linear or logistic regressions with that column as the outcome |
| `POST /ask` | `{"question": "...", "table": "optional", "history": [...]}` returns the answer, SQL, analyses, and a `turn` object to send back as history for follow-ups. |

## Project structure

```
Ai-Data-Analyst/
├── app/
│   ├── ai/                    # assistant loop, memory, statistics tools
│   ├── api/                   # FastAPI server, upload parsing
│   ├── data/                  # loader, cleaner, profiler
│   ├── database/              # connections, ingestion, safe querying, per-user tenancy, setup.sql
│   ├── statistical_analysis/  # regression, logistic regression, correlation, categorical, group comparison
│   ├── static/index.html      # web UI (single file, no build step)
│   ├── db_demo.py             # end-to-end smoke test
│   └── isolation_check.py     # proves the database role blocks writes and cross-user reads
├── evals/                     # accuracy checks for the AI (see below)
├── tests/                     # pytest suite
└── datasets/                  # put sample data here
```

## Tests and evals

```bash
pytest                          # unit tests; no API calls or AI needed for most
python -m evals.run_evals       # runs real questions with known answers against the AI
python -m evals.run_evals --only titanic_logistic
```

The evals use Adult and Titanic questions whose correct answers are known, and check the **executed results**, not just the wording. They also warn when an answer states a number that appears nowhere in the results. A full run uses roughly 25-35 Cohere calls. Load Titanic for user `demo` as table `titanic` before running them; cases whose table is missing are skipped.

### What the evals caught

- **Integer division.** Percentages came back truncated (96 instead of 96.8). Fixed with a prompt rule and a tolerance in the eval that distinguishes rounding from truncation.
- **Invented numbers.** For an ordinal predictor (passenger class 1/2/3) the model reported per-class odds ratios that the tool never produced. Fixed in the prompt, and the grounding check now flags this pattern.
- **Silent table guessing.** With two datasets loaded, an ambiguous question was answered from the wrong table. Fixed with table scoping in the UI and API.

## Known limitations

- **Email verification is a placeholder.** No email is sent, and `/auth/verify` verifies any address without a token, so it does not prove someone owns their email.
- **Users' Cohere keys are stored as plain text** in the database.
- **Free hosting.** The demo sleeps after 15 minutes without visits, and Neon's free tier has limited storage, so keep uploads small.
- **Cohere trial keys** are rate limited (about 20 requests/minute, 1,000 calls/month) and meant for non-commercial use; check Cohere's current terms.
- Dates are loaded as plain text, not parsed.
- `NA`, `null`, `?` and similar strings are always treated as missing; there is no per-upload option yet.
- Logistic regression accuracy/AUC are measured on the training data (flagged as optimistic in every result).
- A new database connection is opened per request (no pooling).

## Roadmap

Real email verification · encrypted API key storage · per-user question limits · date parsing · configurable missing-value markers · held-out validation for logistic regression · connection pooling


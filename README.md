# Zerve Product Analytics — Onboarding, Retention & AI Adoption Study

> **End-to-end product analytics project** using Zerve's own application event data (3.5M events).  
> Built as part of the HackerEarth × Zerve Data Analyst assignment — June 2026.

---

## 📊 Dashboard Preview

> Run `streamlit run dashboard.py` to launch the interactive dashboard locally.  
> Covers 8 analytical views: Onboarding, Retention, Segmentation, AI Usage, Platform Health, Acquisition, Usage Patterns, and Recommendations.

---

## 🔍 What This Project Answers

This project analyses Zerve's own PII-redacted product event log to answer five product-critical questions:

| Question | Finding |
|---|---|
| Does onboarding drive AI adoption? | Yes — completers have **72% higher AI adoption** (41.3% vs 24%, p<0.001) |
| What does retention look like? | **85% of users are lost within 48 hours** — the platform's most urgent problem |
| Who are Zerve's users? | 3 segments: Casual (74.7%), Engaged (17.3%), Power Users (8%) who generate 81.6% of all events |
| Is there a platform stability issue? | **Mac OS X users hit exceptions 46.3% of the time** vs 0.65% on Linux |
| How healthy is the AI feature adoption funnel? | 24% of users start AI tasks but only **7.4% accept suggestions** — a 3:1 abandonment ratio |

---

## 📁 Project Structure

```
zerve-product-analytics/
├── dashboard.py          # Streamlit interactive dashboard (8 tabs, Plotly visuals)
├── analysis/
│   ├── 01_load_sanity_check.py
│   ├── 02_onboarding_funnel.py
│   ├── 03_statistical_significance.py
│   ├── 04_user_segmentation_kmeans.py
│   ├── 05_forecast_daily_events.py
│   ├── 06_geography_device_health.py
│   ├── 07_ai_feature_usage.py
│   ├── 08_exception_deep_dive.py
│   ├── 09_feature_adoption.py
│   ├── 10_acquisition_sources.py
│   ├── 11_monetization_credits.py
│   ├── 12_canvas_block_complexity.py
│   ├── 13_sharing_virality.py
│   ├── 14_retention_cohort.py
│   ├── 15_correlation_matrix.py
│   ├── 16_pareto_power_users.py
│   ├── 17_time_of_day_patterns.py
│   ├── 18_browser_environment.py
│   └── 19_utm_acquisition_deep_dive.py
├── requirements.txt
└── README.md
```

> **Note:** `zerve_events.csv` (861MB, 3.5M rows) is not included in this repo.  
> The dashboard runs on pre-computed summary data when the CSV is absent.  
> To run the full pipeline, place `zerve_events.csv` in the project root.

---

## 🧠 Methods & Techniques

| Method | Used For |
|---|---|
| Data cleaning & schema validation | Handling 83-column sparse event log, mixed timestamp formats |
| Cohort funnel analysis | Onboarding start → completion → AI adoption |
| Chi-square test | Is AI adoption independent of onboarding completion? |
| Welch's t-test | Is the engagement difference statistically significant? |
| KMeans clustering (k=3) | User segmentation by engagement, errors, AI usage |
| Log transformation | Taming Pareto-distributed event count features before clustering |
| Logistic regression | Predicting AI feature adoption from user behaviour signals |
| OLS linear regression | 7-day daily event volume forecast |
| Retention curve analysis | Day-0 to Day-13 cohort retention |
| Pareto concentration analysis | Event share by top 1% / 10% of users |
| Geographic segmentation | Event volume and error rates by country and OS |
| Time-series pattern analysis | Hourly and day-of-week usage patterns |

---

## 💡 Key Findings

### 1. Onboarding Completion is the Strongest Activation Signal
- **88.3% completion rate** among users who start the tour (343 starters, 303 completers)
- Completers generate **3.4× more events** (654 vs 192 avg) and have **72% higher AI adoption**
- Chi-square p = 6.08 × 10⁻¹² — not a statistical artefact
- **Recommendation:** The 98% of users who never start the tour are the bigger problem — surface the tour more aggressively at first login

### 2. Day-1 Retention is a Business-Critical Problem
- **100% → 14.7% between Day 0 and Day 1** — 85% of users never return
- By Day 7, only 2.95% remain active
- **Recommendation:** Investigate first-session experience for casual users; deliver a "quick win" moment before they leave

### 3. Power-User Concentration Creates Platform Risk
- Top 1% (175 users) generate **36.3% of all events**
- Top 10% (1,754 users) generate **81.6% of all events**
- Platform engagement metrics are highly sensitive to power-user churn
- **Recommendation:** Implement a dedicated power-user retention programme

### 4. Mac OS X Has a Critical Exception Rate
- **46.3% exception rate on Mac OS X** vs 0.65% on Linux (the dominant OS at 68.3% of events)
- Top 1% of error-prone users generate 50% of all 347,985 exceptions
- **Recommendation:** File as P0 engineering bug — likely a Safari/browser API incompatibility

### 5. AI Suggestion Acceptance Rate Signals Quality Issues
- `agent_worker_created`: 23.96% of users
- `agent_accept_suggestion`: only 7.37% of users — a **3:1 start-to-accept gap**
- 60:1 input-to-output token ratio confirms analytics/data-ingestion workload pattern
- **Recommendation:** Audit AI output quality, relevance, and formatting for data analytics use cases

### 6. Acquisition is Hackathon-Dependent
- **Devpost is the #1 source** (468 users) — single event-driven channel
- 89.7% of users have no UTM attribution — growth strategy is operating blind
- **Recommendation:** Diversify acquisition and implement consistent UTM tagging

---

## 🚀 Running the Dashboard

```bash
# Install dependencies
pip install streamlit plotly pandas scikit-learn scipy

# Run dashboard
streamlit run dashboard.py
```

The dashboard works without the raw CSV — it renders pre-computed summary statistics from the full analysis. To run the full 19-block analysis pipeline, place `zerve_events.csv` in the project root and run each script in `analysis/` in order.

---

## 🛠 Tech Stack

- **Python 3.11**
- **pandas** — data loading, cleaning, groupby analysis
- **scikit-learn** — KMeans clustering, logistic regression, linear regression, StandardScaler
- **scipy.stats** — chi-square test, Welch's t-test
- **plotly** — interactive visualisations
- **streamlit** — dashboard framework
- **Zerve** — AI-assisted analytics platform (analysis pipeline built and run on Zerve)

---

## 📝 Notes on the Data

- **Dataset:** Zerve Application Event Analytics — PII-Redacted Sample
- **Size:** 3,509,628 rows × 83 columns (861MB)
- **Schema:** PostHog-style event log — one row per user action, sparse property columns
- **Date range:** September 2025 – April 2026
- **Users:** 17,541 unique person_ids

**Data quality observations:**
- 0 fully empty columns, but ~70 columns are >99% sparse (event-type-specific properties)
- Mixed timestamp precision (some rows have microseconds, some don't) — handled with `format='mixed'`
- Large file required `low_memory=False` to avoid pandas C-parser chunking bug on 861MB CSV

---

*Built by Mishthi Katariya · University of San Francisco · June 2026*

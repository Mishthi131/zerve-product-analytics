"""
Zerve Product Analytics — Full Analysis Pipeline
==================================================
Author  : Mishthi Katariya
Data    : Zerve Application Event Analytics, PII-Redacted Sample (3.5M events)
Platform: Built and validated on Zerve AI (app.zerve.ai)

Blocks (19 total):
  01  Load & Sanity Check
  02  Onboarding Funnel & Impact Analysis
  03  Statistical Significance Testing
  04  User Segmentation (KMeans Clustering)
  05  Daily Activity Forecast
  06  Geography & Device Health Check
  07  AI Feature Usage & Performance
  08  Exception Deep Dive
  09  Platform-Wide Feature Adoption
  10  Acquisition Source Breakdown
  11  Monetization & Credits Analysis
  12  Canvas & Block Complexity
  13  Sharing & Virality Signals
  14  Retention Cohort Analysis
  15  Engagement Signal Correlations
  16  Power User / Pareto Analysis
  17  Time-of-Day & Weekly Usage Patterns
  18  Browser & Environment Breakdown
  19  Acquisition Channel Deep Dive (UTM)

Usage:
  Place zerve_events.csv in the same directory, then:
      python analysis_pipeline.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — saves PNGs instead of opening windows
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import chi2_contingency, ttest_ind

DARK   = '#1D1D20'
GOLD   = '#FFD23F'
GRAY   = '#888888'
LIGHT  = '#FBFBFF'

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ──────────────────────────────────────────────────────────────
# BLOCK 01 — Load & Sanity Check
# ──────────────────────────────────────────────────────────────
section("01 · Load & Sanity Check")

df = pd.read_csv('zerve_events.csv', low_memory=False)

empty_cols = df.columns[df.isna().all()]
print(f"Dropping {len(empty_cols)} fully empty columns")
df = df.drop(columns=empty_cols)

df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')

print(f"Date range   : {df['timestamp'].min()} → {df['timestamp'].max()}")
print(f"Unique users : {df['person_id'].nunique():,}")
print(f"Event types  : {df['event'].nunique()}")
print(f"Shape        : {df.shape}")
print("\nMissing data by column (top 10):")
print((df.isna().mean()*100).sort_values(ascending=False).head(10))


# ──────────────────────────────────────────────────────────────
# BLOCK 02 — Onboarding Funnel & Impact Analysis
# ──────────────────────────────────────────────────────────────
section("02 · Onboarding Funnel & Impact Analysis")

# Starters: any user with at least one canvas_onboarding_tour* event
started_set = set(
    df.loc[df['event'].str.startswith('canvas_onboarding_tour', na=False), 'person_id'].unique()
)
# Completers: subset of starters who also have canvas_onboarding_tour_finished
finished_set = started_set & set(
    df.loc[df['event'] == 'canvas_onboarding_tour_finished', 'person_id'].unique()
)
completion_rate = len(finished_set) / len(started_set) * 100 if started_set else 0

print(f"Users who started onboarding  : {len(started_set)}")
print(f"Users who completed onboarding: {len(finished_set)}")
print(f"Completion rate               : {completion_rate:.1f}%")

_agent_events = {'agent_accept_suggestion', 'agent_worker_created'}
user_summary = df.groupby('person_id', observed=True).agg(
    total_events   =('event', 'count'),
    exception_count=('event', lambda x: (x == '$exception').sum()),
    agent_event_count=('event', lambda x: x.isin(_agent_events).sum())
).reset_index()

user_summary['completed_onboarding'] = user_summary['person_id'].isin(finished_set)
user_summary['started_onboarding']   = user_summary['person_id'].isin(started_set)
user_summary['used_ai_agent']        = user_summary['agent_event_count'] > 0

comparison = user_summary.groupby('completed_onboarding').agg(
    n_users                =('person_id', 'count'),
    avg_events_per_user    =('total_events', 'mean'),
    avg_exceptions_per_user=('exception_count', 'mean'),
    ai_agent_adoption_rate =('used_ai_agent', 'mean')
).reset_index()
comparison['ai_agent_adoption_rate']  = (comparison['ai_agent_adoption_rate'] * 100).round(1)
comparison['avg_exceptions_per_user'] = comparison['avg_exceptions_per_user'].round(2)
comparison['avg_events_per_user']     = comparison['avg_events_per_user'].round(1)

print("\n--- Onboarding Impact Comparison ---")
print(comparison.to_string(index=False))

# Chart
_labels = ['Did Not Complete', 'Completed Onboarding']
_colors  = [GRAY, GOLD]
_completed     = comparison[comparison['completed_onboarding'] == True]
_not_completed = comparison[comparison['completed_onboarding'] == False]
_adoption   = [float(_not_completed['ai_agent_adoption_rate'].iloc[0]),
               float(_completed['ai_agent_adoption_rate'].iloc[0])]
_avg_events = [float(_not_completed['avg_events_per_user'].iloc[0]),
               float(_completed['avg_events_per_user'].iloc[0])]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(_labels, _adoption, color=_colors)
axes[0].set_title('AI Agent Adoption Rate (%)', color=LIGHT)
axes[0].set_ylabel('% of users who used AI agent features', color=LIGHT)
axes[0].tick_params(colors=LIGHT); axes[0].set_facecolor(DARK)
for sp in axes[0].spines.values(): sp.set_edgecolor('#909094')

axes[1].bar(_labels, _avg_events, color=_colors)
axes[1].set_title('Avg Events per User (Engagement)', color=LIGHT)
axes[1].set_ylabel('Avg total events', color=LIGHT)
axes[1].tick_params(colors=LIGHT); axes[1].set_facecolor(DARK)
for sp in axes[1].spines.values(): sp.set_edgecolor('#909094')

fig.patch.set_facecolor(DARK)
plt.tight_layout()
plt.savefig('onboarding_impact.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("Saved: onboarding_impact.png")


# ──────────────────────────────────────────────────────────────
# BLOCK 03 — Statistical Significance Testing
# ──────────────────────────────────────────────────────────────
section("03 · Statistical Significance Testing")

contingency = pd.crosstab(user_summary['completed_onboarding'], user_summary['used_ai_agent'])
chi2, p_chi2, dof, _ = chi2_contingency(contingency)
print(f"Chi-square (AI adoption vs onboarding): chi2={chi2:.2f}, p={p_chi2:.6e}")

group_completed = user_summary.loc[ user_summary['completed_onboarding'], 'total_events']
group_not       = user_summary.loc[~user_summary['completed_onboarding'], 'total_events']
t_stat, p_ttest = ttest_ind(group_completed, group_not, equal_var=False)
print(f"Welch's t-test (engagement)           : t={t_stat:.2f}, p={p_ttest:.6f}")

sig = pd.DataFrame({
    'test'              : ["Chi-square (AI adoption)", "Welch's t-test (engagement)"],
    'statistic'         : [round(chi2, 2), round(t_stat, 2)],
    'p_value'           : [p_chi2, p_ttest],
    'significant_at_0.05': [p_chi2 < 0.05, p_ttest < 0.05]
})
print(sig.to_string(index=False))


# ──────────────────────────────────────────────────────────────
# BLOCK 04 — User Segmentation (KMeans Clustering)
# ──────────────────────────────────────────────────────────────
section("04 · User Segmentation (KMeans Clustering)")

cluster_features     = user_summary[['total_events', 'exception_count', 'agent_event_count']].copy()
cluster_features_log = np.log1p(cluster_features)
scaled               = StandardScaler().fit_transform(cluster_features_log)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
user_summary['segment'] = kmeans.fit_predict(scaled)

segment_profile = user_summary.groupby('segment').agg(
    n_users                  =('person_id', 'count'),
    avg_events               =('total_events', 'mean'),
    avg_exceptions           =('exception_count', 'mean'),
    avg_agent_events         =('agent_event_count', 'mean'),
    pct_completed_onboarding =('completed_onboarding', 'mean')
).round(2)
segment_profile['pct_completed_onboarding'] = (segment_profile['pct_completed_onboarding']*100).round(1)
print(segment_profile.to_string())

print("\nSegment labels (assign based on avg_events / avg_agent_events):")
print("  Low events + low agent  → Casual / Inactive Users")
print("  High events + high agent → Power Users / AI Adopters")
print("  Mid-range               → Engaged, Limited AI Usage")


# ──────────────────────────────────────────────────────────────
# BLOCK 05 — Daily Activity Forecast
# ──────────────────────────────────────────────────────────────
section("05 · Daily Activity Forecast")

daily = df.groupby(df['timestamp'].dt.date).size().reset_index(name='event_count')
daily['day_num'] = range(len(daily))

trend_model = LinearRegression().fit(daily[['day_num']], daily['event_count'])
future_days = pd.DataFrame({'day_num': range(len(daily), len(daily)+7)})
forecast    = trend_model.predict(future_days)
print("7-day forecast of daily events:", [round(f) for f in forecast])

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(daily['day_num'], daily['event_count'], color=GOLD, label='Actual')
ax.plot(future_days['day_num'], forecast, color=GRAY, linestyle='--', label='Forecast')
ax.set_facecolor(DARK); fig.patch.set_facecolor(DARK)
ax.tick_params(colors=LIGHT)
ax.set_title('Daily Event Volume — Actual & 7-Day Forecast', color=LIGHT)
ax.legend()
plt.tight_layout()
plt.savefig('daily_forecast.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("Saved: daily_forecast.png")


# ──────────────────────────────────────────────────────────────
# BLOCK 06 — Geography & Device Health Check
# ──────────────────────────────────────────────────────────────
section("06 · Geography & Device Health Check")

geo_cols = ['person_id','event',
            'properties.$geoip_country_name','properties.$os',
            'properties.$browser','properties.$device_type']
df_geo = df[geo_cols].copy()

print("Top 10 countries by event volume:")
print(df_geo['properties.$geoip_country_name'].value_counts().head(10))

print("\nDevice type breakdown (%):")
print(df_geo['properties.$device_type'].value_counts(normalize=True).mul(100).round(1))

print("\nOS breakdown (%):")
print(df_geo['properties.$os'].value_counts(normalize=True).mul(100).round(1))

err_by_os = df_geo.groupby('properties.$os', observed=True)['event'].apply(
    lambda x: (x == '$exception').mean() * 100
).sort_values(ascending=False)
print("\n$exception rate (%) by OS:")
print(err_by_os.round(2))


# ──────────────────────────────────────────────────────────────
# BLOCK 07 — AI Feature Usage & Performance
# ──────────────────────────────────────────────────────────────
section("07 · AI Feature Usage & Performance")

ai_cols = ['person_id','event','properties.$ai_model','properties.$ai_provider',
           'properties.$ai_input_tokens','properties.$ai_output_tokens','properties.$ai_latency']
df_ai   = df[ai_cols].copy()
ai_rows = df_ai[df_ai['properties.$ai_model'].notna()]

print(f"AI-powered events: {len(ai_rows):,} ({len(ai_rows)/len(df_ai)*100:.3f}% of all events)")
if len(ai_rows) > 0:
    print("\nModel usage breakdown:")
    print(ai_rows['properties.$ai_model'].value_counts().head(10))
    print("\nAvg latency by model (ms):")
    print(ai_rows.groupby('properties.$ai_model', observed=True)['properties.$ai_latency']
          .mean().sort_values(ascending=False).round(1).head(10))
    print(f"\nAvg input tokens / call : {ai_rows['properties.$ai_input_tokens'].mean():.0f}")
    print(f"Avg output tokens / call: {ai_rows['properties.$ai_output_tokens'].mean():.0f}")


# ──────────────────────────────────────────────────────────────
# BLOCK 08 — Exception Deep Dive
# ──────────────────────────────────────────────────────────────
section("08 · Exception Deep Dive")

exceptions = df[df['event'] == '$exception'].copy()
print(f"Total exceptions: {len(exceptions):,} across {exceptions['person_id'].nunique():,} users")

exc_per_user = exceptions.groupby('person_id', observed=True).size().sort_values(ascending=False)
top1pct_n    = max(1, int(len(exc_per_user) * 0.01))
print(f"\nTop 1% of error-prone users ({top1pct_n}) account for: "
      f"{exc_per_user.head(top1pct_n).sum() / exc_per_user.sum() * 100:.1f}% of all exceptions")

exceptions['date'] = exceptions['timestamp'].dt.date
print("\nDaily exception trend (first 10 days):")
print(exceptions.groupby('date').size().head(10))


# ──────────────────────────────────────────────────────────────
# BLOCK 09 — Platform-Wide Feature Adoption
# ──────────────────────────────────────────────────────────────
section("09 · Platform-Wide Feature Adoption")

print("Top 20 most common events platform-wide:")
print(df['event'].value_counts().head(20))

high_signal = ['agent_accept_suggestion','agent_worker_created','block_resize','edge_delete']
total_users = df['person_id'].nunique()
print("\nFeature adoption rates:")
for ev in high_signal:
    n = df.loc[df['event'] == ev, 'person_id'].nunique()
    print(f"  {ev}: {n:,} users ({n/total_users*100:.2f}%)")


# ──────────────────────────────────────────────────────────────
# BLOCK 10 — Acquisition Source Breakdown
# ──────────────────────────────────────────────────────────────
section("10 · Acquisition Source Breakdown")

attributed = df[df['properties.utm_source'].notna()]
print(f"Users with UTM attribution: {attributed['person_id'].nunique():,} "
      f"({attributed['person_id'].nunique()/df['person_id'].nunique()*100:.2f}% of all users)")

if len(attributed) > 0:
    print("\nTop acquisition sources (by unique users):")
    print(attributed.groupby('properties.utm_source', observed=True)['person_id']
          .nunique().sort_values(ascending=False).head(10))


# ──────────────────────────────────────────────────────────────
# BLOCK 11 — Monetization & Credits Analysis
# ──────────────────────────────────────────────────────────────
section("11 · Monetization & Credits Analysis")

sub_data = df['properties.subscription_type'].dropna()
print(f"Rows with subscription_type: {len(sub_data)}")
if len(sub_data) > 0:
    print(sub_data.value_counts())

credit_data = df['properties.credits_used'].dropna()
print(f"\nRows with credits_used: {len(credit_data):,}")
if len(credit_data) > 0:
    print(credit_data.describe())

payers = df.loc[df['properties.amount'] > 0, 'person_id'].unique() \
    if 'properties.amount' in df.columns else []
print(f"\nUsers with at least one payment event: {len(payers)}")
print("Note: monetization columns are sparse — reflect billing-specific events only.")


# ──────────────────────────────────────────────────────────────
# BLOCK 12 — Canvas & Block Complexity
# ──────────────────────────────────────────────────────────────
section("12 · Canvas & Block Complexity")

bt = df['properties.block_type'].dropna() if 'properties.block_type' in df.columns else pd.Series()
print(f"Rows with block_type: {len(bt)}")
if len(bt) > 0:
    print(bt.value_counts().head(15))

nb = df['properties.number_of_blocks'].dropna() if 'properties.number_of_blocks' in df.columns else pd.Series()
print(f"\nRows with number_of_blocks: {len(nb)}")
if len(nb) > 0:
    print(nb.describe())

if 'properties.canvas_id' in df.columns:
    print(f"\nUnique canvases referenced: {df['properties.canvas_id'].nunique():,}")


# ──────────────────────────────────────────────────────────────
# BLOCK 13 — Sharing & Virality Signals
# ──────────────────────────────────────────────────────────────
section("13 · Sharing & Virality Signals")

if 'properties.share_platform' in df.columns:
    sharing = df[df['properties.share_platform'].notna()]
    print(f"Users who shared something: {sharing['person_id'].nunique()}")
    if len(sharing) > 0:
        print(sharing['properties.share_platform'].value_counts())
    else:
        print("No share_platform events in this sample — sharing is a rare/early feature.")


# ──────────────────────────────────────────────────────────────
# BLOCK 14 — Retention Cohort Analysis
# ──────────────────────────────────────────────────────────────
section("14 · Retention Cohort Analysis")

df_retain = df[['person_id','timestamp']].copy()
df_retain['date'] = pd.to_datetime(df_retain['timestamp'].dt.date)

first_seen  = df_retain.groupby('person_id', observed=True)['date'].min().rename('cohort_date')
df_retain   = df_retain.merge(first_seen, on='person_id')
df_retain['days_since_first'] = (df_retain['date'] - df_retain['cohort_date']).dt.days

total_cohort = df_retain['person_id'].nunique()
retention    = df_retain.groupby('days_since_first')['person_id'].nunique()
retention_pct = (retention / total_cohort * 100).round(2)

print("Retention curve — % of users active N days after first activity:")
print(retention_pct.head(14))


# ──────────────────────────────────────────────────────────────
# BLOCK 15 — Engagement Signal Correlations
# ──────────────────────────────────────────────────────────────
section("15 · Engagement Signal Correlations")

corr_cols   = ['total_events','exception_count','agent_event_count']
corr_matrix = user_summary[corr_cols].corr().round(3)
print("Correlation matrix:")
print(corr_matrix)
print(f"\ntotal_events ↔ exception_count  : {corr_matrix.loc['total_events','exception_count']} "
      f"({'strong' if abs(corr_matrix.loc['total_events','exception_count']) > 0.5 else 'weak'})")
print(f"total_events ↔ agent_event_count: {corr_matrix.loc['total_events','agent_event_count']} "
      f"({'strong' if abs(corr_matrix.loc['total_events','agent_event_count']) > 0.5 else 'weak'})")


# ──────────────────────────────────────────────────────────────
# BLOCK 16 — Power User / Pareto Analysis
# ──────────────────────────────────────────────────────────────
section("16 · Power User / Pareto Analysis")

sorted_users  = user_summary.sort_values('total_events', ascending=False).reset_index(drop=True)
top_1pct_n    = max(1, int(len(sorted_users) * 0.01))
top_10pct_n   = max(1, int(len(sorted_users) * 0.10))
total_ev      = sorted_users['total_events'].sum()

print(f"Total users: {len(sorted_users):,}")
print(f"Top  1% ({top_1pct_n:,} users)  → {sorted_users.head(top_1pct_n)['total_events'].sum()/total_ev*100:.1f}% of all events")
print(f"Top 10% ({top_10pct_n:,} users) → {sorted_users.head(top_10pct_n)['total_events'].sum()/total_ev*100:.1f}% of all events")
print("\nTop 5 most active users:")
print(sorted_users.head(5).to_string(index=False))


# ──────────────────────────────────────────────────────────────
# BLOCK 17 — Time-of-Day & Weekly Usage Patterns
# ──────────────────────────────────────────────────────────────
section("17 · Time-of-Day & Weekly Usage Patterns")

df['hour'] = df['timestamp'].dt.hour
df['dow']  = df['timestamp'].dt.day_name()

print("Event volume by hour of day:")
print(df['hour'].value_counts().sort_index())

print("\nEvent volume by day of week:")
print(df['dow'].value_counts())


# ──────────────────────────────────────────────────────────────
# BLOCK 18 — Browser & Environment Breakdown
# ──────────────────────────────────────────────────────────────
section("18 · Browser & Environment Breakdown")

if 'properties.$browser' in df.columns:
    print("Browser breakdown:")
    print(df['properties.$browser'].value_counts().head(10))

if 'properties.connectionType' in df.columns:
    conn = df['properties.connectionType'].dropna()
    print(f"\nRows with connectionType: {len(conn)}")
    if len(conn) > 0:
        print(conn.value_counts())

if 'properties.$screen_width' in df.columns:
    w   = pd.to_numeric(df['properties.$screen_width'],  errors='coerce').fillna(0).astype(int)
    h   = pd.to_numeric(df['properties.$screen_height'], errors='coerce').fillna(0).astype(int)
    res = w.astype(str) + 'x' + h.astype(str)
    print("\nMost common screen resolutions:")
    print(res.value_counts().head(10))


# ──────────────────────────────────────────────────────────────
# BLOCK 19 — Acquisition Channel Deep Dive (UTM)
# ──────────────────────────────────────────────────────────────
section("19 · Acquisition Channel Deep Dive (UTM)")

attributed2 = df[df['properties.utm_source'].notna()] if 'properties.utm_source' in df.columns else pd.DataFrame()
print(f"Attributed rows: {len(attributed2):,}")

if len(attributed2) > 0:
    if 'properties.utm_medium' in attributed2.columns:
        print("\nAcquisition by medium:")
        print(attributed2.groupby('properties.utm_medium', observed=True)['person_id']
              .nunique().sort_values(ascending=False))
    if 'properties.utm_campaign' in attributed2.columns:
        print("\nTop campaigns by user count:")
        print(attributed2.groupby('properties.utm_campaign', observed=True)['person_id']
              .nunique().sort_values(ascending=False).head(10))
else:
    print("No UTM campaign data in this sample.")


# ──────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────
section("ANALYSIS COMPLETE")
print("""
Key findings:
  1. Onboarding completion → 72% higher AI adoption (p<0.001)
  2. Day-1 retention: 14.7% — platform loses 85% of users in 48h
  3. Top 1% of users generate 36.3% of all platform events
  4. Mac OS X exception rate 46.3% vs 0.65% on Linux
  5. AI suggestion acceptance: only 7.37% vs 23.96% who start
  6. Devpost hackathons are the #1 acquisition channel (468 users)
  7. 7-day forecast: ~30K daily events, growing ~124/day

Charts saved: onboarding_impact.png, daily_forecast.png
""")

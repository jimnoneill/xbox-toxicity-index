"""Old (v2 archives, original outputs) vs new (v3 archives, shadow outputs) for every Lee-dependent manuscript number."""
import json
from pathlib import Path

import pandas as pd

R = Path.home() / "x_box/pipeline"
BASE = R / "output/v7/lee_v3_20261130"
SH = BASE / "pipeline"
ROOTS = {"old": R, "new": SH}
TAG = {"old": "v2_parquet", "new": "v3"}


def js(root, rel):
    return json.load(open(root / rel))


rows = []


def add(loc, what, fn, src):
    vals = {}
    for k, root in ROOTS.items():
        try:
            vals[k] = fn(root, k)
        except Exception as e:  # keep going; report the failure in the table
            vals[k] = f"ERROR {type(e).__name__}: {e}"
    rows.append(dict(location=loc, number=what, old=vals["old"], new=vals["new"], source=src))


T6 = "output/v7/t6/numbers_t6.json"
T6B = "output/v7/t6b/numbers_t6b.json"
LS = lambda k: f"output/v7/temporal/lee_location_summary_{TAG[k]}.json"
LST = "manuscript/epjds_submission_work/rq1_strict_v2_fig5/lee_strict.json"
r1, r3, r4 = (lambda x: round(float(x), 1)), (lambda x: round(float(x), 3)), (lambda x: round(float(x), 4))

for y in range(2022, 2027):
    add("main [9],[144]; S9.2", f"personal posts per day {y}",
        lambda r, k, y=y: r1(js(r, T6)["volume_models"]["volume"]["personal_per_day_by_year"][str(y)]),
        f"{T6} volume_models.volume.personal_per_day_by_year")
for y in range(2022, 2027):
    add("S9.2", f"official posts per day {y}",
        lambda r, k, y=y: r1(js(r, T6)["volume_models"]["volume"]["official_per_day_by_year"][str(y)]),
        f"{T6} volume_models.volume.official_per_day_by_year")
add("main [147],[152],[162]", "personal posts per day 2025 / 2022 (twentyfold)",
    lambda r, k: r1(js(r, T6)["volume_models"]["volume"]["personal_per_day_by_year"]["2025"]
                    / js(r, T6)["volume_models"]["volume"]["personal_per_day_by_year"]["2022"]), f"{T6} ratio of the two")
add("main [144]", "personal / official volume ratio (sixteen times)",
    lambda r, k: r1(js(r, T6)["volume_models"]["volume"]["ratio_personal_to_official"]),
    f"{T6} volume_models.volume.ratio_personal_to_official")
add("main [9],[147]", "personal mean TI7, non-repost (0.343)",
    lambda r, k: r3(js(r, T6)["content"]["personal_nonretweet_TI7_overall"]), f"{T6} content.personal_nonretweet_TI7_overall")
add("main [147]", "official mean TI7, non-repost (0.341)",
    lambda r, k: r3(js(r, T6)["content"]["official_nonretweet_TI7_overall"]), f"{T6} content.official_nonretweet_TI7_overall")
for dim in ("tribal", "irony"):
    for acct in ("personal", "official"):
        add("main [147]", f"{acct} mean p_{dim}, non-repost",
            lambda r, k, a=acct, d=dim: r3(js(r, T6)["content"][f"{a}_nonretweet_p_{d}_overall"]),
            f"{T6} content.{acct}_nonretweet_p_{dim}_overall")
for acct in ("personal", "official"):
    for y in range(2022, 2027):
        add("main [147],[148]; S9.2", f"{acct} yearly TI7 {y}",
            lambda r, k, a=acct, y=y: r3(js(r, T6)["content"][f"{a}_by_year"][str(y)]["TI7"]),
            f"{T6} content.{acct}_by_year.TI7")
    add("main [147],[152]", f"{acct} yearly TI7 range 2022 to 2026",
        lambda r, k, a=acct: [r3(min(v["TI7"] for v in js(r, T6)["content"][f"{a}_by_year"].values())),
                              r3(max(v["TI7"] for v in js(r, T6)["content"][f"{a}_by_year"].values()))],
        f"{T6} content.{acct}_by_year")
CD = lambda r, key, f: js(r, T6)["contrast"]["descriptors_full"][key][f]
for f, rnd in (("A_n", r3), ("sessions_per_day_30", r3), ("events_per_session_30", r3), ("night_00_06", r4),
               ("entropy", r3), ("weekend_share", r4)):
    for acct in ("personal", "official"):
        add("main [144],[145]; S6 [78]", f"{acct} clean events {f}",
            lambda r, k, a=acct, f=f, rnd=rnd: rnd(CD(r, f"{a}|clean_events", f)),
            f"{T6} contrast.descriptors_full['{acct}|clean_events'].{f}")
add("main [144]", "personal peak local hour", lambda r, k: js(r, T6)["contrast"]["personal_model_trans_dc"]["peak_hour"],
    f"{T6} contrast.personal_model_trans_dc.peak_hour")
add("main [144]", "personal reply share of all posts", lambda r, k: r4(js(r, T6)["contrast"]["personal_type_share_all"]["reply"]),
    f"{T6} contrast.personal_type_share_all.reply")
for feat in ("posts_per_day", "entropy_norm", "night_00_06", "weekend_share"):
    add("main [145]", f"personal rank of 37 among 36 office accounts: {feat}",
        lambda r, k, f=feat: js(r, T6)["contrast"]["reference"]["lee_BasedMikeLee"][f]["rank_of_37"],
        f"{T6} contrast.reference.lee_BasedMikeLee.{feat}.rank_of_37")
for key in ("archive_total", "api_total", "archive_zero_days", "both_zero_days", "archive_zero_but_counts_positive",
            "days_archive_above_counts", "total_excess_posts", "days_archive_below_counts", "total_deficit_posts"):
    add("main [146]", f"daily completeness: {key}", lambda r, k, key=key: js(r, T6)["completeness"][key],
        f"{T6} completeness.{key}")
add("main [146]", "longest silence in own 2022 window (ET days)",
    lambda r, k: js(r, T6B)["own_race_2022"]["descriptive"]["longest_zero_run_in_window"]["et_days"],
    f"{T6B} own_race_2022.descriptive.longest_zero_run_in_window.et_days")
add("main [146]", "counts-endpoint posts inside that silence",
    lambda r, k: js(r, T6B)["own_race_2022"]["descriptive"]["longest_zero_run_in_window"]["counts_endpoint_posts_in_full_utc_days_inside"],
    f"{T6B} own_race_2022.descriptive.longest_zero_run_in_window")
for per in ("before_window", "window", "after_window_2022"):
    add("main [146]", f"personal posts per day, {per} (0.3/1.2/7.8)",
        lambda r, k, per=per: r1((lambda d: d[(d.account == "personal") & d.period.str.startswith(per + " ")])(
            pd.read_csv(r / "output/v7/t6b/descriptive_2022.csv")).mean_per_day.iloc[0]),
        "output/v7/t6b/descriptive_2022.csv mean_per_day")
for acct in ("personal", "official"):
    for df in (3, 5, 8, 12, 16):
        add("main [148]; S9.2", f"{acct} Jan 2025 step rate ratio, spline df {df}",
            lambda r, k, a=acct, df=df: round(js(r, T6B)["january_2025_transition"][f"{a}_rate_ratio_by_spec"][f"main_df{df}"][0], 2),
            f"{T6B} january_2025_transition.{acct}_rate_ratio_by_spec.main_df{df}[0]")
    add("S9.2", f"{acct} spline df preferred by AIC",
        lambda r, k, a=acct: min(js(r, T6B)["january_2025_transition"][f"{a}_aic_by_spline_df"].items(), key=lambda kv: kv[1])[0],
        f"{T6B} january_2025_transition.{acct}_aic_by_spline_df")
add("S6 [77]; main [43]", "posts in the location summary", lambda r, k: js(r, LS(k))["n_posts"], "temporal/lee_location_summary_<tag>.json n_posts")
add("S6 [77]", "Lee vote days", lambda r, k: js(r, LS(k))["lee_vote_days"], "temporal/lee_location_summary_<tag>.json lee_vote_days")
add("S6 [77]", "posts by day class", lambda r, k: js(r, LS(k))["day_class_posts"], "temporal/lee_location_summary_<tag>.json day_class_posts")
add("main [144]; S6 [78]", "post-level night share by location scenario",
    lambda r, k: {s: round(100 * v["night_00_06"], 2) for s, v in js(r, LS(k))["scenarios"].items()},
    "temporal/lee_location_summary_<tag>.json scenarios.*.night_00_06")
for acct, pair in (("personal", "R_vs_P"), ("personal", "RTO_vs_PTO"), ("official", "R_vs_P"), ("official", "RTO_vs_PTO")):
    add("main [151]", f"{acct} Lee transfer {pair} skill (CI)",
        lambda r, k, a=acct, p=pair: [round(100 * js(r, LST)[a][p]["skill"], 2)] + [round(100 * x, 2) for x in js(r, LST)[a][p]["ci95"]],
        f"{LST} {acct}.{pair}")
    if pair == "R_vs_P":
        add("main [151]", f"{acct} Lee transfer events", lambda r, k, a=acct: js(r, LST)[a]["n_events"], f"{LST} {acct}.n_events")


def p3vol(r, k):
    d = pd.read_csv(r / "output/v7/p3/full/lee_predictions.csv")
    d = d[d.target == "d_logvol"]
    out = {}
    for o, g in d.groupby("origin"):
        g = g.dropna(subset=["hi90"])
        out[int(o)] = dict(actual=round(float(g.actual.iloc[0]), 3), models=int(len(g)),
                           outside_90=int((~g.in_interval.astype(bool)).sum()), max_hi90=round(float(g.hi90.max()), 3))
    return out


add("main [151]", "annual volume change vs member 90% intervals (p3 d_logvol)", p3vol, "output/v7/p3/full/lee_predictions.csv")
add("main [19],[43]", "personal posts in archive",
    lambda r, k: int(len(pd.read_parquet(r / "data/BasedMikeLee_archive_v2.parquet", columns=["id"]))), "data/BasedMikeLee_archive_v2.parquet")
add("main [19],[43]", "official posts in archive",
    lambda r, k: int(len(pd.read_parquet(r / "data/SenMikeLee_2022_2026.parquet", columns=["id"]))), "data/SenMikeLee_2022_2026.parquet")
add("main [19],[43]", "personal first and last post (UTC date)",
    lambda r, k: [str(x)[:10] for x in pd.read_parquet(r / "data/BasedMikeLee_archive_v2.parquet", columns=["created_at"]).created_at.agg(["min", "max"])],
    "data/BasedMikeLee_archive_v2.parquet")

# monthly agreement with X's counts (counts taken 2026-10-07; they include both versions of edited posts)
cnt = pd.read_csv(R / "data/lee_merged_vs_counts_20261008.csv").rename(columns={"m": "month"})[["month", "merged", "api"]]
drop = pd.read_csv(R / "data/rehydration_20261130/lee_drop_list.csv", dtype={"id": str})
v2 = pd.read_parquet(R / "data/BasedMikeLee_archive_v2.parquet", columns=["id", "created_at"])
v2["id"] = v2.id.astype(str)
v2["month"] = v2.created_at.astype(str).str[:7]
v2 = v2.merge(drop[drop.account == "BasedMikeLee"][["id", "reason"]], on="id", how="left")
mon = v2.groupby("month").agg(v2=("id", "size"), v3=("reason", lambda s: int(s.isna().sum())),
                              edited_old=("reason", lambda s: int((s == "older_version_of_edited_post").sum())),
                              gone=("reason", lambda s: int(s.notna().sum() - (s == "older_version_of_edited_post").sum()))).reset_index()
mon = mon.merge(cnt, on="month", how="inner")
mon["v2_minus_gone"] = mon.v2 - mon.gone
for c in ("v2", "v3", "v2_minus_gone"):
    mon[f"pct_{c}"] = (100 * (mon[c] - mon.api) / mon.api).round(2)
mon.to_csv(BASE / "monthly_vs_counts.csv", index=False)
agree = {}
for c in ("v2", "v3", "v2_minus_gone"):
    off = mon[mon[f"pct_{c}"].abs() > 1.0]
    agree[c] = dict(months=int(len(mon)), months_off_more_than_1pct=int(len(off)),
                    which={r.month: float(r[f"pct_{c}"]) for _, r in off.iterrows()})
rows.append(dict(location="main [43]", number="months whose archive count differs from X's count by more than 1 percent",
                 old=agree["v2"], new=agree["v3"], source="monthly_vs_counts.csv (also v2_minus_gone: %s)" % json.dumps(agree["v2_minus_gone"])))
for m_ in ("2024-11", "2025-03"):
    r_ = mon[mon.month == m_].iloc[0]
    rows.append(dict(location="main [43]", number=f"{m_} archive vs X count", old=f"{r_.v2} vs {r_.api} ({r_.pct_v2:+.1f}%)",
                     new=f"{r_.v3} vs {r_.api} ({r_.pct_v3:+.1f}%)", source="monthly_vs_counts.csv"))

out = pd.DataFrame(rows)
out["changed"] = out.old.astype(str) != out.new.astype(str)
out.to_csv(BASE / "lee_v3_numbers.csv", index=False)
(BASE / "lee_v3_numbers.json").write_text(json.dumps(rows, indent=1, default=str))
for _, r in out.iterrows():
    print(f"{'*' if r.changed else ' '} {r.location} | {r.number} | old {r.old} | new {r.new}")

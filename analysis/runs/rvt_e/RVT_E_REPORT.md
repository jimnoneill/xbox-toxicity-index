# RVT-E: five checks on the viability-framework results

Date: 2026-11-12, anger section and E3 table updated 2026-11-15. Design frozen and pushed before estimation (commit b222305, `scripts/v7/rvt_e_DESIGN.md`). Code: `scripts/v7/rvt_e_01` to `rvt_e_07` (commits a2da3aa, 418e5e2). Result files: `analysis/runs/rvt_e/` (this folder, not tracked in the public repository) and `~/x_box/pipeline/output/v7/rvt_e/` on hpcf.

Every number below comes from a result file named in the "Source" line under each table. Rounded here; full precision is in the files.

## 1. What the checks found

1. **The nulls on individual history are now bounded, unevenly.** For content they are tight: any effect of the previous election on a member's TI7 response is under about one tenth of the party-control effect. For volume the bound is loose: effects up to about four tenths of the election effect are not excluded.
2. **The weak correlation of a member's responses across elections is real, not measurement error.** A single response is measured with reliability 0.59 (TI7) and 0.78 (volume), yet responses to successive elections correlate at about 0.1 after correction. Levels are a different matter: a member's level in one campaign correlates at about 0.6 with the level in the next.
3. **The content result is specific to the scores.** The TI7 contrast at changes in party control is 1.15 standard deviations. The largest contrast any arbitrary letter-count feature shows, at real or placebo dates, is 0.27. The check also shows that member-clustered p values are too small for this contrast, so the result should be stated against the placebo features and placebo dates, not against its clustered standard error.
4. **Nothing moves at the election in content.** The losing group's TI7 does not shift when the outcome becomes known (pooled step 0.000) and shifts at the seating (0.051). The step specific to losing power, losers minus gainers, is clear in 2021 only. At the two House changes the gaining group also stepped up on the day a new Congress opened.
5. **On the one account with engagement counts, yesterday's feedback predicted neither the next day's content nor its volume.** The interval for volume is wide enough to include effects of the size reported for ordinary users.
6. **A member's own deviations do persist, for months.** After the shared party movement is removed, a member's weekly TI7 and volume are still correlated with their own values half a year later and barely a year later.

7. **Anger: two scores that agree, both outside the index.** A check of the E3 table led to a correction in how the general-purpose emotion model's classes were named (Section 4, E7). With that fixed, the emotion model's anger class and our own anger classifier tell one story: each marks 29 percent of posts, they agree with each other, both rise when a party loses power, and both move with performative outrage. The index and every theory test are unaffected. Proposed wording for the manuscript's anger passages is in Section 6.

Taken together: the state has memory (item 6), the member has a stable level (item 2), and what does not carry over is the response to a recurring constraint (items 1 and 2). That is a sharper statement than "experience made no detectable difference".

## 2. Why these checks

Each check answers a weakness that a quantitative reader would raise, and each has a precedent in the literature the search turned up (Section 9).

| Check | Weakness | Precedent |
|---|---|---|
| E1 bounds | A null without a bound says nothing about how large an effect could hide | Equivalence testing (Schuirmann 1987; Lakens 2017) |
| E2 reliability | Change scores are noisy, and noisy measures correlate weakly even when the trait is stable | Spearman's correction for attenuation; Cronbach and Furby 1970 on change scores |
| E3 placebo outcomes | An arbitrary text feature can fit as well as a meaningful one (Burton, Cruz and Hahn 2021) | Negative-control outcomes (Lipsitch et al. 2010) |
| E4 dating | A step at a step-shaped event does not show where the response is anchored | Opposition parties are more uncivil (Törnberg and Chueri 2025); the trailing candidate goes negative (Skaperdas and Grofman 1995) |
| E5 feedback | The literature finds experience effects at the scale of days, from feedback (Brady et al. 2021; Lindström et al. 2021); our tests used events that recur once in two years | Same |
| E6 persistence | Same question for the corpus, which has no engagement counts | State dependence versus heterogeneity (Heckman 1981) |

## 3. Common construction

Congressional corpus, members of the two major parties in office, 2017-06-21 to 2023-07-11: 1,166,408 member-days, 753 members. State of a member over a set of days: TI7 is the post-weighted mean over non-repost posts; log event rate is ln((events + 0.5)/days). Election response, as in the second set of tests: state from Labor Day to election day minus state in the 56 days before. Displacement at a change in party control, as in the second set of tests: state in the 180 days after minus the 180 days before.

## 4. Results

### E1. Bounds on the tests of individual history

No new estimation. Intervals and bounds from stored estimates. Margin for "bounded": 30 percent of the benchmark environmental effect, the rule fixed in the first design on 2026-10-13.

| Test | Estimate (SE) | 90% interval | Margin | Verdict | Largest effect in the 95% interval, as share of benchmark |
|---|---|---|---|---|---|
| Earlier time out of power (2009 to 2022 dataset, pooled) | -0.006 (0.014) | -0.028 to 0.017 | 0.03 | bounded | 0.033, 33% of 0.10 |
| Veterans versus newcomers, difference in differences (pooled) | -0.003 (0.011) | -0.021 to 0.015 | 0.03 | bounded | 0.025, 25% of 0.10 |
| Previous margin on the change in election response, TI7 | 0.0026 (0.0021) | -0.0008 to 0.0060 | 0.0195 | bounded | 0.0067, 10% of 0.065 |
| Previous margin on the change in election response, log event rate | -0.006 (0.031) | -0.057 to 0.045 | 0.048 | not bounded | 0.067, 42% of 0.161 |

Sample sizes: 662 member-changes from 453 members; 722 member-windows; 575 pairs from 359 members; 601 pairs from 372 members. Minimum detectable effects (2.8 SE): 0.039, 0.031, 0.0058, 0.087.

Plain meaning: for content, the data rule out any effect of earlier experience larger than a third of the party-control effect in the 2009 to 2022 dataset, and larger than a tenth of it in the corpus. For volume, an effect of the previous election as large as four tenths of the election effect itself could still be there.

One thing to know before quoting the pooled veterans result. By party the estimates have opposite signs and are not bounded: Democrats 0.022 (SE 0.011, p = 0.043 clustered, 0.037 wild bootstrap; 95% interval 0.001 to 0.042), Republicans -0.022 (SE 0.018; -0.058 to 0.015). The Democratic estimate is no larger than the Democratic placebo for 2011-12 against 2013-14, a pair of windows with no spell out of power between them: -0.028 (95% interval -0.045 to -0.010). So the party-specific numbers sit inside the instability that the placebos measure.

Correlation of responses to successive elections, with intervals: TI7 0.070 (95% interval -0.012 to 0.150; 581 pairs), log event rate 0.084 (0.005 to 0.161; 624 pairs).

Source: `e1_bounds.json`; party placebos in `e7_derived.json` (key `H1b_placebos_by_party`).

### E2. Reliability of a member's single response

Split-half: odd and even days of each period, Spearman-Brown to full length. Members on the ballot, 1,260 member-cycles from 633 members. Intervals from 2,000 bootstrap resamples of members.

| Quantity | TI7 | Log event rate |
|---|---|---|
| Reliability of one election response | 0.59 (0.52 to 0.66) | 0.78 (0.73 to 0.83) |
| Correlation of responses across successive elections | 0.07 (-0.03 to 0.16) | 0.07 (-0.01 to 0.17) |
| Same, corrected for unreliability | 0.12 (-0.05 to 0.27) | 0.09 (-0.01 to 0.22) |
| Reliability of the level in the campaign window | 0.95 (0.94 to 0.96) | 0.98 (0.98 to 0.99) |
| Correlation of levels across successive elections | 0.62 (0.55 to 0.68) | 0.63 (0.55 to 0.71) |
| Same, corrected | 0.65 (0.58 to 0.71) | 0.65 (0.56 to 0.73) |

The correlations in the second row are computed after removing cycle means. The raw values reproduce the stored ones (0.070 and 0.084). With at least 10 posts per half-period, TI7 reliability is 0.63 (0.56 to 0.68) and the corrected correlation 0.11 (-0.04 to 0.26).

Reading fixed in advance: reliability at least 0.5 at its lower bound and corrected correlation below 0.5 at its upper bound means "measured well and does not persist". Both coordinates meet it.

Plain meaning: how strongly a member reacts to one election is measured well enough that a stable habit of reacting would show. It does not show. How provocative and how active a member is does carry over from one campaign to the next. Members differ durably in level and not in how they respond.

A consequence worth stating: the reliable part of a response belongs to the cycle, not to the member. That fits a response set by the conditions of that race, and it does not fit a fixed personal style of responding any better than it fits learning from the previous race.

Secondary: the displacement at changes in party control is measured with reliability 0.84 for TI7 (0.81 to 0.87) and 0.96 for log event rate (0.94 to 0.97), over 1,163 member-changes from 573 members. Member-level analyses of that displacement, including the resource-combination models, are therefore not limited by measurement error in the outcome.

Source: `e2_reliability.json` (keys `election_min5`, `election_min10`, `displacement_min5`).

### E3. Placebo outcomes at changes in party control

Same model as the stored test (lost minus gained, change indicators, clustering by member), run on four arbitrary letter-count features and on every score. The TI7 contrast reproduces the stored value (0.06496 against 0.06496; one year before, 0.01395 against 0.01395). "Standardized" divides each contrast by the standard deviation of that outcome's displacement across members.

Arbitrary features:

| Feature (share of letters) | Real dates: standardized, Holm p | One year before: standardized, Holm p |
|---|---|---|
| x, y or z | -0.03, 1.00 | -0.27, < 0.001 |
| n to z | 0.02, 1.00 | 0.16, 0.002 |
| Vowels | 0.05, 1.00 | -0.15, 0.037 |
| Odd positions of the alphabet | -0.17, 0.024 | -0.05, 0.40 |
| Log number of letters (style, not a placebo) | 0.05 | 0.08 |

TI7: 1.15 at the real dates, 0.25 one year before.

Reading fixed in advance: one arbitrary feature reaches Holm p < 0.05 at the real dates, so the content result is reported as a multiple of the largest arbitrary contrast and not as "specific" without qualification. That multiple is 7.0 at the real dates. Against the largest arbitrary contrast at any date (0.27), TI7 is 4.3 times larger at the real dates and 0.9 times, that is, no larger, one year before.

Plain meaning, two parts.

- The rise in TI7 among members who lost power is far larger than anything an arbitrary property of the text shows. It is not a by-product of the two parties' language drifting apart.
- Four of the eight arbitrary tests have clustered p < 0.05, where about 0.4 would be expected by chance. Members of a party move together, so clustering by member understates the uncertainty of a contrast between parties. Two things follow for the paper. The standard error of the 0.065 contrast (0.003) should not be read at face value. And the contrast "one year before" (0.014), which the paper cites as small, is exactly as large as arbitrary features show at those dates: it is the ordinary drift between two parties over a year, not a pre-existing trend in provocation.

All scores, standardized contrast at the real dates (one year before in parentheses):

| Score | In the index | Contrast |
|---|---|---|
| Negative sentiment | yes | 1.31 (0.17) |
| Performative outrage | yes | 1.21 (0.20) |
| Tribal signaling | yes | 1.10 (0.28) |
| Offensive language | yes | 1.01 (0.18) |
| Ragebait | yes | 0.99 (0.33) |
| Toxicity | yes | 0.31 (0.12) |
| Irony | yes | 0.01 (0.21) |
| Anger, purpose-trained classifier (genuine anger) | no | 1.27 (0.18) |
| Engagement bait | no | 1.25 (0.18) |
| Epistemic | no | 1.07 (0.29) |
| Hate | no | 0.41 (0.33) |
| Policy advocacy | no | 0.33 (0.17) |
| Anger, general-purpose emotion model | no | 1.08 (0.26) |
| Optimism, general-purpose emotion model | no | -1.23 (-0.06) |
| Agency | no | -1.12 (-0.20) |

Plain meaning: five of the seven components move by about one standard deviation or more, and so do six scores outside the index, two of them downward. General-purpose toxicity (0.31) and hate (0.41) barely clear the floor set by arbitrary features (0.27), irony does not move, and policy advocacy (0.33) barely moves. This is the paper's point about general-purpose toxicity classifiers, shown in a second way.

The two anger scores move together: members who lose power become angrier by both, and less optimistic by the emotion model. (In the first run of this table the emotion model's anger row carried its optimism values; E7 explains the correction. All other rows are identical in both runs.)

Source: `e3_placebo_outcomes.json`; floors and multiples in `e7_derived.json` (key `E3`). 1,140 member-changes from 564 members at the real dates; 3,243,731 non-repost posts with text.

### E4. Election or seating

Daily series for members in office throughout each window (120 days before the election to 120 days after the seating). One model with a trend, day of week, a step at the election and a step at the seating. Placebo p values from 50 random anchor dates per change.

TI7, steps:

| Change | Members (lost, gained) | Losing group: election | Losing group: seating | Gaining group: seating | Lost minus gained: election | Lost minus gained: seating |
|---|---|---|---|---|---|---|
| 2018 election, 2019 seating | 165, 176 | 0.004 (p 0.92) | 0.047 (p 0.10) | 0.038 (p 0.31) | -0.026 (p 0.37) | 0.009 (p 0.76) |
| 2020 election, 2021 seating | 212, 248 | 0.003 (p 0.88) | 0.051 (p 0.10) | -0.017 (p 0.51) | 0.008 (p 0.78) | 0.068 (p 0.02) |
| 2022 election, 2023 seating | 179, 181 | -0.006 (p 0.84) | 0.056 (p 0.08) | 0.026 (p 0.31) | 0.018 (p 0.45) | 0.029 (p 0.33) |
| Mean of the three (SE from placebo spread) | | 0.000 (0.015) | 0.051 (0.015) | 0.016 (0.016) | 0.000 (0.016) | 0.036 (0.017) |
| Fisher p over the three | | 0.99 | 0.026 | 0.43 | 0.67 | 0.10 |

Reading fixed in advance, on the lost-minus-gained series: "neither" (Fisher p 0.67 at the election, 0.10 at the seating). The single-group columns are secondary and their pooling was computed after the results were seen.

What the table supports.

- **No shift at the election.** In all three changes and in every series, the step when the outcome became known is indistinguishable from zero. The losing group's pooled step is 0.000.
- **The losing group steps up at the seating in all three changes** (0.047, 0.051, 0.056), and BIC prefers a seating-only model for that series each time (by 39.8, 31.0 and 55.1 over no step). These match the steps already in the paper (0.036, 0.040, 0.044) with a stricter sample.
- **At the two House changes the gaining group also stepped up at the seating** (0.038 and 0.026), which is the day a new Congress opens. The step that belongs to losing power, losers minus gainers, is 0.009 in 2019 and 0.029 in 2023, neither distinguishable from placebo dates. In 2021, when the presidency changed, it is 0.068 and larger than at any of the 50 placebo dates.
- **The before-and-after contrast is still there in the House changes.** The lost-minus-gained period means rise from -0.078 to -0.043 around 2019 and from -0.103 to -0.061 around 2023. The daily series cannot place that rise on a day.

Plain meaning: members respond when the conditions of office change, not when they learn that the conditions will change. That holds for all three changes. Whether the response is abrupt for the losing party in particular is shown for 2021 and not resolved for 2019 and 2023, because a new Congress moves both parties on the same day.

Two calibration notes for anyone quoting step sizes.

- The spread of step estimates over placebo dates is about twice the Newey-West standard error (ratio 2.2 for the losing group's seating step, 1.9 for the difference series). Use placebo p values, as the paper already does for the three steps.
- Party-difference steps of 0.05 to 0.06 occur without any change in control. The same structure placed one year after the 2018 pair (seating date in January 2020) gives -0.061, and one year before the 2020 pair gives -0.050.

Volume (mean ln(1 + events) per member-day), lost minus gained:

| Change | Election step | Seating step |
|---|---|---|
| 2018, 2019 | -0.160 (p 0.08) | -0.079 (p 0.25) |
| 2020, 2021 | -0.115 (p 0.08) | -0.048 (p 0.31) |
| 2022, 2023 | -0.007 (p 0.96) | -0.005 (p 0.88) |
| Mean (SE from placebo spread) | -0.094 (0.042) | -0.044 (0.034) |
| Fisher p | 0.11 | 0.51 |

Reading fixed in advance: "neither". Descriptively, where the losing group's volume fell relative to the gaining group, it fell at the election (2018 and 2020), not at the seating. Both groups' volume rises at the seating (gaining group 0.23, 0.18, 0.25; Fisher p 0.009), which is the opening of a Congress and not a response to power. This is suggestive of the pattern in the earlier tests, content tied to office and volume tied to the campaign, and it is not established by this test.

Source: `e4_dating.json`; pooled single-group figures, placebo-based SEs and ratios in `e7_derived.json` (key `E4`).

### E5. Feedback on the one account with engagement counts (exploratory)

The congressional corpus has no like or repost counts, so this could only be run on the personal account of the case-study senator: 48,349 non-repost posts, 2022-07-24 to 2026-10-06, 1,536 days.

| Coefficient | Estimate | 95% interval | p | Days |
|---|---|---|---|---|
| Content: premium earned by provocative posts on day t, on TI7 of day t+1 | 0.004 SD of TI7 per SD of premium | -0.050 to 0.058 | 0.88 | 1,184 |
| Same, lead placebo (premium of day t+2) | 0.003 | -0.061 to 0.066 | 0.94 | 1,156 |
| Volume: feedback surprise on day t, on posts of day t+1 | -1.4% posts per doubling of feedback | -5.5% to 2.9% | 0.52 | 1,396 |
| Same, lead placebo (surprise of day t+2) | -3.6% | -7.6% to 0.6% | 0.09 | 1,397 |

Plain meaning: on this account, a day on which provocative posts were rewarded more than the rest was not followed by a more provocative day, and a day of unusually high feedback was not followed by more posting. The content interval is narrow. The volume interval is not: it includes the 2 to 3 percent per doubling that Brady et al. (2021) report for outrage expression among ordinary users, and the lead placebo is as large as the estimate. So this test finds no learning signal and cannot exclude one of the published size for volume. One account; it says nothing about Congress.

Source: `e5_feedback_single_account.json`; intervals and per-doubling figures in `e7_derived.json` (key `E5`).

### E6. How long a member's own deviation lasts (descriptive)

Weekly state per member, minus the party's mean that week, minus the member's own mean. 165,910 member-weeks from 752 members; 134,518 with a TI7 value. Autocorrelation at each lag, intervals from 500 bootstrap resamples of members.

| Lag | TI7 | TI7 corrected for weekly reliability (0.47) | ln(1 + events) |
|---|---|---|---|
| 1 week | 0.36 (0.34 to 0.38) | 0.76 | 0.63 (0.62 to 0.65) |
| 4 weeks | 0.27 (0.25 to 0.29) | 0.57 | 0.48 (0.47 to 0.50) |
| 13 weeks | 0.18 (0.17 to 0.20) | 0.39 | 0.31 (0.28 to 0.33) |
| 26 weeks | 0.14 (0.12 to 0.15) | 0.29 | 0.19 (0.17 to 0.22) |
| 52 weeks | 0.07 (0.06 to 0.08) | 0.15 | 0.08 (0.06 to 0.10) |
| 104 weeks | -0.05 (-0.06 to -0.03) | -0.10 | -0.07 (-0.09 to -0.05) |

Plain meaning: when a member is more provocative or more active than their party and their own average in one week, they are still somewhat so half a year later and barely so a year later. The negative values at two years are what subtracting each member's own mean produces once a deviation has run its course; they are not a reversal. So the state of a member has a memory of months.

What this can and cannot carry. It shows that the member's state is a state, with inertia of its own beyond the party's movement. It cannot show that experience changed anything, because slow circumstances particular to a member (a committee role, a district event, a staff change) produce the same pattern. The design said so in advance.

Source: `e6_persistence.json`.

### E7. Anger: two scores, one account

**The short version.** Anger is scored two ways, by the anger class of the general-purpose emotion model and by our purpose-trained classifier. The two agree, and both are left out of the index for the same reason.

| | General-purpose emotion model | Purpose-trained classifier |
|---|---|---|
| Ranking of the second coder's anger labels in the 150-post pilot (AUC) | 0.93 (0.86 to 0.97) | 0.87 (0.80 to 0.93) |
| Interval method | 2,000 bootstrap resamples of the 150 posts, percentile | same |
| Share of the 5,072,129 scored records marked angry | 29% (anger class) | 29% (score above 0.5) |
| Rank correlation with performative outrage | 0.66 | 0.79 |
| Party difference at member level (Hedges g, Republican minus Democratic) | 0.04 (-0.10 to 0.18) | 0.04 (-0.11 to 0.18) |
| Change at loss of party control, standardized (E3) | 1.08 | 1.27 |

They overlap heavily: 77 percent of the posts in the anger class score above 0.5 on the classifier, the two probabilities have a rank correlation of 0.70, and across members the two shares correlate at 0.97. Only ten of the 150 pilot posts were coded as angry.

Plain meaning: both scores find the same posts, both mark far more posts than coders call angry, and both track staged outrage. Neither isolates anger, so neither is in the index. There is no party difference in anger by either score.

**The correction behind this.** The general-purpose emotion model has four classes. Its outputs are in the order anger, joy, optimism, sadness, which is the order of the benchmark file its model card points to. Its configuration file lists them as joy, optimism, anger, sadness. The scoring code looked "anger" up by name in the configuration file and so read the third output, optimism. Twelve test sentences of unmistakable emotion all land on the benchmark-file position (`e9_emotion_labels.json`). The other general-purpose models were checked and took the right outputs; four of them are in the index, which is unaffected.

What was done about it (2026-11-15):

- The emotion model was run again on the whole corpus with all four outputs stored (`scripts/v7/emotion4_score.py`, which tests the class order on known sentences before it scores anything). The earlier stored column equals the new optimism output on all 5,072,129 records.
- The stored score tables on hpcf now hold the anger class under the anger name; the earlier files are kept beside them.
- The code is fixed in one place and tested (`xbox/config.py`, `tests/test_emotion_class_order.py`), and the Hugging Face model card, package copy, dataset card and the labeled 1,000-post file are corrected.
- The pilot was recomputed from the four outputs already stored for its 150 posts. All pilot intervals now come from one documented bootstrap (2,000 resamples of the 150 posts, percentile): 0.86 to 0.97 for the emotion model's anger score, 0.80 to 0.93 for the anger classifier, 0.88 to 0.97 for the performative-outrage classifier and 0.67 to 0.83 for the advocacy classifier.
- Both archives are corrected from Zenodo version 2026.11.15 on. The current version is 2026.12.01: software 10.5281/zenodo.24725283, derived results 10.5281/zenodo.24725286.

What the earlier statements were about: the "anger score" that ranked coders' anger labels inversely (AUC 0.13), that was mostly advocacy (63 of 96 posts) and that was higher among Democrats (g = -0.69) was the optimism score. Those numbers are correct as statements about optimism and are not used in the proposed wording.

Source: `analysis/runs/emotion4/anger_stats.json` (corpus), `pilot_emotion_corrected.json` (pilot), `full.json` and `apply_log.json` (run records); `e3_placebo_outcomes.json` (E3 rerun; the first run is kept as `e3_placebo_outcomes.before_emotion_order_fix.json`). Diagnostics that found the error: `e8_anger_scores.json`, `e9_emotion_labels.json`.

## 5. What the checks mean for the mapping of the theory

Stated with the supported results first, as the paper does.

**The environment moves the state, and the check on specificity strengthens this.** The content shift at changes in party control is 4.3 times the largest shift in arbitrary text features and runs through the purpose-trained scores. The dating check adds that the shift is tied to holding office under the new conditions, not to learning the election result. The closest published regularity is between parties: governing parties have 38 percent lower odds of severe incivility than opposition parties across 26 democracies (Törnberg and Chueri 2025), a comparison its authors call correlational. Our result follows the same members across the change, which that literature lacks.

**The two coordinates answer to different conditions.** Earlier tests: the election governs volume and leaves content alone. E4, descriptively: content shifts at the seating and, where volume shifts between the groups, it does so at the election. The theory's vocabulary of a state with several coordinates under separately dated constraints is what organizes this.

**A member has a stable level and a state with memory.** Levels correlate at about 0.6 across campaigns (E2), and own deviations last for months (E6).

**The response to a recurring constraint does not carry over.** Neither the outcome of the previous election (E1) nor the member's own previous response (E2) predicts the next response, with responses measured at reliability 0.59 and 0.78. For content the bound is a tenth of the party-control effect. This is the precise form of the null on experiential recursion at the scale of elections. It is a statement about responses to dated events one to three times per member; it is not a statement that nothing about a member persists.

**Open.** For volume the bound on the previous election's effect is loose (42 percent of the election effect). At the scale of days, where the literature finds reinforcement (Brady et al. 2021; Lindström et al. 2021), the corpus has no feedback data, and the single-account test neither finds learning nor excludes it for volume. A step specific to the losing party at the two House changes is not resolved.

**Caveat, unchanged.** A fixed response to incentives also predicts that content follows party control and that volume follows the campaign. E4 narrows it in one respect: the response is to conditions in force, not to conditions foreseen.

## 6. Places in the manuscript these results touch

For the author to decide; listed so nothing is missed. Paragraph labels are those of the v48 build.

| Place | Current statement | What RVT-E adds or qualifies |
|---|---|---|
| Section 4.4, second set of tests, third result | Responses to successive elections correlated at only 0.07 and 0.08 | Can now say a single response is measured with reliability 0.59 and 0.78, and levels correlate at 0.62 and 0.63. The weak correlation is not measurement error. |
| Same paragraph | Change in response unrelated to previous margin (p = 0.43, p = 0.84) | Bounds: for TI7, effects above 0.0067 per SD of margin are excluded (a tenth of 0.065). For volume the bound is loose. |
| Section 4.4, first set of tests | Earlier time out of power made no detectable difference | Both pooled estimates are inside the margin of 0.03 fixed in advance. Party-specific veterans estimates are not, and sit inside the placebo spread. |
| Section 4.4 summary, Discussion, Conclusions, Table 4 | Change "arrived as a step in TI7 for the party losing power" at each change | Holds for the losing party's own series, at the seating and not at the election. Relative to the gaining party, the step is clear for 2021 only; at the House changes both parties stepped on the day a Congress opened. Wording may need "at the seating" and a qualifier for the House changes. |
| Second set of tests, first result | TI7 contrast 0.065 against 0.014 one year before | 0.065 is 4.3 times the largest contrast of arbitrary features; 0.014 equals what arbitrary features show a year before. The clustered SE of 0.003 understates the uncertainty of a between-party contrast. |
| Section on scores and party differences | Purpose-trained scores show what general-purpose toxicity scores miss | Same pattern in the response to losing power: toxicity 0.31, hate 0.41, against 1.0 to 1.3 for the purpose-trained scores. |
| Summary sentence on nulls | "not supported at the precision available" | The precision can now be stated, per coordinate. |

### Proposed wording for the anger passages

Each passage below is complete and ready to paste. Slot numbers are those of the v48 build. Every number is registered against `analysis/runs/emotion4/anger_stats.json` or `pilot_emotion_corrected.json`. The same text is held in `editorial_v49/delivery/v49_edits.py` and the built Word files.

**Section 1, paragraph on what is scored outside the index [16].** Replaces the whole paragraph.

> One kind of communication is deliberately scored outside the index. Policy advocacy is the substantive communication of policy positions or legislative action. It needs separate treatment because it can look like provocation. A post about healthcare access or climate legislation can use urgent, negative words without attacking anyone. If one party discusses such policy problems more often, a measure that counted that urgency would report the party as more provocative when it is only discussing different subjects. We therefore score policy advocacy with its own classifier and report it beside the index. Anger is scored outside the index as well, by the TweetNLP emotion model [12] and by a purpose-trained classifier, and Section 3.2 gives the reason. In a human-coding pilot, two coders labeled 150 posts for three constructs: anger, policy advocacy, and performative outrage, which is staged rather than felt anger. We then compared their labels with the classifier scores. The pilot covers these three constructs only, and Section 5.2 sets out what it leaves unvalidated.

**Section 3.2, purpose-trained classifiers [45].** One sentence changes: "Two, policy advocacy and genuine anger, are scored beside the index and are not part of it."

> The eight purpose-trained classifiers were built for political communication using SetFit, a method for learning text classifiers from labeled examples [35]. Each classifier turns a post into a numerical representation with a sentence-embedding model (all-mpnet-base-v2, fine-tuned on the labeled examples) and then applies a logistic regression to that representation. The classifiers are publicly available [36]. Table 1 defines each construct and its role. Three of them, ragebait, tribal signaling, and performative outrage, enter the index. Two, policy advocacy and genuine anger, are scored beside the index and are not part of it. Genuine anger denotes text coded as angry, as opposed to staged indignation. It is a property of the text and is not direct evidence of felt emotion. The remaining three, epistemic manipulation, engagement baiting, and agency language, are released with the others and are not analyzed here. The conceptual literature cited in Table 1 motivates the definitions; it is not independent validation of the classifiers.

**Section 3.2, pilot design [48].** The second sentence changes (the four strata).

> The human-coding pilot tested genuine anger, policy advocacy, and performative outrage in 150 posts. The posts were drawn from four strata defined by classifier scores: 60 posts from the optimism class of the general-purpose emotion model, 30 posts with high advocacy scores from its other classes, 30 posts with low advocacy scores, and 30 random posts, balanced by party within each stratum. Such a sample does not represent the corpus. The first coder inspected a sheet prefilled with model scores and affirmed every judgment; the second coder independently completed a blank sheet. This was not a two-blind-coder design, no adjudication is documented, and it could not be confirmed that no pilot post had been used in training. Krippendorff's alpha, which measures agreement beyond chance [44], was 0.832, 0.800, and 0.811 for the three constructs, respectively. All three are at or above 0.80, the level conventionally required for reliable coding [44], and should be read with the design limits just described.

**Section 3.2, pilot results for performative outrage and advocacy [49].** The advocacy interval and the sentence on how intervals were computed change.

> Against the second coder's labels, the performative-outrage classifier achieved AUC 0.93 (95 percent bootstrap confidence interval, CI, 0.88 to 0.97), and the policy-advocacy classifier 0.75 (0.67 to 0.83). Bootstrap intervals use resampling to estimate uncertainty; the pilot intervals are percentile intervals from 2,000 resamples of the 150 posts. These are diagnostic pilot estimates, not population performance estimates (Supplement S4; Table S3).

**Section 3.2, anger [50].** Replaces the whole paragraph.

> Anger was scored in two ways, and both scores were left out of the index. The general-purpose emotion model assigns each post one of four emotions: anger, joy, optimism, or sadness [12]. The purpose-trained classifier scores genuine anger. In the pilot both scores ranked the second coder's anger labels well (AUC 0.93, bootstrap 95 percent CI 0.86 to 0.97, for the emotion model; AUC 0.87, CI 0.80 to 0.93, for the purpose-trained classifier): when the coder labeled a post as angry, both models tended to agree. That agreement rested on only ten anger-positive posts out of 150, too few to establish how well either score is calibrated in the wider corpus. Across the 5,072,129 scored records of the corpus, each score marked 29 percent of posts as angry: the emotion model assigned that share to its anger class, and the purpose-trained classifier gave that share a score above 0.5. Nearly a third of congressional posts is far more anger than the pilot's small base of genuinely angry posts would suggest. Both scores also moved closely with performative outrage (post-level Spearman rho = 0.66 and 0.79, where rho measures agreement between two rankings), meaning much of what the models flagged as anger overlapped with staged indignation rather than felt emotion. A score that marks nearly a third of congressional posts as angry, and that tracks performative outrage this closely, does not isolate anger. We therefore excluded both anger scores from the index.

**Section 5, discussion paragraph on the anger scores [143].** Replaces the whole paragraph. First, third and last sentences keep their May wording where it still holds.

> The anger scores illustrate a broader risk. Off-the-shelf natural language processing models trained on general social media data may not measure what their labels suggest when applied to political speech. The four-class emotion taxonomy (anger, joy, optimism, sadness) has no category for serious policy communication, so a post about healthcare access or climate legislation must take one of those four labels. Here, the general-purpose anger score and the purpose-trained one moved together and ranked coded anger well, yet few independently coded posts were genuinely angry, each score marked nearly a third of congressional posts, and both overlapped strongly with performative outrage. Both models, in other words, agreed on what to call anger but labeled far more posts as angry than human coders did, and much of what they flagged was staged indignation. We therefore omitted both anger scores rather than treat either as a validated measure of anger; this does not establish that the retained components are insensitive to advocacy. We recommend that researchers using off-the-shelf sentiment or emotion models on political text validate against domain-specific ground truth before reporting results.

**Section 4.1, paragraph after [76].** Replaces the paragraph on the emotion model's party difference.

> The two anger scores, which are outside the index, showed no party difference at member level: g = 0.04 for the anger rate of the general-purpose emotion model and g = 0.04 for the purpose-trained classifier. Republicans and Democrats used anger-flagged language at essentially the same rate. Supplement S4 gives both contrasts and the overlap of the two scores with performative outrage.

**Supplement S4, first paragraph.** One phrase changes, the list of strata:

> 60 from the optimism class of the off-the-shelf emotion model, 30 with high advocacy scores from its other classes, 30 with low advocacy scores, and 30 random posts

**Supplement S4, results paragraph.** Replaces the paragraph that begins "The off-the-shelf anger probability ranked".

> Both anger scores ranked the separate coder's anger labels well on this sample. The off-the-shelf anger probability had AUC 0.93 (95 percent CI 0.86 to 0.97). Of 32 posts assigned anger by the off-the-shelf model, 9 were labeled genuine anger, 23 advocacy, and 12 performative outrage by that coder. The purpose-trained anger classifier had AUC 0.87 (CI 0.80 to 0.93) against the same labels and AUC 0.87 for performative outrage. Across the 5,072,129 scored records of the corpus, the off-the-shelf model assigned 29 percent of posts to anger and the purpose-trained classifier gave 29 percent of posts a score above 0.5; of the posts assigned anger, 77 percent had a classifier score above 0.5. The two probability scores had a post-level Spearman rank correlation of rho = 0.70 with each other, and of rho = 0.66 and 0.79 with performative outrage (0.66 and 0.80 among non-repost posts). The 10 anger-positive pilot posts and nonrandom sampling do not establish population prevalence or calibration. The AUC intervals are percentile intervals from 2,000 bootstrap resamples of the 150 posts. Both anger measures remain excluded from TI7 pending a larger independent human validation.

**Supplement S4, party paragraph.** Replaces the paragraph that begins "The off-the-shelf anger score is higher for Democrats".

> The two anger scores do not differ by party at member level. For the share of a member's posts that the off-the-shelf model assigns to anger, g = 0.04 (95 percent CI -0.10 to 0.18); for the share that the purpose-trained classifier scores above 0.5, g = 0.04 (CI -0.11 to 0.18). Across members the two shares correlate at r = 0.97. Hedges g is the Republican-minus-Democratic mean difference divided by pooled within-party spread, with a small-sample correction; negative values indicate higher Democratic scores.

**Table S3, first row** (Off-the-shelf P(anger) against coded genuine anger, advocacy, performative outrage): 0.93, 0.63, 0.83 (was 0.13, 0.56, 0.30).

## 7. Deviations from the design and things decided along the way

1. E4: the same structure moved by exactly one year was added and written into the script header before any E4 estimate was seen.
2. E5: two construction rules added before estimation (trailing median needs 20 posts; trailing means need 3 days with posts).
3. E6: the design said to report the first lag whose interval includes zero. None of the listed lags does; the sign changes between 52 and 104 weeks, and that is what is reported. Party-week and member means are not recomputed inside the bootstrap.
4. E1: party-specific veterans estimates and their placebos are reported although the design listed only the pooled estimate.
5. The pooled figures for single-group series in E4, the floors and multiples in E3 and the per-doubling figures in E5 (`rvt_e_07_derived.py`) were computed after the results were seen. They are arithmetic on stored estimates.
6. E7 was not in the design. It was run after the E3 table showed the two anger scores moving in opposite directions. E3 and the derived figures were then run again on the corrected tables with an added optimism row (`rvt_e_03_placebo.py` now lists it); every other number in E3 is identical in the two runs.
7. A line-ending cleanup command on hpcf removed the final "r" from one docstring line of `rvt_e_04_dating.py` before it ran ("year" became "yea"). No code was changed; all other files that ran were byte-identical to the pushed versions (checksums compared), and the file has been restored.
8. The E1 margins for the corpus tests were fixed after approximate intervals had been worked out by hand from the published rounded values. The design discloses this; the margins follow the rule of the first design.

## 8. Limits

- E3 uses four arbitrary features. A different set would give a somewhat different floor. The floor at placebo dates (0.27) is already the largest of eight feature-date combinations.
- E4 has three changes and 50 placebo dates each, so the smallest possible placebo p is 0.02 and the Fisher combination has little room. The placebo-based standard errors in the table are computed from the spread of placebo steps and assume the three changes are independent.
- E2 treats odd and even days as parallel halves. Slow movement within a period that is shared by both halves counts toward reliability, which is the intended meaning here (the response of that cycle).
- E5 uses engagement counts as collected, long after posting, and one account.
- E6 cannot separate dependence of the state on its own past from slow member-specific circumstances.

## 9. New citations

Checked against the source in the literature search of 2026-11-12 (three independent checks each, details in `C:\x_box\.planning\2026-11-12-rvt-data-mapping\literature_findings.md`):

1. Törnberg P, Chueri J. Elite political incivility is rising across democracies. arXiv:2503.22411, version 2 (2025). Preprint; outcome scored by a language-model classifier. Used for: governing parties have 38 percent lower odds of severe incivility (odds ratio 0.62, 95% interval 0.53 to 0.71), 26 democracies, between-party and correlational.
2. Skaperdas S, Grofman B. Modeling negative campaigning. American Political Science Review. 1995;89(1):49-61. Only the abstract was read. Used for: the trailing candidate goes more negative. It is about standing in a race, not about governing against opposition.
3. Brady WJ, McLoughlin K, Doan TN, Crockett MJ. How social learning amplifies moral outrage expression in online social networks. Science Advances. 2021;7(33):eabe5641. Used for: feedback predicts next-day outrage, 2 to 3 percent per doubling; users in more extreme networks are less sensitive to feedback.
4. Lindström B, Bellander M, Schultner DT, Chang A, Tobler PN, Amodio DM. A computational reward learning account of social media engagement. Nature Communications. 2021;12:1311. Abstract only. Used for: posting rate modeled as reward learning; no political content.
5. Burton JW, Cruz N, Hahn U. Reconsidering evidence of moral contagion in online social networks. Nature Human Behaviour. 2021;5:1629-1635. Used for: an arbitrary predictor fits as well as the substantive one. Disputed by a 2025 replication that was not checked.
6. Granovetter M. Threshold models of collective behavior. American Journal of Sociology. 1978;83(6):1420-1443. Used for: individual dispositions cannot be inferred from aggregate outcomes.
7. Michard Q, Bouchaud JP. Theory of collective opinion shifts: from smooth trends to abrupt swings. European Physical Journal B. 2005;47:151-159. doi:10.1140/epjb/e2005-00307-0.
8. Bouchaud JP. Crises and collective socio-economic phenomena: simple models and challenges. Journal of Statistical Physics. 2013;151:567-606. Items 7 and 8 used for: abrupt collective change under a smooth driver needs imitation stronger than heterogeneity; a step at an abrupt event is not evidence for it.
9. Boettiger C, Hastings A. Early warning signals and the prosecutor's fallacy. Proceedings of the Royal Society B. 2012;279(1748):4734-4739. doi:10.1098/rspb.2012.2085. Used for: selecting cases that already changed inflates false positives, so a null on early-warning indicators is not an artifact of selection.

Method references. First written from memory, then checked on 2026-11-12 by web search against publisher, PubMed Central, NBER or repository records. Bibliographic details (authors, title, journal, volume, pages, DOI) were confirmed for each; none needed correction. The full texts were not re-read, so the "used for" lines rest on what these papers are standardly cited for.

10. Schuirmann DJ. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. Journal of Pharmacokinetics and Biopharmaceutics. 1987;15(6):657-680. doi:10.1007/BF01068419. Used for: the two one-sided tests behind the "bounded" verdicts in E1.
11. Lakens D. Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science. 2017;8(4):355-362. doi:10.1177/1948550617697177. Used for: the same procedure in a social-science setting, and setting the margin from a smallest effect of interest.
12. Spearman C. The proof and measurement of association between two things. American Journal of Psychology. 1904;15(1):72-101. Used for: the correction for attenuation in E2 and E6.
13. Spearman C. Correlation calculated from faulty data. British Journal of Psychology. 1910;3(3):271-295.
14. Brown W. Some experimental results in the correlation of mental abilities. British Journal of Psychology. 1910;3(3):296-322. doi:10.1111/j.2044-8295.1910.tb00207.x. Items 13 and 14 used for: the Spearman-Brown formula that takes a split-half correlation to full-length reliability. The first and last page of item 14 match every record found but were not read off the publisher's page.
15. Cronbach LJ, Furby L. How we should measure "change": or should we? Psychological Bulletin. 1970;74(1):68-80. Used for: change scores are less reliable than the levels they are built from.
16. Lipsitch M, Tchetgen Tchetgen E, Cohen T. Negative controls: a tool for detecting confounding and bias in observational studies. Epidemiology. 2010;21(3):383-388. doi:10.1097/EDE.0b013e3181d61eeb. Used for: the logic of a placebo outcome in E3.
17. Heckman JJ. Heterogeneity and state dependence. In: Rosen S, editor. Studies in Labor Markets. Chicago: University of Chicago Press; 1981. p. 91-140. Used for: persistence can come from true dependence on the past or from lasting differences between units (E6).
18. Bertrand M, Duflo E, Mullainathan S. How much should we trust differences-in-differences estimates? Quarterly Journal of Economics. 2004;119(1):249-275. doi:10.1162/003355304772839588. Used for: conventional standard errors reject far too often when the treatment varies at the level of a few groups; their placebo laws were significant at the 5 percent level up to 45 percent of the time, the same kind of result as the four in eight in E3.

## 10. Reproducing

On hpcf, from `~/x_box/pipeline/scripts/v7`: `bash rvt_e_run.sh 01 02 03 04 05 06 07`. Scripts 08 and 09 are the diagnostics that found the class-order error; they ran on the tables as they stood on 2026-11-12 and are not meant to be rerun. The corrected emotion scores come from `emotion4_score.py`, `emotion4_apply.py` and `emotion_anger_stats.py`. Logs and results land in `~/x_box/pipeline/output/v7/rvt_e/`. E3 reads the text of the corpus and caches member-day features there (about 100 MB); the cache and the per-member CSV files stay on hpcf.

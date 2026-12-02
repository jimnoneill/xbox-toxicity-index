# Data provenance and the X Developer Agreement

This file records where each dataset came from, what is shared, and how the case-study archives were checked against X. It holds no post text, post IDs or account lists.

## Sources

| Dataset | Source | Collected through the X API |
|---|---|---|
| Congressional corpus, 21 June 2017 to 11 July 2023 | congresstweets public archive (github.com/alexlitel/congresstweets) | No |
| 2009 to 2022 panel | Kistner et al., Harvard Dataverse doi:10.7910/DVN/19MIBB | No |
| Classifier training posts from 13 senators, 2021 | Hugging Face dataset m-newhauser/senator-tweets | No |
| Classifier training posts from Donald Trump, 2010 to 2017 | Trump Twitter Archive | No |
| Case study, personal account, 24 July 2022 to 24 February 2026 | X API full-archive search, run through the X developer console in late February 2026 | Yes |
| Case study, personal account, 25 February to 6 October 2026, and 97 earlier posts missing from the first collection | X API full-archive search, 8 October 2026 | Yes |
| Case study, official account, 25 July 2022 to 7 October 2026 | X API, 9 October 2026 | Yes |
| Hourly post counts for 36 office accounts, July 2023 to October 2026 | X API counts endpoint (scripts/v7/counts_collect.py), 9 to 10 October 2026; collection stopped when the account's API credits ran out | Yes, counts only |

## What is shared

- GitHub (this repository): code only.
- Zenodo: aggregate numerical results and annotation metadata, with no post text, post IDs or account handles.
- Hugging Face dataset jimnoneill/xbox-political-compulsion-dataset (private): classifier training labels with post IDs and no post text. The text and engagement counts were removed on 1 December 2026 and the repository history was reset, so earlier versions with text cannot be retrieved. The scripts are in tools/hf_dataset.
- The case-study archives, the raw API responses and the hourly counts are not shared.

## Check against X on 30 November 2026

All 61,167 case-study post IDs (57,589 from the personal account and 3,578 from the official account) were checked two ways, neither of which uses API read credits.

1. X's batch compliance endpoint (scripts/v7/compliance_01_x_batch_check.py) returns an event for every submitted post that needs action: deleted posts, and older versions of posts that were edited after publication.
2. X's public embed endpoint (scripts/v7/compliance_02_oembed_check.py) was asked for every post. A post that returns 200 is publicly available; 403 or 404 means it is not.

| Account | Checked | Not available (403 or 404) | Of those, reported deleted by the compliance endpoint | Older versions of edited posts | Kept |
|---|---|---|---|---|---|
| Personal | 57,589 | 65 | 21 | 846 | 56,678 |
| Official | 3,578 | 2 | 1 | 24 | 3,552 |

Every post the compliance endpoint reported as deleted was also unavailable through the embed endpoint, and every older version of an edited post was still available. Most unavailable posts were reposts. The cleaned archives (scripts/v7/compliance_04_build_lee_v3.py) drop every unavailable post and every older version of an edited post. The newest version of an edited post stays, so an edited post is counted once.

The check also explains a difference noted when the archive was compared with X's own monthly counts. In November 2024 and March 2025 the archive held 4.4 and 2.5 percent more posts than X's counts endpoint reported. Every post from November 2024 and all but one from March 2025 still load on X, so the difference is not deleted posts. X's monthly counts include both versions of an edited post (scripts/v7/compliance_03_edited_versions.py: removing older versions turns 2 months that differ by more than 1 percent into 29), so edits do not explain it either. The difference lies in X's counts.

## Stored copies

On 1 December 2026 the removed posts were deleted from every stored copy on the analysis machines: the archives, the raw API responses, the post-level score tables, and the spreadsheet of the first collection (scripts/v7/compliance_05_scan_stored_copies.py finds them; compliance_06_purge_stored_copies.py removes them). Posts that are also in the public congresstweets archive stay in the congressional corpus, which was not collected through the X API. Human annotation records keep every row, because the only removed posts they quote are older versions of edited posts, which X still shows. The classifier cards on Hugging Face no longer quote training posts as examples (tools/hf_model/strip_head_cards.py checks every card against every training post), and the model repository was deleted and created again so that the earlier revisions of those cards no longer exist (tools/hf_model/recreate_repo.py). Earlier Zenodo versions, which linked to those revisions, were deleted; version 2026.12.01 is the only one.

## Case-study analyses after the check

Every analysis behind a case-study number was rerun on the cleaned archives (analysis/runs/lee_check_20261130). The rerun first reproduced the values computed on the archives as collected, so each number is traced to its source. The changes are small, and the manuscript reports the values from the cleaned archives.

## Reproducing the check

On the analysis server, with the X bearer token in ~/x_box/.secrets/x_api.json:

```
python scripts/v7/compliance_01_x_batch_check.py          # submit; rerun with --resume to collect a submitted job
python scripts/v7/compliance_02_oembed_check.py           # resumable; writes oembed_results.csv
python scripts/v7/compliance_03_edited_versions.py
python scripts/v7/compliance_04_build_lee_v3.py
```

Outputs are written to ~/x_box/pipeline/data/rehydration_20261130, which is not shared because its lists hold post IDs.

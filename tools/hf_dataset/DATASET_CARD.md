---
license: cc-by-nc-4.0
tags:
- political-communication
- political-tweets
- text-classification
- congress
size_categories:
- 1K<n<10K
---

# Classifier training labels for the Toxicity Index

Data accompanying O'Neill, Cabanillas, Kepner, Goggin, and Brooks (2026), *The Toxicity Index: measuring political provocation in the United States Congress* (manuscript in preparation), and the classifiers at huggingface.co/jimnoneill/xbox-compulsion-classifier.

This dataset holds labels and post IDs. It does not hold the text of any post. X's Developer Agreement allows posts to be shared as post IDs, so researchers who need the text can retrieve it from X with the IDs under their own developer agreement. Posts deleted since collection will not be returned.

## Classifier training labels

Labels were produced in two steps: a language model assigned initial scores from 0 to 1 using written definitions with examples from both parties, and one author then reviewed every score and corrected it where needed. These reviewed soft labels trained the released classifiers.

| File | Contents |
|---|---|
| `labels_diverse_v2.parquet` | 2,149 posts from 14 accounts (7 Democratic, counting Senator Sanders, and 7 Republican): 1,949 posts from 13 senators, 20 January to 30 December 2021 (from the Hugging Face dataset m-newhauser/senator-tweets), and 200 Donald Trump posts, 2010 to 2017 (from the Trump Twitter Archive). Columns: `tweet_id`, `source_collection`, `senator_name`, `party`, and scores for tribal signaling, agency language, engagement baiting and performative outrage. Post IDs were recovered by exact text match to the source collection for 2,144 of the 2,149 posts |
| `labels_mikelee_2k.parquet` | 1,971 posts from one senator's personal account, 25 July 2022 to 22 February 2026. Columns: `tweet_id` and scores for ragebait, engagement baiting, tribal signaling, performative outrage, epistemic manipulation and agency language |
| `labels_advocacy_anger_1k.parquet` | 1,000 posts from 562 congressional accounts in the congresstweets archive, 2017 to 2023. Columns: `tweet_id`, `screen_name`, `party`, `political_advocacy`, `genuine_anger`, and `cardiff_emotion`, the class assigned by the general-purpose emotion model (corrected on 15 November 2026, see below). Post IDs were recovered by matching the account and exact text to the archive for 803 of the 1,000 posts and are blank for the rest |

Label dimensions: ragebait (designed to provoke outrage), tribal signaling (us-versus-them framing), performative outrage (theatrical outrage aimed at an audience), epistemic manipulation (cherry-picking, straw-manning, false equivalence), engagement baiting (polls, calls to action, rhetorical bait), agency language (active versus passive or victim framing), policy advocacy (substantive policy communication), genuine anger (expressed anger).

Present and absent labels for training used these cutoffs on the reviewed scores, leaving intermediate posts out: 0.65 and 0.35 for ragebait and epistemic manipulation; 0.65 and 0.30 for tribal signaling, performative outrage, engagement baiting, agency language and policy advocacy; 0.40 and 0.10 for genuine anger.

## Annotation

| File | Contents |
|---|---|
| `annotation/thread_audit_labels_human_20261109.csv` | Audit of the rule that joins consecutive posts into thread events: 200 randomly sampled joined pairs from the every-third-day sample, with both X post ids and the author's review label of 9 November 2026 (181 continuation, 13 separate, 6 unsure). The public copy without ids is in the Zenodo data archive, doi:10.5281/zenodo.24725286 |

## Other files

| File | Contents |
|---|---|
| `senator_handles.parquet` | Handles of the 91 senators in the 119th Congress table, retrieved 21 March 2026 |
| `toxicity_index/` | Member-level tables from an earlier version of the index, which averaged eight binary labels. One of the eight was the optimism class of the general-purpose emotion model, at the time mislabeled anger (see the correction below); its columns are now named `flag_emotion_optimism_rate` and `emotion_optimism`, and the values are unchanged. These tables do not hold the paper's index. The paper's TI7 values are in the Zenodo data archive |

The post collections used to build the training pools are available from their original providers: the congresstweets archive (github.com/alexlitel/congresstweets), the Hugging Face dataset m-newhauser/senator-tweets, and the Trump Twitter Archive (github.com/bpb27/trump_tweet_data_archive). The posts from the senator's personal account were collected through the X API. No post text from any of these sources is included here.

## Change of 1 December 2026: post text removed

Earlier versions of this dataset included the text of the labeled posts and, for the personal-account posts, their engagement counts. Both were removed to comply with X's Developer Agreement, post IDs were added in their place, and the repository history was reset so that the earlier versions are no longer available. The personal-account post IDs were checked against X on 30 November 2026, and the one post no longer available was removed. The labels are unchanged.

## Correction of 15 November 2026: class order of the emotion model

The outputs of cardiffnlp/twitter-roberta-base-emotion are in the order anger, joy, optimism, sadness (the TweetEval mapping file). Earlier versions of this dataset named them in the order of the model's `config.json` (joy, optimism, anger, sadness). In `labels_advocacy_anger_1k.parquet` the column `cardiff_emotion` now holds the correct class: rows earlier labeled joy are anger, rows earlier labeled optimism are joy, and rows earlier labeled anger are optimism. Half of the 1,000 posts were sampled from the class now labeled optimism. The advocacy and genuine-anger labels, the other label files and the classifiers trained from them are unchanged.

## Related releases

- Classifiers: huggingface.co/jimnoneill/xbox-compulsion-classifier
- Analysis code: github.com/jimnoneill/xbox-toxicity-index
- Software archive: doi:10.5281/zenodo.24725283
- Derived results and annotation metadata: doi:10.5281/zenodo.24725286

## Use

Research on political communication at the population level. Nothing here supports inferences about the mental health of any individual.

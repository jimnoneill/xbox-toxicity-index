# Versioned research archives

The submission analysis extensions are archived with the original analysis source. The software is MIT licensed, including the added analysis extensions, as authorized by the copyright owner.

Software archive (always the current version): https://doi.org/10.5281/zenodo.23968305
Derived results and annotation metadata (always the current version): https://doi.org/10.5281/zenodo.23968307

The current version is 2026.12.01. Versions 2026.11.04 to 2026.11.15 were removed on 1 December 2026 (see the last section); their DOIs below now lead to removal notices.

Version 2026.11.04: software 10.5281/zenodo.23968306, derived results 10.5281/zenodo.23968308.

The data archive contains selected aggregate numerical results and numerical training/annotation labels, not the original post text or a complete retrainable corpus. The private source dataset remains private. Both archive READMEs and manifests state exclusions, provenance and reproducibility boundaries. Existing numerical analysis results were not recomputed for this release.

## Version 2026.11.09

Software archive: https://doi.org/10.5281/zenodo.24095873 (previous version 10.5281/zenodo.23968306)
Derived results and annotation metadata: https://doi.org/10.5281/zenodo.24095876 (previous version 10.5281/zenodo.23968308)

Added code: the Figure 5 refit on the corrected event-timing design with Figure S2 and Figure 8 rendering (analysis/runs/rq1_strict_v2_fig5), scripts that redraw Figures 5 and 7 from their stored results with the manuscript's terms (analysis/runs/fig_relabel_v30), and the builder of the thread-joining audit sheet (analysis/annotation/thread_audit).

Added data (Zenodo only): the 200-pair thread-joining audit with an author's review, a summary of training-post sources and date ranges, the 100 curated political events with public sources, aggregate volume and burst forecast scores, Figure 5 results and risk curves, case-study descriptors, and the Figure 7 inputs. Files of version 2026.11.04 are unchanged in both archives.

## Version 2026.11.10

Software archive: https://doi.org/10.5281/zenodo.24128150 (previous version 10.5281/zenodo.24095873)
Derived results and annotation metadata: https://doi.org/10.5281/zenodo.24128151 (previous version 10.5281/zenodo.24095876)

Added code: timing models for member post and event streams, with the shared-activity term, the calibrated goodness-of-fit test, the diagnostic of leftover dependence, the coupled-units analysis and Figure S1 (analysis/runs/pointprocess_full, see its README), and scripts that redraw Figures 2, 4, 6 and 7 and the external-panel figure from their stored results (analysis/runs/fig_relabel_v36, fig_relabel_v37, fig_relabel_v42).

Added data (Zenodo only): aggregate results of the timing models, the shared-activity term, the leftover-dependence diagnostic and the coupled-units analysis, and the values plotted in Figure 2, Figure 4, Figure S1 and the external-panel figure. Member-level tables are not released. Files of version 2026.11.09 are unchanged in both archives.

## Version 2026.11.11

Software archive: https://doi.org/10.5281/zenodo.24144555 (previous version 10.5281/zenodo.24128150)
Derived results and annotation metadata: https://doi.org/10.5281/zenodo.24144556 (previous version 10.5281/zenodo.24128151)

Added code and designs: the written designs of the tests of the viability framework (scripts/v7/rvt_a_DESIGN.md, rvt_b_DESIGN.md, rvt_c_DESIGN.md, rvt_d_DESIGN.md), the code of the second set of tests and of the release and width tests (scripts/v7/rvt_c_01_state.py, rvt_c_02_c5_deviation.py, rvt_d_01_release_width.py), the comparison of one timing rule with yearly rules (analysis/runs/pointprocess_full/run_drift.py), and the re-analysis of the stored test estimates (analysis/runs/pointprocess_full/wolfram/q4_rvt_scorecard.wl).

Added data (Zenodo only): aggregate results of the second set of tests and of the release and width tests, the timing-rule comparison, and an updated file of analytic check values. Member-level tables are not released. Other files of version 2026.11.10 are unchanged in both archives.

## Correction of 15 November 2026: class order of the general-purpose emotion model

What was wrong. The outputs of cardiffnlp/twitter-roberta-base-emotion are in the order of the TweetEval mapping file: anger, joy, optimism, sadness. The id2label table in that model's config.json lists joy, optimism, anger, sadness. The code looked the anger class up by name in the config, so the value it stored and analyzed as the emotion model's anger score was the optimism probability.

What is not affected. The Toxicity Index (TI7) and its seven components, which do not use the emotion model; the purpose-trained classifiers and their training labels; the timing analyses; the tests of the viability framework. The output positions of the other general-purpose models (sentiment, offensive language, irony, hate, toxicity) were checked and are correct.

What changed in this repository.

- xbox/config.py (CLASS_ORDER_OVERRIDES) and xbox/classifiers.py fix the class order in one place; scripts/v7/full_corpus_score.py, ti_classify_probs.py and t6_score_official.py take the anger class by position; scripts/classify_all_congress.py names the classes in the correct order. xbox/classifiers.py also accepts either spelling of the no-hate class.
- tests/test_emotion_class_order.py checks the order, including on sentences of known emotion when the model is available.
- scripts/v7/emotion4_score.py scores the emotion model again with all four outputs, emotion4_apply.py writes them into the stored score tables, and emotion_anger_stats.py analyzes the two anger scores (the emotion model's anger class and the purpose-trained genuine-anger classifier).
- scripts/v7/stats_anger.py is marked superseded. It examined an early draft claim about the class it took for anger.
- The fifth round of tests of the viability framework is added: scripts/v7/rvt_e_DESIGN.md (frozen before estimation), rvt_e_01 to rvt_e_07 and rvt_e_run.sh. Scripts rvt_e_08 and rvt_e_09 are the diagnostics that found the error.

What changed on Hugging Face. The model card no longer says that the emotion model's anger score ranks human-coded anger inversely or labels mostly advocacy; those statements described its optimism class. The xbox package copy is updated. In the dataset, the class column of labels_advocacy_anger_1k.parquet is renamed to the correct classes, and the columns of the earlier index tables that held the optimism flag are named accordingly.

Archived versions. The Zenodo versions up to 2026.11.11 hold the earlier code. Two files in the data archive carry the earlier naming: in annotation/classifier_vs_human.csv the measures "offshelf P(anger)" and "offshelf anger argmax" are the optimism probability and class, and "offshelf joy" is the anger probability; in output/v7/stats_full/numbers_stats_full.json the keys that begin anger_ots and the key p_emotion_anger describe the optimism class. Version 2026.11.15 below corrects both archives.

## Version 2026.11.15

Software archive: https://doi.org/10.5281/zenodo.24252944 (previous version 10.5281/zenodo.24144555)
Derived results and annotation metadata: https://doi.org/10.5281/zenodo.24252949 (previous version 10.5281/zenodo.24144556)

Corrected code: the class order of the general-purpose emotion model (see the correction above) in upstream/xbox/config.py, upstream/xbox/classifiers.py and the three corpus scorers; upstream/scripts/v7/stats_anger.py marked superseded; a test of the class order added.

Added code and designs: the rescoring of the corpus with all four emotion outputs and the analysis of the two anger scores (scripts/v7/emotion4_score.py, emotion4_apply.py, emotion_anger_stats.py), and the fifth round of tests of the viability framework (scripts/v7/rvt_e_DESIGN.md, rvt_e_01 to rvt_e_09, rvt_e_run.sh).

Corrected data (Zenodo only): annotation/classifier_vs_human.csv with the emotion model's measures renamed to what they are and all values unchanged. Added data (Zenodo only): the two anger scores on the full corpus, the 150-post pilot recomputed, the run record of the rescoring, and aggregate results of the fifth round of tests. Member-level tables are not released. Other files of version 2026.11.11 are unchanged in both archives.

## Check of the case-study archives against X, 30 November 2026

What was done. Every collected post of the two case-study accounts was checked against X with its batch compliance endpoint and its embed endpoint. The 67 posts no longer available and the 870 superseded versions of posts edited after publication were removed, and every case-study analysis was rerun on the cleaned archives. DATA_COMPLIANCE.md gives the details.

What changed in this repository. DATA_COMPLIANCE.md records the source of each dataset and the check; scripts/v7/compliance_01 to compliance_04 run the check and build the cleaned archives; analysis/runs/lee_check_20261130 reruns the case study; tools/hf_dataset holds the scripts and card of the Hugging Face dataset.

What changed on Hugging Face. The dataset jimnoneill/xbox-political-compulsion-dataset holds labels with post IDs and no post text. Its history was reset and the superseded files were deleted, so earlier versions with text cannot be retrieved. The dataset is private. The eight classifier cards of the model jimnoneill/xbox-compulsion-classifier no longer quote training posts as examples, which the classifier library had added automatically.

Archived versions. The Zenodo archives hold no post text or post IDs. Versions up to 2026.11.15 hold case-study results computed on the archives as collected; version 2026.12.01 below replaces them with the results of the cleaned archives.

## Version 2026.12.01

Software archive: https://doi.org/10.5281/zenodo.24725283 (previous version 10.5281/zenodo.24252944)
Derived results and annotation metadata: https://doi.org/10.5281/zenodo.24725286 (previous version 10.5281/zenodo.24252949)

Added code: DATA_COMPLIANCE.md, scripts/v7/compliance_01 to compliance_04, analysis/runs/lee_check_20261130 and tools/hf_dataset (see the check above).

Replaced data (Zenodo only): output/v7/t6/numbers_t6.json, with the case-study descriptors and completeness checks of the cleaned archives. Added data (Zenodo only): analysis/runs/lee_check_20261130, with the counts of the check by account and reason, every case-study number before and after the check, the case-study transfer of the event-content models on the cleaned archives, and monthly post counts of the personal account. Other files of version 2026.11.15 are unchanged in both archives.

## Removal of earlier versions and of the model's history, 1 December 2026

Zenodo. Versions 2026.11.04, 2026.11.09, 2026.11.10, 2026.11.11 and 2026.11.15 of both archives were deleted within Zenodo's 30-day window, so that only version 2026.12.01 is cited. Version 2026.12.01 contains every file of the earlier versions except those it corrects: the code and pilot table of the emotion class-order correction and the case-study descriptors computed before the check against X. The earlier versions also linked to revisions of the classifier repository whose cards quoted training posts. Their DOIs lead to Zenodo's removal notices. The README and MANIFEST inside version 2026.12.01 still name the previous version's DOI, which now leads to its removal notice.

Hugging Face. The history of the model repository jimnoneill/xbox-compulsion-classifier was first reset to a single commit, but the earlier revisions of the classifier cards, which quoted training posts, could still be opened by their commit hashes. The repository was therefore deleted and created again under the same name (revision 8e9075c), and the earlier revisions no longer exist. The new repository holds the eight classifiers, their cards and the model card. The classifiers are unchanged.

The cards were rebuilt with tools/hf_model/strip_head_cards.py, which replaces the generated card header with a fixed one and checks every card against every training post. The earlier cleanup had removed the label examples and the inference example but left widget examples in two of the eight cards (genuine anger and policy advocacy).

## Removal of code from an earlier version of the project, 1 December 2026

An earlier version of the project used a different model of posting rhythm, which the manuscript does not use. Its code is removed from this repository: the modules xbox/behavioral.py, changepoint.py, cli.py, __main__.py, compulsion_signatures.py, disorder_baseline.py, fusion.py and report.py, and the pre-v7 scripts that used them or drafted the earlier manuscript (scripts/all_remaining_v2.py, bayesian_compulsion_model.py, build_ground_truth.py, collect_data_v2.py, fast_final_sampled.py, full_enhanced_pipeline.py, full_pipeline_final.py, generate_figures.py, generate_manuscript_docx.py, generate_manuscript_final.py, generate_summary.py, generate_summary_v2.py, generate_summary_v3.py, house_and_crossdomain.py, manuscript_v3.py to manuscript_v6.py, rebuild_validation.py, search_papers.py, search_papers_v2.py, tz_correct_v2.py and update_hf_readme.py). The Hugging Face model repository no longer holds that code or its results. No module or script used by the manuscript imports the removed files. Version 2026.12.01 of the software archive still contains the earlier modules under upstream/xbox.

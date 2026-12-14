---
description: Use when building or checking a classifier on tabular data whose new rows arrive in batches, such as which clients to call next month, and the score must hold on rows the model has not seen. It teaches baselines and paired bootstrap intervals, validation by month with ROC AUC scored within each month, leak checks, encoding mixed columns, logistic regression against boosting (scikit-learn, LightGBM, XGBoost, CatBoost), tuning scored on months the search never saw, calibration and call budgets, permutation importance and SHAP without causes, and a licence check before a tabular foundation model. It teaches how to find out which model wins on your table, not which one will.
---

## Set baselines and a paired comparison before any model

**Use when** a model is about to be fitted.

1. Name the outcome, the rows scored and the time each feature becomes known. [Frame the prediction](#frame-the-prediction)
2. Score three cheap rules on the same calls before any model: the constant base rate, a one-column rule that gives each level of one column its training rate, and a small logistic regression. Expect a cheap rule to be hard to beat. [Start from baselines](#start-from-baselines) [the example](examples/baselines-scoreboard.py)
3. Count the confusion matrix by hand at a threshold and print how many calls it makes. Above every probability a threshold makes no calls, so precision is undefined there; a library's 0.0 is its `zero_division` setting, not a precision of zero. [Count outcomes by hand](#count-outcomes-by-hand) [the example](examples/confusion-by-hand.py)
4. Report ROC AUC and average precision beside the constant score for the ranking, and log loss and the Brier score for the probabilities. Check each hand count against the library's function before you trust either. [Rank with ROC AUC](#rank-with-roc-auc) [Average precision, log loss and the Brier score](#precision-log-loss-brier) [the example](examples/auc-by-hand.py) [the example](examples/loss-by-hand.py)
5. If the team can make a fixed number of calls, cut the ranking there and count the calls tied at the cut. [Subscriptions per budget](#subscriptions-per-budget) [the example](examples/budget-curve.py)
6. Give each score a bootstrap interval, with its number of calls, and compare two models on the same calls with a paired difference. Call the difference established only when its interval excludes zero. [A score with an interval](#a-score-with-an-interval) [the example](examples/score-with-interval.py) [Compare on the same calls](#compare-on-the-same-calls) [the example](examples/paired-against-baseline.py)

**Check:** every score sits beside the constant score and base rate; every comparison states its paired interval.

**Pitfalls:** a high score printed without its floor; a threshold used before its probabilities are checked; a tie at the budget's cut credited in full.

## Validate by month, and score the ranking within each month

**Use when** new rows arrive in batches and the model is judged on the next batch.

1. Count the rows in each month. A column with one value per month identifies the month, and a shuffled split lets the model learn months, not patterns. [Each month leaves its own fingerprint](#why-months-leak) [the example](examples/month-fingerprint.py)
2. Write the folds out by hand, printing each one's training and validation months. [Write the folds out by hand](#write-the-splits-by-hand) [the example](examples/splits-by-hand.py)
3. Validate each month on the months before it. [Validate each month on the months before it](#forward-folds-by-month)
4. Score the ranking inside each batch, average the batches weighted by rows, and report the fold count, spread and an interval. [Read each fold with its own interval](#folds-and-spread) [the example](examples/fold-spread.py)
5. Compare the split schemes on the same calls, to see how far shuffled folds flatter the score. [Score four ways of splitting the same calls](#four-schemes-on-development) [the example](examples/four-ways-to-split.py)
6. Choose the model on the folds, then score the later calls once, after the choice. [Choose on the folds, then score the later calls once](#choose-on-folds-score-once) [the example](examples/schemes-against-later-months.py)

**Check:** the score is within-month on forward folds, with spread and interval; the later batch was scored once.

**Pitfalls:** random folds score higher because months leak into each other. Choose a split scheme by what each fold's model may know, never by the score nearest the later one; intervals treat calls as independent, though a month's calls share economic columns.

## Check for leaks before a score is reported

**Use when** a column's score rises well above the honest columns'.

1. For every column, write down when its value is known. A column written during or after the call is a leak, however good its score. [Ask when each column is known](#ask-when-each-column-is-known) [the example](examples/duration-leak.py)
2. Score each column alone on the forward folds, within each month, and print each score raw and turned round (the larger of the score and one minus it). Flag the columns whose turned-round score stands well above the honest columns', and write the bar down as judgement: this book's bar, {{out:one-column-models:flag at}}, was placed with its own planted columns in view and is not a standard. A flag is a question about the column's timing, not a verdict. [Score one column at a time](#one-column-at-a-time) [the example](examples/one-column-models.py)
3. Train a classifier to tell the later rows from the development rows. A high score shows the periods differ, and its strongest columns say where. Answer each flagged column with when its value is written: keep a column known at prediction time, and drop one written after it, whatever the flag says. [Train a classifier to tell the later calls apart](#train-rows-against-later-rows) [the example](examples/tell-train-from-later.py)
4. Before splitting, count duplicates on the model columns plus the label, and check whether they are one record twice or different records sharing coarse values. [Count duplicate rows across folds](#duplicate-rows-across-folds) [the example](examples/duplicates-across-folds.py)
5. Put every step that learns from data, such as imputers, scalers and encoders, in a pipeline fitted on each split's training rows. [Fit on training rows only](#fit-on-training-rows-only) [the example](examples/fit-before-split.py)
6. Run both checks on every candidate column. Add each flagged column to the honest columns and read the paired gap in the forward score; a column written after the outcome is still a leak when the gap is not established, so its timing decides. [Run both checks on every candidate](#checks-on-all-candidates) [the example](examples/find-the-planted-leak.py)

**Check:** each column has a written answer to "when is this known"; both checks ran on every candidate.

**Pitfalls:** read a high score column by column, starting with the last written; the checks miss some leaks, so the written answers decide.

## Prepare mixed columns and choose a penalty on the forward folds

**Use when** the table mixes numbers, categories and unknown codes, and a linear model will be read.

1. Look at each column's type, its unknown codes and its sentinel values, and print the counts. [A first look at the table](#a-first-look-at-the-table) [the example](examples/table-report-summary.py) [Unknown and the sentinel](#unknown-and-the-sentinel) [the example](examples/unknown-counts.py)
2. For each unknown code and sentinel, score the codings on the same forward folds with a paired difference, per model: an unknown as its own level or as missing, a sentinel as a number or as missing with an indicator. Record the choice; the file's codes are answers, not gaps. [Unknown as a value or a gap](#unknown-as-value-or-gap) [the example](examples/unknown-as-category-or-missing.py) [Sentinel as missing with an indicator](#sentinel-as-missing-with-indicator) [the example](examples/sentinel-as-missing.py)
3. Give each model encodings it can read: one-hot or ordinal codes for the linear model, native categories or ordinal codes for boosting. Score each pair on the same forward folds with a paired difference. Keep one-hot codes for the readable model, so each level has its own weight; an ordinal code's one weight assumes an order the levels may lack. [Encodings for each model](#encodings-for-each-model) [the example](examples/encoders-compared.py)
4. If you target-encode a category, cross-fit it inside the pipeline, so no row's code holds its own label: in scikit-learn call `fit_transform` on the training rows, since `fit` then `transform` does not cross-fit. Check a hand version against the library. [Cross-fitted target encoding](#cross-fitted-target-encoding) [the example](examples/target-encode-by-hand.py)
5. Where a numeric column may curve, fit a spline and compare it with a straight line on the same folds. [Age without a straight line](#age-without-a-straight-line) [the example](examples/age-spline.py)
6. Scale the numbers before a penalty, then choose the penalty on the forward folds by the printed rule: from the library default, step up by factors of ten, and keep the largest value before the score falls. Report the chosen value's paired difference from the library default, and leave the later calls untouched. [Regularisation and scaling](#regularisation-and-scaling) [the example](examples/alpha-path.py). The penalty chosen on this book's folds was {{out:alpha-path:chosen alpha}}.
7. Read odds ratios per unit only with the scale and the model named beside them, as the model's association, not a cause. [Reading odds ratios](#read-odds-ratios) [the example](examples/odds-ratios.py)

**Check:** the penalty is printed with the rule that chose it.

**Pitfalls:** the penalty is chosen and scored on the same forward calls, so its forward score is in its favour by an amount the folds cannot measure; the forward score reads only the order within each month, so it says nothing about the size of the probabilities; columns that hold one value per month cannot be read apart as odds ratios, because "the others stay fixed" describes combinations no month has.

## Give trees a fair hearing against the readable model

**Use when** a tree or boosting model is being judged.

1. Find the first split by hand, then grow a tree at several depths and watch the training score rise while the forward score falls. [Find the first split by hand](#one-split-by-hand) [the example](examples/best-first-split.py) [Grow a tree and watch it overfit](#grow-a-tree-and-overfit) [the example](examples/depth-against-score.py)
2. Build one round of boosting by hand before a library runs it. [Boosting from scratch](#boosting-from-scratch) [the example](examples/boosting-by-hand.py)
3. Turn off any early stopping that holds out a random share of the rows, since it mixes the months. If you stop early, use a later month, never the scored calls, as the stopping set; report one month's round as what happened there. [Stop boosting on a forward fold](#stop-boosting-on-a-forward-fold) [the example](examples/early-stopping-rounds.py)
4. Run each library on the same folds, settings written down, and check that a repeat prints the same values. Fix the seed and thread count, and rerun the check on each machine the model moves to; one process's repeat does not show another's numbers. The pinned versions here are scikit-learn {{version:scikit-learn}} and LightGBM {{version:lightgbm}}. [Four libraries on the same folds](#four-libraries-same-folds) [the example](examples/libraries-on-forward-folds.py)
5. Give the trees their own hearing: score boosting on the encodings it reads best and at one smaller setting declared before it is scored, not searched. [the example](examples/tree-rows-against-logistic.py)
6. Give every tree row a paired difference against the linear model at its chosen penalty and at its library default. Report both, and say which the numbers support. [When a linear model is enough](#when-a-linear-model-is-enough) [the example](examples/linear-or-boosting.py)

**Check:** each tree row has its within-month score, interval and paired difference, with the verdict.

**Pitfalls:** a tree row's gap is read on the same folds only, and a tie carries the readable model. Settings copied between libraries are a few numbers, not the same model.

## Tune under a budget and compare with an unselected reference

**Use when** a model's settings are searched.

1. Fix the budget before the search: the number of fits and the folds. Name the settings that matter; keep the rest at defaults. [Settings that matter](#settings-that-matter)
2. Spend the same budget on a grid, a random search and a Bayesian search, one seed each; one run cannot rank them. [A grid of thirty settings](#grid-of-thirty-settings) [Random search with the same budget](#random-search-same-budget) [the example](examples/random-budgets.py) [Bayesian search with TPE](#bayesian-search-with-tpe) [the example](examples/tpe-budgets.py)
3. Score the winner and the defaults on unscored months; print the search gap, and the winner's gap minus the defaults' gap, which removes what the months themselves do. [The best score is optimistic](#the-best-score-is-optimistic) [the example](examples/winners-curse.py) [the example](examples/defaults-against-tuned.py)
4. Carry the simpler model unless the winner beats it by an established paired difference on unscored months. Require the winner to beat the simpler model's library default too. A tie carries the simpler model. [Carry the simpler model unless the winner beats it](#tune-what-goes-wrong)
5. Score the later calls once, after the choice, and never use them to make it. [What goes wrong when tuning](#tune-what-goes-wrong)

**Check:** the winner's unscored-month score has its interval, and its paired differences from the carried model and the unselected reference are printed.

**Pitfalls:** the best trial in a search is optimistic; a search's lift on the months it used may not carry to later months.

## Turn probabilities into call budgets

**Use when** the scores will decide which calls the team makes, and the base rate may have moved.

1. On months like the one the team will call in, compare the mean prediction with the observed rate, bin by bin. [Are the probabilities right](#are-the-probabilities-right) [the example](examples/calibration-by-hand.py)
2. Fix the choice rule before the numbers: the lowest Brier score leads, a candidate whose paired difference from the next is not established counts as tied, and the simplest tied candidate wins, with the uncalibrated model as a candidate. Keep the model frozen and fit each calibrator on calls the model did not train on. Choose on one month and report the choice on the next; it may not hold there. [Calibrators on the development months](#calibrators-on-development) [the example](examples/calibrators-compared.py)
3. Compare each month's observed rate with the training rate. Score the calibrator on calls after its fit, before and after, and check those scores fall inside its fitted range. Read the within-month ranking as well as the Brier score; if ranking falls after calibration, rank with the uncalibrated model and do not read its probabilities as rates. [The base rate moves](#base-rate-moves) [the example](examples/base-rate-shift.py)
4. A call pays when its value times its probability exceeds its cost, so the threshold is cost divided by value. Count the calls it makes in each month, since one cut-off calls different shares of months. Use a threshold only where probabilities near it were checked on similar months; otherwise set a call count and rank by the model's order. [Expected value per call](#expected-value-per-call) [A call budget instead of a threshold](#a-call-budget-instead-of-a-threshold) [the example](examples/threshold-for-value.py)

**Check:** the budget's calls are counted, and calibrated rankings are scored after the fit.

**Pitfalls:** resampling changes probabilities; check them again.

## Explain a model without claiming causes

**Use when** the team asks what a model learned or why one call scored as it did.

1. Measure permutation importance on calls that no step of the fit saw, and print the model and the month beside the list. When the scored calls span several months, shuffle inside each month. A column that holds one value per month shows a drop of zero by arithmetic, so a zero there does not show that the model ignores it. [Permutation importance by hand](#permutation-importance-by-hand) [the example](examples/permutation-by-hand.py) [Importance on the later months](#importance-on-the-later-months) [the example](examples/importance-later-months.py)
2. Print partial dependence for a few individual calls beside the average. A crossing means the average describes no single call well. Average the predictions directly (scikit-learn's `brute` method); a faster default method can return a flat curve. [Partial dependence curves](#partial-dependence-curves) [the example](examples/partial-dependence.py)
3. Explain one call only with a method whose parts add up to its score, and print the check beside it. [SHAP values for one call](#shap-values-for-one-call) [the example](examples/shap-one-call.py)
4. Compare the model with a glass-box model on the same rows, and report which the numbers support. [A glass-box model](#a-glass-box-model) [the example](examples/ebm-against-boosting.py)
5. Make the model the subject of each sentence about an explanation; no explanation says what to change. [What an explanation is not](#what-an-explanation-is-not)

**Check:** each explanation names its model and month, and one-call explanations print their additivity check.

**Pitfalls:** an average from training rows describes the fit, not the team's month; importance gives no direction of cause. A library's importance shuffles across all rows, handing a call another month's values.

## Decide whether a tabular foundation model is worth trying, licence first

**Use when** someone proposes a pretrained tabular model, such as TabICL.

1. Before anything is fetched, read the model card and licence file in the checkpoint's repository, and record the licence, the date and the commit. Go on only if the team's own list of accepted licences includes it, and stop if the two disagree. Record what you read, not a judgement of it: this is not legal advice, and the team's counsel reads the licence before anything ships. [Licence first, and the checkpoints not run](#checkpoints-not-run) [the example](examples/checkpoint-licences.py)
2. Treat the context as part of the model: labelled rows from the team's history, sent with every prediction, so the team chooses which rows it may send before anything runs. Pin the checkpoint to one commit, and ask the team before any checkpoint is fetched. Record the context size and seed with the pinned tabicl version {{version:tabicl}}; another size is another measurement. [Learning from a context](#learning-from-a-context) [the example](examples/in-context-by-hand.py)
3. Score the model on your own calls, with the same split, intervals and paired differences as above. A published benchmark says which model to score first; it cannot say which to ship. [Against the logistic regression and boosting](#tabicl-against-boosting) [the example](examples/tabicl-same-rows.py)
4. Hand over the scored model with its validation report and months. Change the team's model only when a new one leads by an established paired difference on calls scored the same way. [Hand the model over](#hand-the-model-over)

**Check:** the licence, the date and the revision are written down before any score.

**Pitfalls:** a model run in context changes with its context rows; a tie with the current model is no reason to change it.

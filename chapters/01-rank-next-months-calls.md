---
chapter_id: rank-next-months-calls
---

# Rank next month's calls

By the end of this chapter you can train one model on the 2008 calls, rank the calls of March to June 2009 by that model, and count how many subscriptions the top tenth of the ranking finds, set against what calling at random would find. You need Python, pandas for selecting columns, and what a mean and a proportion are. Nothing else.

A bank's campaign team sells a term deposit by phone. Each month it has to choose whom to call next, and its only evidence is its record of past calls. A list ranked by a model looks like an answer to who will subscribe, but a ranking can look sharp and still do no better than a random pick. This chapter builds a rough version of the whole job: load the calls, rebuild their months, train one model, rank the next months by it, and count what the top of the list finds. Each later chapter takes one part of this version and makes it solid.

## The campaign and its calls {#the-campaign-and-its-calls}

This book calls the case "the campaign" and its people "the campaign team". The people that the team phones are "clients", and each row of the data is one "call". The team needs three things from a model: a ranked list of clients to call, a probability that means what it says, and a rule for where to stop calling. This chapter builds the first and measures what it finds. Chapter 8 tests whether the probabilities hold on later months and sets the rule for where to stop calling.

The money in this book is in illustrative units, not a currency. A call costs one unit, and a subscription is worth eight. The figures are made up, and nothing in the book advises on prices. The units come back when the book sets a rule for where to stop calling.

The data is the Bank Marketing data set from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing), in the version with social and economic context. It holds {{out:load-calls:rows}} calls from May 2008 to November 2010, with 20 inputs and a label that records whether the client subscribed. Four of the five economic columns are national indicators, and the fifth is the three-month Euribor rate, all as published by the central bank of the country where the calls were made, as the notes that ship with the file say. UCI licenses the data under Creative Commons Attribution 4.0 (CC BY 4.0). The notes name the paper to cite: Moro, Cortez and Rita, "A Data-Driven Approach to Predict the Success of Bank Telemarketing", in *Decision Support Systems* (2014), [doi:10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001). The notes also say the file is almost identical to that paper's data, with some attributes removed. The paper's results come from its own, longer file, so this book does not quote them as results for this one.

Can a model trained on the 2008 calls rank the calls of the following months well enough to change whom the team calls first? That is the first half of the question behind this book: how to turn a table of past outcomes into predictions that hold on the next batch, and to know that they will. This chapter takes up that half and asks what the top of its list holds.

## Look at the calls {#look-at-the-calls}

Start with the file, before any model. Each row is one call, and each column is a fact the team holds about that call: the client's age and job, the channel and the calendar month, the history of earlier campaigns, the economic indicators for the period, and the outcome. The shipped file has {{out:load-calls:rows}} rows and {{out:load-calls:columns}} columns. Those columns are the 20 inputs and the label, a month column the book adds for splitting, `call_month`, and three synthetic columns that the book planted for [chapter 4's leak checks](#planted-leaks), which are not in the source file.

[Example: load-calls](../examples/load-calls.py)

Every example starts with `from lib import settings`, which fixes threads and seeds and turns warnings from the book's libraries, and every future or deprecation warning, into errors, so an example that warns stops instead of printing a result.

The printed row is the first call in the file, column by column. The planted columns are left out of it. Its `pdays` value is `999`, and its `duration` value is there too, which [the section on dropping it](#drop-duration) deals with.

A row holds what the team knew, what it did and what happened, in one place. A **feature** is an input value a model reads to make a prediction, such as a customer's age, the hour of the day or a product's price. In a table, each feature is usually one column. Of the 25 columns here, {{out:load-calls:honest features}} are features that the model may read. One more is the label. A **label**, or target, is the value that a model learns to predict, known for each row of its training data. The model predicts it from other columns, the features. Here it is whether the client subscribed. The rest are `duration`, the month used for splitting, and the three planted columns.

Predicting a label from features is supervised learning. **Supervised learning** fits a model to rows whose outcome is known, so that it can predict the outcome of rows where it is not. **Classification**, in machine learning, is predicting which of a fixed set of classes a case belongs to, such as whether an email is spam. It is a kind of supervised learning, because the model learns from cases whose class is known. Here there are two classes: the client subscribed, or did not.

Some features are numbers, such as the client's age. Others are categorical. A **categorical column** holds names from a fixed set, such as a job title, rather than quantities. Two values in the file are codes rather than facts: `unknown`, a level of several categorical columns, and `999` in `pdays`. [Chapter 5](#unknown-and-the-sentinel) measures how to treat them, and for now the model reads them as they are written.

The calls fall into two periods, and the example checks that they add up to the file. The development calls run from May 2008 to June 2009, and there are {{out:load-calls:calls, development}} of them. The later calls run from July 2009 to November 2010, and there are {{out:load-calls:calls, later}}.

The **base rate** is the share of all cases in which an outcome happens, before any model is used. It is the mark for a model's picks to beat: if 5% of customers buy, a list picked at random is about 5% buyers. Here the outcome is a subscription, and each base rate belongs to a named set of calls. Over every call it is {{out:load-calls:base rate, all calls}}, and over the development calls it is {{out:load-calls:base rate, development}}. Over the later calls it is {{out:load-calls:base rate, later}}, far higher.

The later calls are held back. No model in this chapter is trained on them or scored on them, and they appear here only to describe them.

## Rebuild the months from row order {#rebuild-months-from-row-order}

The file gives each call a month name, such as `may`, but no year. The notes say the rows are in date order, from May 2008 to November 2010, so the position of a row carries the time that its month name cannot. We reconstructed each call's month from that position, and the result is the `call_month` column that the splits use. The file's own `month` column, the calendar name, is a feature. `call_month` is never a feature, because a feature that names the month would tell the model which months it is looking at.

The rule is short. Start at 2008. Walk the rows in file order. Whenever a row's month number is lower than the number on the row before, the calendar has turned over, so the year goes up by one. December to March is such a fall. Each call's month is then its year and its month number, written as `2009-03`.

A rule like this always produces months, even when it is wrong, so the chapter checks it. Four of the five economic indicators change only once a quarter or once a month, so each month should carry one combination of their values, and no two months should share one. The fifth, the daily three-month rate, is left out, because it moves from day to day.

[Example: rebuild-months](../examples/rebuild-months.py)

The rule passes the check. Of the {{out:rebuild-months:months found}} rebuilt months, {{out:rebuild-months:months with one combination}} hold exactly one combination of the four indicators, and {{out:rebuild-months:months sharing a combination}} share theirs with another month.

The months run from {{out:rebuild-months:first month}} to {{out:rebuild-months:last month}}. September 2008 and every January and February have no calls, which is why the count falls short of the calendar.

The rule also depends on the file's order, which the notes state. We expect a shuffled copy of the file to fail the same check, because its months would no longer hold one combination of indicators each, though this chapter has not run that test. That is evidence for the rule, not proof. If every year were off by one, each month would still carry its own indicators, and the check would still pass. The check compares months with each other, so an error that shifts the whole calendar passes it.

## Drop duration {#drop-duration}

One column in the first call cannot be a feature: `duration`, the length of the call, which nobody knows until the call has been made. The notes that ship with the data say so, and say that the column "should be discarded if the intention is to have a realistic predictive model". They add that the duration strongly affects the label, and that a call of zero seconds is always labelled "no".

The team ranks its clients before it calls them, so the length of a call is not something it has at that moment. A model that reads `duration` would learn from a value that exists only after the outcome is known. This chapter drops it, so the model reads only the features that the file gives for each call. Dropping the column has a cost too. Whatever the length of a call might have told the model about a client is lost, and this chapter accepts that loss, since the team cannot use the column in practice. [Chapter 4](#ask-when-each-column-is-known) checks, for every column, when it becomes known, and it measures what keeping `duration` would have done to the score. Chapter 4 calls a column like that a leak, and it treats the drop here as a decision to test rather than a fact about the data.

## Score the next months {#score-the-next-months}

To learn whether a ranking is any good, score it on calls that the model never saw while it was being fitted. The book's first look is a single split. The model trains on the 2008 calls, which number {{out:first-model-next-months:train calls (2008)}}, and it is scored on the test calls, from March to June 2009, which number {{out:first-model-next-months:test calls (March to June 2009)}}. The split runs in time order on purpose. The team never has next month's calls when it picks this month's, so the test calls come after the training calls rather than being drawn at random from all of them. A shuffled split would let the model train on calls from the same months it is tested on.

The test calls are a **held-out set**. A held-out set, also called a test split, is the part of a dataset kept out of training and every tuning decision, then scored once at the end. Because nothing was chosen on it, its score fairly estimates performance on new data like it. [Evaluating LLM Applications](https://rollingedition.com/evaluating-llm-applications/intervals-and-sample-size#held-out-once) uses the term in the same way. Nothing in this chapter is chosen on the test calls. Later chapters do make choices on these months, and from [chapter 3](#choose-on-folds-score-once) on the held-out set is the later calls, which also show how far new data can differ. Of the test calls, {{out:first-model-next-months:subscribed, test}} subscribed, and that gives the **base rate** on the test calls, {{out:first-model-next-months:base rate, test}}.

[Example: first-model-next-months](../examples/first-model-next-months.py)

ROC AUC is the chance that a randomly chosen subscriber scores above a randomly chosen non-subscriber, with a tie counting half, and [chapter 2](#rank-with-roc-auc) defines it by counting. Average precision goes down the list and, at each subscriber it reaches, takes the share of subscribers among the calls so far, then averages those shares over the subscribers. [Chapter 2](#precision-log-loss-brier) builds it by hand. A constant score gives every call the same value, so it ranks nothing. Every pair of a subscriber and a non-subscriber is a tie, which puts its ROC AUC at {{out:first-model-next-months:constant score, ROC AUC}}, and every subscriber shares one place with all the calls, which puts its average precision at the base rate, {{out:first-model-next-months:constant score, average precision}}.

The model is `make_hgb()`, a histogram gradient-boosting model from scikit-learn {{version:scikit-learn}}. It reads all {{out:load-calls:honest features}} features, with the categorical columns marked as categories, and it returns for each call the probability that the client subscribes. March and April never occur among the 2008 calls, so for the {{out:first-model-next-months:test calls in months absent from training}} test calls from those two months the model has learned nothing about their `month` value, and reads it as missing. [Chapter 6](#boosting-from-scratch) builds boosting from scratch, so this chapter treats the model as a black box for now. With [early stopping](#stop-boosting-on-a-forward-fold) off, the fit draws no random numbers at this size, so a rerun gives the same numbers. `make_hgb()` still sets `random_state`, so the result stays the same if a later chapter turns on a step that does draw them.

`make_hgb()` turns off early stopping, the setting that holds back part of the training rows and stops adding trees when their score stops improving. The library switches early stopping on by default for training sets larger than 10,000 rows, as its [documentation for the model](https://scikit-learn.org/1.10/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) says. [Chapter 6](#stop-boosting-on-a-forward-fold) explains why this book keeps it off.

On these calls the model ranks above the constant score. Its ROC AUC is {{out:first-model-next-months:model ROC AUC, test}}, against {{out:first-model-next-months:constant score, ROC AUC}} for the constant score, and its average precision is {{out:first-model-next-months:model average precision, test}}, against {{out:first-model-next-months:constant score, average precision}}.

**Working rule:** Report a ranking's score beside the constant score and the base rate on the same calls, and give the number of calls it was scored on. Do this even when the score looks high. A number without its floor cannot tell the reader whether the ranking is doing anything. Once a simpler model has been scored on the same calls, report it as well: the constant score is only the floor.

## Call the top tenth {#call-the-top-tenth}

A team can make only so many calls, so a list is judged by its top. The list here is [the model's ranking of the test calls](#score-the-next-months). This chapter fixes that budget at a tenth of the test calls, which the book calls the top tenth. A tenth is an informal budget. It is not a rule, but it is a convenient share to count with. The ranking sorts the test calls by the model's probability, and the top tenth is the first tenth of that order.

**Precision** is the share of a model's positive predictions that are correct: of everything it flagged, how much was what it said. High precision means few false alarms; it says nothing about the cases the model missed, which [recall](#count-outcomes-by-hand) measures. Here the model flags the calls in the top tenth, and one of them is correct when its client subscribed, so precision is the share of the calls made whose client subscribed. It depends on the budget: a different budget gives a different precision from the same ranking.

[Example: top-tenth-calls](../examples/top-tenth-calls.py)

The top tenth holds {{out:top-tenth-calls:calls made}} calls, and {{out:top-tenth-calls:subscriptions found}} of them subscribed.

That is a precision of {{out:top-tenth-calls:precision}}, against a base rate of {{out:top-tenth-calls:base rate, test}} for the same calls, so the top tenth finds subscribers at {{out:top-tenth-calls:lift at the top tenth}} times the rate of the list as a whole.

Several calls can share a score, and the ranking breaks each tie by row order, so the same file gives the same top tenth on every run. Those are the numbers that the team would see if it made the top tenth of this list. The count depends on the split and on the budget, and the score of the ranking is the whole curve, not one point on it. The next section draws that curve.

## Gains against random {#gains-against-random}

A gains curve shows how well a model ranks cases: working down the list from the highest score, it plots the share of all positive cases found against the share of the list covered. On average, a random order gives a straight diagonal line. Here the positive cases are the subscriptions, and [the top tenth](#call-the-top-tenth) is one point on the curve. Random calling follows the diagonal because a tenth of the calls picked at random finds about a tenth of the subscriptions. A ranking that works bends above that line, and the more it bends, the more the team gains by calling from the top.

[Example: rough-gains-curve](../examples/rough-gains-curve.py)

{{fig:rough-gains}} draws the model's curve as a solid line and random calling as a dashed diagonal. The marked point is the top tenth. At that point the curve stands at {{out:rough-gains-curve:share of subscriptions in the top tenth}}, so the top tenth holds that share of the subscriptions, against about a tenth for calling at random. The marked point sits {{out:rough-gains-curve:calls in the top tenth}} calls into the list.

![The model's cumulative gains curve sits above the diagonal for random calling, and the top tenth of the calls holds more than a tenth of the subscriptions.](../examples/figures/rough-gains.svg "Cumulative gains on the test calls: the model against random calling, with the top tenth marked.")

To read the chart, find the point a tenth of the way along the horizontal axis, and measure how far the curve stands above the diagonal there. That gap is what the ranking adds. The ranking finds more than its share of the subscriptions, but on these calls the margin is modest. The curve is drawn on one split, so it does not show that the margin would hold on a later month.

## Predicted and observed rate {#predicted-and-observed-rate}

A ranking says which client comes first, and a probability says how likely that client is to subscribe. The team's decision needs the second as well as the first. This example puts the average predicted probability of [the model](#score-the-next-months) on the test calls beside the rate observed on those calls. Before you run it, guess whether the model's average probability will land near the {{out:first-model-next-months:base rate, test}} that subscribed.

[Example: predicted-against-observed](../examples/predicted-against-observed.py)

On these calls, the model's probabilities sit well below the rate that they are meant to match. The mean predicted probability is {{out:predicted-against-observed:mean predicted probability, test}}, and the observed rate is {{out:predicted-against-observed:observed rate, test}}. A rule for where to stop calling would take these probabilities as its input, so it would inherit any error in their size, even if the order of the list were right. A team that read {{out:predicted-against-observed:mean predicted probability, test}} as the chance that a client subscribes would plan for far fewer subscriptions than these calls contain.

Our reading, which [chapter 8](#base-rate-moves) tests, is that the model learned the rate of 2008 and the rate moved in 2009. That reading is judgement, not something this example shows. What the example shows is the gap itself. A ranking uses only the order of the scores, so a list can be ordered well and still carry probabilities that are wrong in size.

## What goes wrong in this version {#rank-calls-what-goes-wrong}

Each part of this version has a chapter that takes it up, and the list below says which. None of these edges is a reason to throw the version away. Each is a place where a number from it could mislead a team that relied on it.

- The score is one split, with no interval around it. [Chapter 2](#a-score-with-an-interval) adds the interval, and [chapter 3](#forward-folds-by-month) replaces the split.
- Nothing has been checked for leaks. The model reads the features as given, and [chapter 4](#checks-on-all-candidates) runs the checks on every candidate column.
- `unknown` and the value `999` in `pdays` are passed in as values. [Chapter 5](#unknown-as-value-or-gap) gives them their meaning.
- There is no simpler model to compare with. A constant score is the only yardstick here. [Chapter 2](#start-from-baselines) adds a baseline. From chapter 5 on, a readable linear model is scored against this one on the same folds.
- The settings are the defaults of the model, apart from early stopping. [Chapter 7](#what-tuning-buys) measures what tuning buys.
- The probabilities sit well below the observed rate (see [the predicted and observed rate](#predicted-and-observed-rate)). [Chapter 8](#are-the-probabilities-right) checks calibration.
- Nothing says why one client ranks above another. [Chapter 9](#shap-values-for-one-call) takes one call's score apart.

The decisions this chapter made are these:

- `duration` is dropped, because the notes say it is known only after the call.
- The months are rebuilt from row order, and the check on the economic indicators is what makes that rule usable.
- The model is tested on a time split: the 2008 calls to train, and March to June 2009 to test.
- The model is `make_hgb()`, with early stopping turned off.
- The budget is the top tenth of the calls.

What the version teaches is narrow but worth keeping. A ranking can beat random calling on the calls it was scored on, and its probabilities can still be wrong. Neither fact tells the team whether the next month's list will hold up, and that is the question the rest of the book answers.

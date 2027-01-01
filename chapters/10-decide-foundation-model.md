---
chapter_id: decide-foundation-model
---

# Decide whether a foundation model is worth it

By the end of this chapter you can decide whether a pretrained tabular model earns its place in the campaign's work. You check its licence first. Then you score it on the same calls as the logistic regression that the team already carries and as boosting, with intervals, and you read the result only as far as its calls and its context allow. The model needs no training, which is why it is tempting, and why the comparison has to be made with care. You need the within-month ROC AUC from [chapter 3](#forward-folds-by-month) and the logistic regression that [chapter 7's rule](#tune-what-goes-wrong) carried forward.

A foundation model arrives with a score from someone else's benchmark, and that score looks like an answer. The campaign team's questions are narrower. May the team use the model at all, under its licence? And on the team's own calls, does it rank them better than the logistic regression the team already carries? A benchmark score answers neither. It was measured on other tables, with other splits, and its licence is a separate page to read.

So this chapter takes one pretrained model, TabICLv2, through both questions. It reads the licence of that checkpoint and of the others named beside it. Then it runs the model on the campaign's calls and sets the predictions against the models the book has built, on the same calls.

## Learning from a context {#learning-from-a-context}

Every model in the earlier chapters learned from its training rows during a fit, and kept what it learned as weights or as splits. The foundation model in this chapter is not trained on the team's table. It reads labelled rows at the moment of prediction instead. **In-context learning** is a model doing a task from examples placed in its input, with no training on them. Its weights don't change, so it lasts only while the examples are in the input. Here the examples are labelled rows, called the context, and the task is to predict the label of other rows.

A **tabular foundation model** is a model pretrained on many tables, often synthetic ones, so that it can predict on a new table without being trained on it. It reads the new table's labelled rows as examples and predicts the others from them. Some are also fine-tuned on the team's table before they predict, and TabICLv2, as this chapter runs it, is not. TabICLv2 is one of these. The TabICL paper describes the prediction as a single forward pass with no parameter updates ([Qu and colleagues, 2025](https://arxiv.org/abs/2502.05564)). TabPFN, another model of this kind, is trained on synthetic tasks ([Hollmann and colleagues, 2025](https://www.nature.com/articles/s41586-024-08328-6)).

**Context size**, for a tabular foundation model, is the number of labelled rows given to the model with the rows it predicts. The model reads them at prediction time instead of being trained on them. So the context is part of what the team has to keep.

A nearest-neighbour rule is a hand-written way to see what predicting from a context means, and this chapter uses it as an analogy. For a new call, take the five labelled calls in the context that lie closest to it, and count how many of them subscribed. The share is the prediction. Nothing is fitted, so the context is the whole model. Written out by hand, the rule runs on {{out:in-context-by-hand:context calls, 2008}} calls from the 2008 period, with three numeric columns standardised on the context, and its answers are set against scikit-learn's nearest-neighbour classifier.

[Example: in-context-by-hand](../examples/in-context-by-hand.py)

Each answer is the share of subscribers among a call's five nearest neighbours, so it can take only six values. The first two query calls get {{out:in-context-by-hand:query call 1, probability of subscribing}}, and the other three get {{out:in-context-by-hand:query call 3, probability of subscribing}}. The largest difference from scikit-learn's KNeighborsClassifier is {{out:in-context-by-hand:largest difference from scikit-learn's KNeighborsClassifier}}, so on these calls the hand-written rule and the library agree.

The rule is an analogy only. TabICLv2 does not count neighbours: a network that was pretrained before the team's table existed reads every context row and returns a probability in one pass. The count shows what a context can do, and it does not show how the network uses the context. In the comparison that follows, the model is TabICLv2 and the context is {{out:tabicl-same-rows:context calls, development}} rows, where the nearest-neighbour count uses {{out:in-context-by-hand:context calls, 2008}}.

## Licence first, and the checkpoints not run {#checkpoints-not-run}

The licence rules a checkpoint in or out before its score is read, so it comes first. This section reports each licence as its model card and licence file read on 13 December 2026. It is not legal advice, and a team that ships a model should have its own lawyers read the licence text.

The book runs a checkpoint only when its weights carry one of these licences: Apache-2.0, MIT, BSD, CC0, CC BY 4.0 or CDLA-Permissive-2.0. The pinned weights must also be fetched without credentials. Under that rule the book's checkpoint is TabICLv2, and the example reads its pin and the names of the checkpoints that are not run.

[Example: checkpoint-licences](../examples/checkpoint-licences.py)

The pinned checkpoint file is {{out:checkpoint-licences:checkpoint file}}, from the repository {{out:checkpoint-licences:pinned repository}}. As read on 13 December 2026, its licence is BSD 3-Clause, and the pin names one commit, so a later change to the model repository cannot change the weights the book loads. As read on 13 December 2026, the model card names that licence, and the licence file of the code repository is the same BSD 3-Clause licence.

Each checkpoint that the book names and does not run gets one more line, with its licence and the reason it is not run. The Prior Labs family is the largest group. As read on 13 December 2026, TabPFN-2.5, TabPFN-2.6, TabPFN-3 and TabPFN-3.5 each have their own non-commercial licence, named for the version, and each grants non-commercial and non-production use only. As read on 13 December 2026, the model cards of [TabPFN-2.6](https://huggingface.co/Prior-Labs/tabpfn_2_6) and [TabPFN-3](https://huggingface.co/Prior-Labs/tabpfn_3) say that their outputs cannot be used for any commercial or production purpose. TabPFN-3.5-Fast has no repository of its own: as read on 13 December 2026, its checkpoint sits in the TabPFN-3.5 repository under the same licence. As read on 13 December 2026, none of these licences is on the book's list.

As read on 13 December 2026, TabPFN-2 carries the Prior Labs License 1.1. As read on 13 December 2026, its licence file calls it a derivative of Apache 2.0 with one added paragraph, which requires anyone who makes the model available to show an attribution on related websites and documentation ([licence file](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/raw/main/LICENSE.txt)). As read on 13 December 2026, the licence is not on the book's list, so the book does not run it. Its package also needs skrub under 0.11, and this book pins {{version:skrub}}.

Mitra-v2 is the last named checkpoint. As read on 13 December 2026, its [model card](https://huggingface.co/autogluon/mitra-classifier-2) names Apache-2.0, which is on the book's list. It is still not run, for two reasons. Its runtime, AutoGluon, pins versions of pandas and scikit-learn that conflict with this book's {{version:pandas}} and {{version:scikit-learn}}. And its published recipe fine-tunes on a CUDA GPU, while the book's runs are on a CPU.

TabDPT is named and not run: its model card names Apache-2.0, read on Dec 13, 2026, and the book did not add its dependencies to the pinned environment. RealMLP and TabM, two deep tabular models, are also named and not run: the comparison in this chapter stops at the three models above.

None of these decisions judges a model's quality. Nothing was run for them, so the book says nothing about how well any of them would rank calls. TabICLv2 is the one checkpoint on the list that this chapter runs, and the rest of the chapter is about it.

## Against the logistic regression and boosting {#tabicl-against-boosting}

Once the licence allows the checkpoint, the score shows whether it earns its place. The score has to be measured on the campaign's calls, and against the models the team already has.

A context of {{out:tabicl-same-rows:context calls, development}} calls with {{out:tabicl-same-rows:query calls, later}} queries takes TabICLv2 longer than the book allows any example, on two threads and the CPU that the book runs on. So its predictions were recorded once, with the pinned checkpoint, and the example scores them live.

The recording ran for {{out:checkpoint-licences:recording seconds}} seconds on {{out:checkpoint-licences:recording threads}} threads, on a CPU reported as {{out:checkpoint-licences:recording CPU}}. It wrote one probability per query call, and its manifest records the sizes, the threads and the CPU, so the example can read them back.

The context is {{out:tabicl-same-rows:context calls, development}} development calls, drawn with a fixed seed. The queries are the first {{out:tabicl-same-rows:query calls, later}} later calls in file order, and they fall in July, August and September 2009. Every context call comes from the development period, and every query call comes after it, so the model sees nothing from the future of the calls it predicts. The boosting model is `make_hgb()` on native categories, as [chapter 6's library table](#four-libraries-same-folds) scores it, and the logistic regression is the carried model. Each is fitted on the same context calls, and each is fitted again on all development calls. TabICLv2 reads numbers only, so each category enters it as its whole-number code in the category list's sorted order, an order the categories do not have; the book has not tested another coding. The logistic regression takes the columns as chapter 5 built them, and boosting reads the category columns as categories. Every score is a within-month ROC AUC, computed inside each month and weighted by that month's calls.

[Example: tabicl-same-rows](../examples/tabicl-same-rows.py)

On the same {{out:tabicl-same-rows:context calls, development}} calls, TabICLv2 ranks the query calls ahead of boosting, by an amount this data can show. Its within-month ROC AUC is {{out:tabicl-same-rows:TabICLv2 (recorded), context of 3,000, within-month ROC AUC}}, and boosting on the same context scores {{out:tabicl-same-rows:boosting make_hgb(), same context, within-month ROC AUC}}. The paired difference, TabICLv2 minus boosting, is {{out:tabicl-same-rows:difference, TabICLv2 minus boosting on the same context}}, and it is established because the interval does not reach zero. Both models see the same rows, so this is the like-for-like comparison of the rows that each model sees. [Chapter 2](#compare-on-the-same-calls) defines the paired difference: each model is scored on the same resampled calls, and the interval is for their difference.

Against the logistic regression on the same context, the paired difference, TabICLv2 minus the logistic regression, is {{out:tabicl-same-rows:difference, TabICLv2 minus the logistic regression on the same context}}. The interval includes zero, so the two are tied: no difference that this data can show.

The carried logistic regression on all development calls scores {{out:tabicl-same-rows:carried model (logistic regression), all development calls, within-month ROC AUC}}. The paired difference, carried model minus TabICLv2, is {{out:tabicl-same-rows:difference, carried model on all development calls minus TabICLv2}}, also tied. That last row is not like for like. The carried model sees every development call, and TabICLv2 sees a context of {{out:tabicl-same-rows:context calls, development}}.

Boosting fitted on all development calls scores {{out:tabicl-same-rows:boosting make_hgb(), all development calls, within-month ROC AUC}}. The example prints no paired difference for it, so the chapter draws no verdict between it and TabICLv2.

Put together, the foundation model, with no fitting and a context of {{out:tabicl-same-rows:context calls, development}} calls, is not told apart from the logistic regression that the team already carries, and it is ahead of boosting on the same rows. Whether it is worth changing to turns on what it costs to run and on the context it needs, and the [handover](#hand-the-model-over) takes those up.

Two limits are our judgement, not measurements. The intervals resample the calls, as every interval in this book does, so they show how far the calls alone could move each score. They do not cover the context draw, which the example fixes with one seed, and we have not measured other draws. The claim stops at this table, these three months and this context size.

TabICLv2 also runs live, on the reader's own CPU, with a smaller context: {{out:tabicl-live-small:context calls, development before 2009-06}} development calls from before June 2009, scored on the first {{out:tabicl-live-small:query calls, 2009-06}} calls of June 2009.

[Example: tabicl-live-small](../examples/tabicl-live-small.py)

June 2009 is a development month, not a later call, and a single month's within-month score is the plain ROC AUC. Of those calls, {{out:tabicl-live-small:query calls subscribed}} subscribed. TabICLv2 scores {{out:tabicl-live-small:TabICLv2 (live), within-month ROC AUC}} on them.

The logistic regression on the same context scores {{out:tabicl-live-small:logistic regression, same context, within-month ROC AUC}}, and boosting scores {{out:tabicl-live-small:boosting make_hgb(), same context, within-month ROC AUC}}. The paired differences are tied on both comparisons: TabICLv2 minus the logistic regression is {{out:tabicl-live-small:difference, TabICLv2 minus the logistic regression on the same context}}, and TabICLv2 minus boosting is {{out:tabicl-live-small:difference, TabICLv2 minus boosting on the same context}}.

The live numbers are their own measurement. They are not set against the recorded ones, and they are not a check on them. On one machine, separate runs agreed to three decimals, and the book claims no more. It has not compared machines.

## When deep learning helps, as its authors report it {#when-deep-learning-helps}

A benchmark can say when a family of models helps, but only on the datasets it used. This section reports what two sets of authors say about their own benchmarks, and it does not turn those results into a result for this table.

TabArena ([Erickson and colleagues, 2025](https://arxiv.org/abs/2506.16791)) benchmarks tabular models on its own collection of datasets and keeps a public leaderboard. Its paper reports that gradient-boosted trees are still strong contenders on practical tabular datasets, that deep learning has caught up under larger time budgets with ensembling, and that foundation models excel on smaller datasets. Those are TabArena's results, on TabArena's datasets. The leaderboard's values change as entries are added, so the book quotes no rank.

The TabICLv2 authors report that, without any tuning, it surpasses RealTabPFN-2.5 on TabArena and on TALENT, where RealTabPFN-2.5 was tuned, ensembled and fine-tuned on real data. They also report that it scales to million-row tables on a GPU ([Qu and colleagues, 2026](https://arxiv.org/abs/2602.11139), version 2, which its page lists as published at ICML 2026). The GPU figure does not carry over to a CPU run, and the book runs no table of that size.

The campaign's development period has {{out:tabicl-same-rows:development calls, all}} calls. Whether that counts as a smaller dataset depends on a line that the benchmark draws for itself, and the book does not place the campaign on either side of it. The score the team can use is the one measured in [the comparison](#tabicl-against-boosting), on these calls.

**Working rule:** Read a benchmark's claim about a model family as a claim about that benchmark's datasets. Before the claim guides a choice on your own table, score the model on your own calls, with the same split and intervals the rest of this book uses. A benchmark like your table in size and kind can tell you which model to score first; it cannot tell you which to ship.

## Hand the model over {#hand-the-model-over}

The comparison settles what the team ships, because TabICLv2 does not beat the carried logistic regression by an established difference on the calls scored above. The handover is the carried logistic regression, fitted on all the development calls with no calibrator, which is the model that the comparison scored. The team uses it to rank each month's calls and to call from the top within that month's call budget, as [chapter 8](#a-call-budget-instead-of-a-threshold) sets out. Its probabilities set the order, and the team does not read them as subscription rates, because the base rate moves from month to month and a calibrator fitted on earlier months failed on the later calls. It is one pipeline, from the scaling and encoding of chapter 5 through to the probabilities, so the team scores each call with one object.

A foundation model would ask for more of the team. It would need its checkpoint, a context of labelled calls kept and sent with every prediction, and a CPU budget. The recorded run took {{out:checkpoint-licences:recording seconds}} seconds on {{out:checkpoint-licences:recording threads}} threads for {{out:tabicl-same-rows:query calls, later}} query calls, the one size that the book timed. The carried logistic regression needs none of that at prediction time, and its weights can be read as odds ratios, as [chapter 5](#read-odds-ratios) showed.

The validation report that goes with the handover has three parts. The first is the forward folds from chapter 3 and chapter 5, each with its interval and its count of calls. The second is the later calls, which chapters 3, 7, 8, 9 and 10 score and never use to choose. On those calls, in [chapter 8](#base-rate-moves), a calibrator fitted on earlier months lowered the within-month score and moved the probabilities further from the rate that subscribed. The report states that result, so that no one reads the model's probabilities as rates. The third part says which months the numbers come from, so a reader can tell what they cover.

Watch two things each month. The first is the calibration of the new month, the mean prediction against the rate that subscribed. The second is the base rate, which chapter 8 showed can move a great deal between months. The book that owns how such checks run over time, *Monitoring Models in Production*, is not yet released, so it is named here and not linked.

A foundation model comes back onto the list only with three things in hand: a licence on the book's list, a context that the team has decided it may keep and send, and an established lead over the carried model on calls scored the same way. TabICLv2 meets the first, and the team has not decided the second. The third does not hold on these calls.

**Working rule:** Hand over the model that the comparison scored, with its validation report and the months that each number in the report comes from, and say how its scores are to be used: here, as an order within a call budget, not as rates. A tie with the team's current model on the same calls is not a reason to change it, because the model that the team already has is the one it can explain. Change it when a new model leads by an established difference on calls scored the same way, and its licence is on your list.

## What goes wrong, and the decisions made {#foundation-what-goes-wrong}

The failures in this chapter sit in three places: the licence, the context and the cost. A team that skips any of them gets a score it cannot use.

A licence can rule a model out before its score matters. The Prior Labs weights in the licence section are the example: a strong number on a benchmark does not make a non-commercial model usable in a product. Read the model card and the licence file in the repository before reading the score, because the two can disagree.

The {{out:tabicl-same-rows:context calls, development}}-call context and the {{out:tabicl-same-rows:query calls, later}} query calls are one setting, and the book ran no larger one. A team that changes the context size changes the measurement, so it has to score the model again on its own calls.

The context is part of the model. It is labelled calls from the team's own history, and it goes with every prediction. So it falls under the same rules as the rest of the team's data, and the team must decide what it may send before it sends anything. The book leaves that decision to the team.

The book timed one size only. We expect a larger context or a longer list of queries to take longer, but the book measured neither. The examples fix both sizes in code, so every run uses the same ones.

The decisions made in this chapter are these:

- We run only checkpoints on the book's list of licences, and we name the others without running them.
- We hand over the carried logistic regression with no calibrator, to rank each month's calls within its call budget, because TabICLv2 is tied with it on the same calls and the logistic regression needs no context at prediction time.
- We score the larger-context comparison on recorded predictions, and we run the smaller context live. The two numbers are never set against each other.
- We state each licence as its page read on 13 December 2026, and we give no legal advice.

This chapter scored a pretrained model that needs no fitting, and found it tied with the logistic regression on the same calls and ahead of boosting on the same rows.

Chapter 1 asked whether a model trained on past calls could rank the next months well enough to change whom the team calls first. On the later calls, which no choice used, the carried model ranks within month at {{out:winners-curse:later calls, final logistic regression refitted on all development calls}}, against the score of a constant, which is one half by definition: a modest order, measured the way the team will use it.

So the team ships the logistic regression with no calibrator, ranks each month's calls with it, and calls from the top within that month's budget. It reads the probabilities as an order, not as rates, and each month it watches the base rate and the mean prediction against the rate that subscribed. What the team learned is narrow and worth keeping. A pretrained model's score is a claim about its benchmark, and it becomes a claim about the team's calls only after it is measured on them. Its licence comes before both. The decision stays open to a new licence or a new score on the team's own calls.

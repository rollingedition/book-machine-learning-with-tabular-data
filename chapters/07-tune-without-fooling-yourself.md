---
chapter_id: tune-without-fooling-yourself
---

# Tune without fooling yourself

By the end of this chapter you can search a model's settings inside a fixed budget, count the fits the search spends, and compare the winning setting with a simpler model on the same calls. You can also report the winner's score honestly, which means scoring it on months that the search never scored and saying, with an interval, how much the search may have inflated it.

Chapter 6 left boosting with settings chosen by hand. It built trees from scratch and then with four libraries, and on the forward folds the [logistic regression from chapter 5](#a-linear-model-you-can-read) ranked calls ahead of every tree row it tried, as [the trees' results](#four-libraries-same-folds) show. The obvious question is whether those settings were the problem. The usual next step is a search: try many settings, keep the one that scores best, and report that score. The team needs a ranked list of calls it can trust, so the questions are whether a search rescues boosting, and whether the score it reports for the winner can be believed.

Tuning lifts boosting on the months that the search scores, and on two months that it never scored, the winner and the default settings score level. The winner's own score is the second problem. The setting was picked for the months that scored it, so that score tends to run high, and this chapter measures by how much, with an interval. This chapter measures both effects on this data and ends with a decision: which model the next three chapters carry forward.

## Settings that matter {#settings-that-matter}

A **hyperparameter** is a setting of a model that is chosen before training, such as the learning rate or the depth of a decision tree, and not learned from the data. Trying different values to find good ones is called tuning. Here the boosting model of [chapter 6](#boosting-from-scratch) has five hyperparameters that the search moves. Each one changes how the trees add up:

- The [learning rate](#boosting-from-scratch) sets how far each new tree moves the prediction. A large rate lets each tree move the prediction further, so fewer trees are needed, and a small rate needs more trees for the same movement.
- The maximum number of leaves caps how many leaves one tree may have, which limits how many splits one tree can make on the columns.
- The minimum number of rows per leaf stops a tree from splitting off a leaf that holds only a few calls. A larger minimum makes the trees smoother and less able to memorise a handful of calls.
- The l2 regularisation is a penalty on the size of the leaves' values, so the model keeps a large value only when many calls support it.
- The maximum number of iterations is the number of trees the model adds, one per round.

The book's `make_hgb()` leaves all five at scikit-learn's defaults and reads the category columns as categories, as in chapter 1. Chapter 1 used them, and [what went wrong there](#rank-calls-what-goes-wrong) names that choice. In this chapter the search moves five of them inside the ranges in the table, and every other setting stays at `make_hgb()`'s value. Early stopping stays off, as [chapter 6 explains](#stop-boosting-on-a-forward-fold).

| Setting | Range the search draws from | Scale |
| --- | --- | --- |
| `learning_rate` | 0.02 to 0.3 | log-uniform |
| `max_leaf_nodes` | 4 to 64 | integer, log scale |
| `min_samples_leaf` | 5 to 200 | integer, log scale |
| `l2_regularization` | 0.001 to 10 | log-uniform |
| `max_iter` | 50 to 200 | integer |

A **search space** is everything that a tuning run may try for a model: which settings it may change, and the range or list of values allowed for each, such as a learning rate between 0.02 and 0.3. The table sets out one such space, with five settings and a range for each. A log scale spreads the draws evenly over orders of magnitude, so a learning rate between 0.02 and 0.03 gets as much room as one between 0.2 and 0.3. This is the space that the [random search](#random-search-same-budget) and the Bayesian search, both in later sections, draw from. The grid in the next section is a different space, and the comparison says so.

A search also needs a budget, which is the number of fits it may spend. This one gives each searcher 30 trials. A trial scores one setting on the two **search folds**, May 2009 and June 2009, each trained only on the development calls from the months before it. Two folds per trial means two fits per trial, so 30 trials cost 60 fits for each searcher. The score for a trial is the mean of the two fold ROC AUCs. Each fold is one month, so each fold's ROC AUC is already a within-month score, and the mean weights the two months equally. June has far fewer calls than May, and the mean gives it the same weight anyway. The setting with the best score after the budget is **the winner**.

## A grid of thirty settings {#grid-of-thirty-settings}

A grid tries a fixed list of settings, one after another. This grid crosses three learning rates (0.03, 0.1 and 0.3), two leaf limits (8 and 31) and five minimum leaf sizes (10, 40, 100, 200 and 400). That makes thirty settings. The iteration count is fixed at 100 and the l2 penalty at 0.0. The grid is a different space from the previous section's: it has fewer values per setting, it fixes two settings, and two of its values, 400 rows per leaf and an l2 penalty of 0.0, lie outside the ranges in the table.

Each setting costs two fits on the search folds, so the grid's thirty settings cost sixty fits. The best score is reported as the search goes, after ten, twenty and thirty settings.

[Example: grid-budgets](../examples/grid-budgets.py)

The output lists the best mean search-fold ROC AUC after each budget, with the fit count at that point. The first line reads {{out:grid-budgets:grid, best of 10 settings (mean search-fold ROC AUC)}}, which is the best of the first ten settings and the fits spent so far. The best after twenty settings is the same score, {{out:grid-budgets:grid, best of 20 settings (mean search-fold ROC AUC)}}, and after all thirty it is {{out:grid-budgets:grid, best of 30 settings (mean search-fold ROC AUC)}}. The search found its best setting within the first ten it tried, and the next twenty added nothing to it.

That flat curve is the thing to remember from the grid. It says that on these two months, a grid of thirty settings reached its best early, and that more of the same grid would not have helped. It does not say that ten settings are enough in general. The grid tried one order of settings, and a different order could have reached the same best later or missed it.

## Random search with the same budget {#random-search-same-budget}

**Random search** is a way to choose a model's settings: try combinations drawn at random from the allowed ranges and keep the one that scores best. With several numeric settings, it tests more different values of each than a grid with the same number of trials. A grid tests a few values of each setting, and many of its trials repeat a value that matters little. Bergstra and Bengio (2012) argue that random trials use a fixed budget better than trials on a grid for hyperparameter optimisation, in [their paper](https://www.jmlr.org/papers/v13/bergstra12a.html). The book checks the claim only on its own data, with one seed.

The random search draws thirty settings from the space in the previous section, with a generator seeded the same way every run, and scores them in the order it drew them. It spends the same sixty fits as the grid.

[Example: random-budgets](../examples/random-budgets.py)

The output repeats the grid's three lines. After ten settings the best mean search-fold ROC AUC is {{out:random-budgets:random search, best of 10 settings (mean search-fold ROC AUC)}}. After twenty it is {{out:random-budgets:random search, best of 20 settings (mean search-fold ROC AUC)}}, and after thirty it is {{out:random-budgets:random search, best of 30 settings (mean search-fold ROC AUC)}}. So the random search improves through all thirty settings, and it ends at {{out:random-budgets:random search, best of 30 settings (mean search-fold ROC AUC)}}, slightly below the grid's {{out:grid-budgets:grid, best of 30 settings (mean search-fold ROC AUC)}}.

On this data the random search did not show the advantage that Bergstra and Bengio argue for, and this run cannot show the opposite either. The gaps between the two curves come from one seed, two folds and thirty trials, with no interval, and a different seed could move them either way. That caveat holds for every comparison of searchers in this chapter. The chapter does not rank the searchers, and the next section adds a third.

## Bayesian search with TPE {#bayesian-search-with-tpe}

The third searcher uses **Bayesian optimisation (TPE)**. TPE, short for tree-structured Parzen estimator, is a way to choose a model's settings by learning from the ones already tried. It works out how the settings that scored well differ from the rest, and next tries some that resemble them. It is a kind of Bayesian optimisation. A random search or a grid ignores the scores it has already seen. Bergstra and colleagues (2011) describe sequential methods of this kind, built on the expected improvement criterion, in [their paper on hyperparameter algorithms](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization). The book uses the TPE sampler in Optuna, at version {{version:optuna}}.

The study is set to ten startup trials and is seeded, so its trial values repeat from run to run in one process. Optuna's [FAQ on reproducible results](https://optuna.readthedocs.io/en/stable/faq.html) says that a fixed seed makes the suggested parameters reproducible, and it recommends running a study sequentially if you want to reproduce its results. The search here runs sequentially, one trial at a time, in one process. The objective must be deterministic too, as the FAQ also warns, and here it is: `make_hgb()` fixes its random state and turns early stopping off, so the same setting always gets the same score. With a fixed seed, a sequential run and a deterministic objective, the trial values repeat.

[Example: tpe-budgets](../examples/tpe-budgets.py)

Thirty trials run under the same two-fold objective, and the output has the same three lines. The best mean search-fold ROC AUC after ten trials is {{out:tpe-budgets:TPE, best of 10 settings (mean search-fold ROC AUC)}}, and after thirty it is {{out:tpe-budgets:TPE, best of 30 settings (mean search-fold ROC AUC)}}. The curve is flat, as the grid's was. The best setting came early because TPE's model did not propose it. Counting trials from 1, the best is trial {{out:tpe-budgets:best trial, counted from 1}}. Asked whether it was one of the ten random startup trials, which are drawn before the model has any scores to learn from, the output answers {{out:tpe-budgets:best trial was a random startup trial}}. The best of the twenty trials that the model did propose is {{out:tpe-budgets:best TPE-proposed score (trials 11 to 30, counted from 1)}}, below that startup trial. The winner's settings are {{out:tpe-budgets:best settings}}.

After sixty fits the three lines read {{out:tpe-budgets:TPE, best of 30 settings (mean search-fold ROC AUC)}} for TPE, {{out:grid-budgets:grid, best of 30 settings (mean search-fold ROC AUC)}} for the grid and {{out:random-budgets:random search, best of 30 settings (mean search-fold ROC AUC)}} for the random search. TPE's is the highest, but it came from a random startup trial, and the trials that its model proposed peaked below the other two searchers' bests. As with [the random search](#random-search-same-budget), one run does not rank the searchers. The claim this section supports is narrower: TPE with this budget found a best setting, and the later sections compare that setting with the defaults and with the logistic regression. This section does not show that TPE is the better way to search.

## The best score is optimistic {#the-best-score-is-optimistic}

The **winner's curse** is the tendency of the best of many measured results to look better than it is, because the one that came out on top was probably also helped by luck. Measured again on new data, it tends to do worse. In a search, its size is the amount by which the best score overstates the chosen setting's score on new calls. The search picked the winner for scoring well on the search folds, and some of that score is luck on those two months. Cawley and Talbot (2010) show that choosing a model by its fit on the same data, and then reporting its score on that data, biases the score upward. [Their paper](https://www.jmlr.org/papers/v11/cawley10a.html) is the source for the principle. The book takes no size for the bias from it.

The only honest test is calls the search never scored. This chapter has two sets of them. The **unused months** are March and April 2009, two forward folds that the search never scored. The **later calls**, July 2009 to November 2010, are a further set that nothing in the chapter tunes on. The example in this section measures the curse on the unused months, and it reads the later calls once, as this chapter's final claim.

The code repeats the TPE search from the [previous section](#bayesian-search-with-tpe), which costs 60 fits, and scores two settings on the search folds and on the unused months: the winner, and `make_hgb()` with its default settings. The defaults were never chosen, so their score falls only by whatever the two months themselves do. Comparing the two gaps separates the shift that both settings share between the month pairs from the part that the search added. Each gap is the search-fold score minus the unused-month score, and the curse measure is the winner's gap minus the defaults' gap.

Every interval in the comparison examples comes from {{out:winners-curse:bootstrap resamples per interval}} bootstrap resamples, the count printed on each example's first line. The intervals are [bootstrap intervals as chapter 2 defines them](#a-score-with-an-interval), and the differences are [paired comparisons on the same calls](#compare-on-the-same-calls).

[Example: winners-curse](../examples/winners-curse.py)

The first lines are the search-fold means. The winner scores {{out:winners-curse:winner, mean search-fold ROC AUC}} and the defaults score {{out:winners-curse:defaults, mean search-fold ROC AUC}}. These means give each month equal weight, as the search does.

The gaps come next. The winner's gap between search and unused months is {{out:winners-curse:winner, search minus unused months}}, and the defaults' gap is {{out:winners-curse:defaults, search minus unused months}}. The curse measure, the difference of those two gaps, is {{out:winners-curse:curse measure, winner's gap minus defaults' gap}}.

The measure points the way the curse predicts. The winner's score falls between its search months and the unused months, and the defaults' score does not. Its interval includes 0, though, so this data cannot establish that the search inflated the winner's score, let alone by how much. The output's scope line says what the interval covers: {{out:winners-curse:scope of the curse interval}}. A second search or a second seed would add a spread of its own, so the real uncertainty is likely wider than the interval. The unused-month means behind the gaps are not printed. Each one is the search-fold mean minus its gap.

The unused-month lines weight each month by its number of calls, as the forward score does, so they are not the equal-month means behind the gaps. The winner scores {{out:winners-curse:winner, unused months 2009-03 and 2009-04, within-month ROC AUC}} on those calls, and the defaults score {{out:winners-curse:defaults, same months, within-month ROC AUC}}. The two scores sit side by side with overlapping intervals. The lift that [what tuning buys](#what-tuning-buys) measures on the search months does not appear here, where the tuned and default settings score almost the same.

The chapter's question is which model to carry forward, and the unused months answer it. The logistic regression is scored on the same months. The final model, whose penalty `alpha` is 10,000, scores {{out:winners-curse:final logistic regression, same months, within-month ROC AUC}}. The same model with `alpha` 1.0 scores {{out:winners-curse:logistic regression, alpha 1.0 (not chosen on these calls), same months, within-month ROC AUC}}. The penalty of 10,000 was chosen on calls that include the unused months, so the final model is not unselected there. The output gives that caveat a line of its own. The `alpha` 1.0 model's penalty was chosen on none of these calls, so it is the check on that choice.

Against the final logistic regression, the winner's paired difference on the unused months is {{out:winners-curse:winner minus final logistic regression, unused months}}, and the verdict is established. Against the `alpha` 1.0 model it is {{out:winners-curse:winner minus logistic regression, alpha 1.0 (not chosen on these calls), unused months}}, also established. The first difference is not a measure of the winner's shortfall. The final model's penalty was chosen on calls that include these months, so its score here may carry a winner's curse of its own. The `alpha` 1.0 difference is free of that choice, and it is established too, so the decision does not rest on the penalty. On the months the search never scored, the winner trails both logistic regressions.

The last lines apply the carry-forward rule and print its answer: {{out:winners-curse:carried model}}. The rule is stated in the last section of this chapter.

The later calls come last, and they are printed once. The winner refitted on all development calls scores {{out:winners-curse:later calls, winner refitted on all development calls (not like-for-like with the search means)}}. The final logistic regression, refitted the same way, scores {{out:winners-curse:later calls, final logistic regression refitted on all development calls}}, and the `alpha` 1.0 model scores {{out:winners-curse:later calls, logistic regression, alpha 1.0 (not chosen on these calls), refitted on all development calls}}. These are within-month scores on a later stretch of time, so they do not compare with the search means.

On the later calls, the winner minus the final logistic regression is {{out:winners-curse:later calls, winner minus final logistic regression}}, which is no difference that this data can show. The winner minus the `alpha` 1.0 model is {{out:winners-curse:later calls, winner minus logistic regression, alpha 1.0 (not chosen on these calls)}}, established. So on the later calls the `alpha` 1.0 logistic regression is again ahead of the winner, with an established difference, and against the final logistic regression the difference is not established, so a tie goes to the simpler model. The rule reads only the unused months, because the book scores the later calls once, after the choice ([chapter 3](#choose-on-folds-score-once)).

## What tuning buys {#what-tuning-buys}

The [previous section](#the-best-score-is-optimistic) measured the gap between a setting's search-fold score and its unused-month score. This section measures what the search bought in the first place, on the search folds. It compares `make_hgb()` with its default settings, the winner of the TPE search, and the final logistic regression, all scored on the search months. The code reruns the TPE search for the winner, so it spends 60 fits there, plus 2 each for the defaults, the final logistic regression and the `alpha` 1.0 model, {{out:defaults-against-tuned:fits, whole example}} in all.

[Example: defaults-against-tuned](../examples/defaults-against-tuned.py)

The scores here are call-weighted within-month ROC AUC, the forward score the book uses from [chapter 3](#forward-folds-by-month) on. The [previous section](#the-best-score-is-optimistic)'s search-fold means weight the two months equally, as the search objective does. The two averages come from the same two months. The defaults score {{out:defaults-against-tuned:defaults, within-month ROC AUC on the search months}} on this measure, and {{out:winners-curse:defaults, mean search-fold ROC AUC}} as a search-fold mean in the previous section. The difference between those two numbers comes from the weighting, not from a different model. On this measure the tuned setting scores {{out:defaults-against-tuned:tuned, within-month ROC AUC on the search months}}, and the final logistic regression scores {{out:defaults-against-tuned:final logistic regression, within-month ROC AUC on the search months}}.

Tuning moved boosting up on these months. The paired difference, tuned minus defaults, is {{out:defaults-against-tuned:tuned minus defaults}}, and it is established: the interval does not reach zero. That is the search at its best, on the folds that the setting was chosen on. On the unused months, the winner and the defaults score level ([the previous section](#the-best-score-is-optimistic)), so the lift did not carry to months that the search never scored. The winner's curse predicts that a gain measured there is the most inflated, which is why the unused months, in the [previous section](#the-best-score-is-optimistic), settle what to carry forward.

The tuned setting does not beat the logistic regression even on the months that tuned it. Tuned minus the final logistic regression is {{out:defaults-against-tuned:tuned minus final logistic regression}}, established in the logistic regression's favour, though that model's penalty was also chosen on calls that include these months. Against the `alpha` 1.0 model, whose penalty was chosen on none of these calls, the difference is {{out:defaults-against-tuned:tuned minus logistic regression, alpha 1.0 (not chosen on these calls)}}, which is no difference that this data can show. Under this chapter's rule, a tie goes to the simpler model.

So tuning lifted boosting by an established margin on these months, and the lifted boosting still ranks no higher than the logistic regression on the months that tuned it. The result that matters for the decision comes from the [previous section](#the-best-score-is-optimistic), on months the search never scored.

## What goes wrong when tuning {#tune-what-goes-wrong}

Four things go wrong when a search is run this way, and the chapter's decisions follow from them.

The search uses two of the four forward folds, May and June 2009. The other two, March and April, are the unused months, and the search never scores them. That split is the point of the design, and it costs something: the search judges every setting on two months only, so a setting that suits those two months may suit the next ones less. The objective weights the two months equally, so the smaller June fold counts for as much as May. A reader should know that choice was made.

The budget of thirty trials is small. In these runs the grid and TPE found their best within the first ten settings, and the random search was still improving at thirty. With one seed per searcher, a larger budget or another seed could still find a better setting. The search cannot promise the best setting in its space, only the best it saw.

The winner's curse is a bias, not a fault of one search. Any search that picks the best of many settings on the same months, and reports that best score as the model's score, carries it. The fix is not a different searcher. It is scoring the winner on calls the search never scored, and reading the gap.

The last failure is the one that changes the model. A search tuned on one set of months and judged on those months will tend to look better than it is. Whether boosting should be carried forward is a question for the unused months, and the later calls are read only once, after the decision is made.

So the decision follows: on this data the winner does not beat the logistic regression on the unused months. The paired difference is negative and established against both the final model and the `alpha` 1.0 model, so the rule carries the logistic regression, and `winners-curse` prints that as the carried model. Chapters 8 to 10 use that model, the final logistic regression. Where they show a tree model, it is `make_hgb()` with the settings from chapter 6, never the search's winner, because each of those examples would otherwise rerun a sixty-fit search.

The chapter's result is plain. Tuning lifted boosting on the months that it searched, by an established difference, and not on the two months that it never scored, where the winner and the defaults score level. The winner's score fell further than the defaults' between those months, as the winner's curse predicts, but the interval for that measure includes 0. The tuned model beats the logistic regression nowhere. It trails both logistic regressions on the unused months. Where the difference is not established, against the `alpha` 1.0 model on the search months and against the final model on the later calls, the rule's tie goes to the simpler model. A search can make boosting better on the months it sees and still not make it the model to use here.

Decisions made in this chapter:

- The search tunes on May and June 2009 and scores the winner on March and April 2009, which the search never scored.
- Each searcher gets a budget of thirty trials, which is sixty fits, and the objective weights its two months equally.
- The logistic regression is carried forward, because the winner does not beat it on the unused months by an established difference, and does not beat the `alpha` 1.0 version either, whose penalty was chosen on none of those calls.
- The later calls are scored once, here, and they do not choose the model.

**Working rule:** Carry the simpler model unless the search's winner beats it by an established paired difference on months that the search never scored. If the simpler model's own settings were chosen on those months, as the logistic regression's penalty was here, require the winner to beat an unselected version of it as well, such as the `alpha` 1.0 row. A tie carries the simpler model, which the team can read. Score the later calls once, after the choice, and never use them to make it.

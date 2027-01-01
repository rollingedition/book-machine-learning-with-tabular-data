---
chapter_id: validate-the-way-it-is-used
---

# Validate the way the model will be used

By the end of this chapter you can split the development calls so that each validation model sees only what the team's model would have seen when it is used, and you can score it the way the team ranks, inside each month, with the number of folds and the spread between them.

Chapter 2's scores all came from one split, and a shuffled split would score higher still. The team asks which clients to call next month, so a model that answers must be judged on calls it could not have learned from. A split that shuffles the development calls breaks that rule. It lets a model study the very months it is graded on, and the team needs a split that hands each model only what it would have had.

So this chapter builds that split, the forward folds, with the shared code in `lib.splits` that draws them, and the score that the rest of the book reports on them. It also explains why the shuffled split reads high, and why its number should not be the one the team relies on.

## Random folds score higher {#random-folds}

Shuffled folds score chapter 1's model far higher than its [next-months test](#score-the-next-months) did. This section says why that should worry the team.

**Cross-validation** is a way to estimate how well a model will do on new data. In its usual form, it splits the data into parts, trains on all but one, scores the part left out, repeats for each part and averages the scores. Each part is called a fold, and in this form, k-fold cross-validation, every call is scored in exactly one fold. [Forward folds](#forward-folds-by-month) are another form: they train only on earlier months, and they validate only the months from March to June 2009.

The splits here are five stratified random folds, written `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`. Stratified folds are the parts of a dataset used in cross-validation, split so that each has about the same share of every class as the whole. This matters when one class is rare and a random split could leave a fold with almost none. Here the rare class is the subscribers. scikit-learn's [StratifiedKFold page](https://scikit-learn.org/1.10/modules/generated/sklearn.model_selection.StratifiedKFold.html) says the folds preserve the percentage of samples for each class. Shuffling mixes the rows before they are cut, so every fold's validation calls come from every month. The `random_state` fixes the shuffle, so the same folds come back on every run.

Each fold has a training set and a validation set. A **training set** is the part of a dataset that a model learns from. The rows used to tune and test the model are kept out of it, because a model can do well on rows it has already seen and badly on new ones. A **validation set** is the part of a dataset kept out of training and used to compare models and choose settings. Because choices are made on it, its score tends to be optimistic, so a separate test set gives the final result. In cross-validation each fold is the validation set in turn. Here the training set is four fifths of the development calls, and the validation set is the other fifth. The book's final results come from [the later calls](#choose-on-folds-score-once), and [chapter 7](#the-best-score-is-optimistic) takes up the optimism.

The trouble is what the training set holds. Because the rows were shuffled, a fold's training calls come from the same months as its validation calls. The model can learn those months' economic readings and their subscription rates, and then it is scored on calls from those same months. The team's model never has that. Its training stops before the month it ranks.

For the random folds, the five fold [ROC AUC](#rank-with-roc-auc) scores average {{out:four-ways-to-split:random within-fold ROC AUC}}, each weighted by its calls, and run from {{out:four-ways-to-split:random range of fold ROC AUCs}}. Chapter 1's next-months test scored its model at {{out:first-model-next-months:model ROC AUC, test}} on {{out:first-model-next-months:test calls (March to June 2009)}} calls, from one model trained on the 2008 calls alone.

Those numbers do not measure the same thing, so the gap between them does not measure one thing either. The random folds' score averages five models, each trained on shuffled development calls. The next-months score comes from one model on a fixed later period. The two also score different sets of calls. Chapter 1's score is also pooled. It ranks the four test months in one list, which served as a rough first measure, and a later section of this chapter shows what that pooling mixes in. Say which score you are quoting every time you quote one.

## Each month leaves its own fingerprint {#why-months-leak}

Four of the economic columns take one value for every call in a month, so their combination identifies the month. The file has no year, and chapter 1 [rebuilt the months from row order](#rebuild-months-from-row-order). The columns are national indicators: the employment variation rate, the consumer price index, the consumer confidence index and the number of employed. Within a month they hold still, and from one month to the next their combination differs.

A model reads that fingerprint like any other column. **Distribution shift** is a change between the data that a model learned from and the data it is used on: in the inputs, in how common an outcome is, or in how the outcome depends on the inputs. Scores from the old data may then no longer hold. Here the shift is between months, and a shuffled fold removes it: its training and validation calls come from the same months, so its score never meets the change from one month to the next that the team's model meets. A month's fingerprint and its subscription rate sit in the training rows and in the validation rows at once, so the model can learn the month instead of the pattern that holds across months.

[Example: month-fingerprint](../examples/month-fingerprint.py)

Run it to see whether the fingerprint holds for every development month, and which months the calls actually fall in. The development calls fall in {{out:month-fingerprint:development months}} months, not the fourteen from May 2008 to June 2009. There are no calls in September 2008, January 2009 or February 2009. October 2008 has {{out:month-fingerprint:calls in 2008-10}} calls and December 2008 has {{out:month-fingerprint:calls in 2008-12}}, so both are nearly empty.

The fingerprint holds for every month: the four columns make {{out:month-fingerprint:combinations of the four columns}} combinations, one for each month, and {{out:month-fingerprint:months sharing a combination}} months share a combination.

The fifth economic column, the three-month Euribor rate, changes within a month, so with it the fingerprint would split each month into several pieces. The example leaves it out for that reason. Its values also move within a month: one month alone has {{out:month-fingerprint:most distinct euribor3m values in one month}} distinct values of it.

March and April never occur in the 2008 calls. The `month` column holds the calendar month of each call, and the 2008 calls run from May to December, so the March and April codes appear only in 2009. Chapter 1's next-months test had {{out:first-model-next-months:test calls in months absent from training}} calls in those two months, out of its {{out:first-model-next-months:test calls (March to June 2009)}}, and its model read their month value as missing, the way it reads a blank cell.

This matters for the March and April folds, whose validation calls carry a level that their training sets never had. It does not show up as a lower score. The March fold scores {{out:fold-spread:fold 1 ROC AUC}} and the April fold {{out:fold-spread:fold 2 ROC AUC}}. The May fold, whose training set does include the calls of May 2008, scores {{out:fold-spread:fold 3 ROC AUC}}. This chapter does not claim that the unseen level lowers any fold's score, and the example does not isolate its effect. The fingerprint returns in [chapter 4](#train-rows-against-later-rows), where a classifier tries to tell the development calls from the later calls, and the economic columns lead its list.

## Validate each month on the months before it {#forward-folds-by-month}

The fix is to change which rows each model trains on, so that the model knows only what the team's model would know. In this book, **forward folds** are a form of cross-validation for data with a time order: each fold trains only on earlier rows and validates on the period that follows. This keeps the future out of training, as it will be in real use. Here the period is a month, so each month is validated on a model trained only on the months before it.

There are four validation months, March to June 2009. Fold 1 validates on March and trains on every development call before March, which is the 2008 calls. Fold 2 validates on April and trains on the 2008 calls and March. Fold 3 validates on May and trains on everything before May, and fold 4 validates on June and trains on everything before June. Fold 1's training set holds {{out:splits-by-hand:fold 1 training calls}} calls from {{out:splits-by-hand:fold 1 training months}} months. The training sets grow, and no training set ever contains the month it validates or any month after it.

This is how the team's model is used. When it ranks next month's calls, it has seen the months before that month and nothing after. A forward fold's model knows what the team's model would have known, and that holds whatever number the fold prints. It is the reason this book validates on forward folds, and the rest of the chapter takes it as settled.

The design has a cost, which the team should see before it reads a score. The first fold trains only on the 2008 calls, so by design its model has less data than any other fold's, and it scores only {{out:splits-by-hand:fold 1 validation calls}} calls. The development calls have {{out:month-fingerprint:development months}} months with calls rather than fourteen, as the [fingerprint section](#why-months-leak) showed, so the first fold trains on {{out:splits-by-hand:fold 1 training months}} months, not eight. [Chapter 7](#settings-that-matter) searches its settings on two of these four folds, May and June 2009, to keep each search to two fits per trial.

Each fold's validation calls are then gathered into one set of predictions. Each of the {{out:fold-spread:forward calls}} **forward calls**, March to June 2009, has one prediction from a model trained before its month. These are the calls that chapter 1's next-months test scored all at once.

Pooling mixes months whose base rates differ. The subscribed share is {{out:fold-spread:fold 1 base rate}} in March, {{out:fold-spread:fold 2 base rate}} in April, {{out:fold-spread:fold 3 base rate}} in May and {{out:fold-spread:fold 4 base rate}} in June. So the pooled ROC AUC also ranks calls of one month against calls of another, which a team ranking one month's list never does.

Consider a score that gives every call in a month the same prediction, the month's average. It ranks nobody inside a month. Would its pooled ROC AUC sit below the model's or above it?

Pooling lifts the score above every month's own. The pooled ROC AUC of the forward calls is {{out:fold-spread:forward pooled ROC AUC}}, and the four folds' own scores run from {{out:four-ways-to-split:forward range of fold ROC AUCs}}. A score built from the month alone shows where the lift comes from: give every call its month's average prediction, and it ranks nobody inside a month, yet its pooled ROC AUC is {{out:fold-spread:month-average reference, pooled ROC AUC}}, against {{out:fold-spread:month-average reference, within-month ROC AUC}} within a month.

So the ranking has to be scored inside each month. In this book, **within-month ROC AUC** is how well a model ranks cases against others from the same month, averaged over the months with each weighted by its number of cases. It leaves out the credit that ordinary ROC AUC gives a model for telling good months from bad ones. Written as a formula, it is the sum over months of each month's calls times its ROC AUC, divided by all the calls. `within_month` in `lib.metrics` computes it. The within-month ROC AUC on the forward folds ({{out:fold-spread:forward calls}} calls) is {{out:fold-spread:forward within-month ROC AUC}}, with a 95% interval of {{out:fold-spread:forward within-month interval}} from a bootstrap that resamples calls inside each month, as [chapter 2](#a-score-with-an-interval) explained.

That score has a short name from here on. The **forward score** is this book's name for how well a model ranks cases within a month (ROC AUC), when each month is scored by a model trained only on the months before it and the months' scores are averaged, each weighted by its number of cases. In this chapter's terms, it is the within-month ROC AUC on the forward folds.

## Write the folds out by hand {#write-the-splits-by-hand}

A forward fold needs no library. It needs the month of each call and one rule: a fold's training rows are the rows in earlier months. `forward_folds` in `lib.splits` is that rule, written once.

[Example: splits-by-hand](../examples/splits-by-hand.py)

The printed lines give each fold's validation month, its validation calls, its training calls and the number of months it trains on, so you can set them against the training counts in [the forward-folds section](#forward-folds-by-month).

The second check puts a library splitter beside a rule written by hand. It uses `GroupKFold(n_splits=5)`, scikit-learn's splitter for whole groups. Its [page](https://scikit-learn.org/1.10/modules/generated/sklearn.model_selection.GroupKFold.html) says each group appears in exactly one test set. The example writes an assignment out by hand: take the months largest first, and give each to the fold with the fewest calls so far. It compares the hand version with scikit-learn's assignment for each of the {{out:splits-by-hand:grouped check calls}} calls, and {{out:splits-by-hand:calls in a different fold from GroupKFold}} calls land in a different fold.

The zero is what makes the rule trustworthy. A reader who wants to know which months a grouped fold holds can read the rule instead of the library, and the check shows that the library follows it on these calls. Writing the rule out also shows which choices the splitter makes itself: the order in which whole months are placed, and the fold each one lands in, come from each month's number of calls under the library's rule, never from when the month fell.

## Score four ways of splitting the same calls {#four-schemes-on-development}

The same model, `make_hgb()` on the 19 features without `duration`, scores differently under four ways of splitting the development calls. [Chapter 1](#drop-duration) left `duration` out because it is known only after a call, and the same reason keeps it out here. The table gives each scheme's folds, the calls it validates, and two readings of its fold scores: their range and their within-fold ROC AUC. **Within-fold ROC AUC** is how well a model ranks positives above negatives, measured inside each cross-validation fold and then averaged. Unlike one score over pooled predictions, it never compares a score from one fold's model with a score from another's. The average here weights each fold by its calls. A forward fold is one month, so the forward folds' within-fold ROC AUC is the forward score.

| Scheme | Folds | Calls validated | Within-fold ROC AUC | Range of fold ROC AUCs |
| --- | --- | --- | --- | --- |
| Random stratified, shuffled | {{out:four-ways-to-split:random folds}} | {{out:four-ways-to-split:random calls validated}} | {{out:four-ways-to-split:random within-fold ROC AUC}} | {{out:four-ways-to-split:random range of fold ROC AUCs}} |
| Grouped by month | {{out:four-ways-to-split:grouped folds}} | {{out:four-ways-to-split:grouped calls validated}} | {{out:four-ways-to-split:grouped within-fold ROC AUC}} | {{out:four-ways-to-split:grouped range of fold ROC AUCs}} |
| Row-order, cut by position | {{out:four-ways-to-split:row-order folds}} | {{out:four-ways-to-split:row-order calls validated}} | {{out:four-ways-to-split:row-order within-fold ROC AUC}} | {{out:four-ways-to-split:row-order range of fold ROC AUCs}} |
| Forward by month | {{out:four-ways-to-split:forward folds}} | {{out:four-ways-to-split:forward calls validated}} | {{out:four-ways-to-split:forward within-fold ROC AUC}} | {{out:four-ways-to-split:forward range of fold ROC AUCs}} |

[Example: four-ways-to-split](../examples/four-ways-to-split.py)

Each scheme fits the model once per fold, eighteen fits in all, and every number in the table is one of the example's printed lines. Its last line is the forward calls' pooled ROC AUC, printed only to show that it is not the forward score.

Holding each month out whole moves the within-fold ROC AUC from {{out:four-ways-to-split:random within-fold ROC AUC}} to {{out:four-ways-to-split:grouped within-fold ROC AUC}}. On these calls, that is the measured difference between the two schemes, and what each fold's model holds accounts for much of it: random folds train on the months they validate, and grouped folds do not. The comparison is not quite like with like. Each random fold holds calls from every month, and a grouped fold can hold several whole months, so their within-fold ROC AUCs still rank one month's calls against another's. Only forward folds are scored one month at a time. Grouped folds still train on later months, though, and forward folds never do. Their within-fold ROC AUCs, {{out:four-ways-to-split:grouped within-fold ROC AUC}} and {{out:four-ways-to-split:forward within-fold ROC AUC}}, are close, and this comparison does not say why.

Row-order folds fail in a different way. `TimeSeriesSplit` cuts the file by position, so a boundary can fall inside a month. scikit-learn's [TimeSeriesSplit page](https://scikit-learn.org/1.10/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) describes each split as training on the first blocks of rows and validating on the next, and it assumes the samples are equally spaced, but the months here hold from {{out:month-fingerprint:calls in 2008-12}} to {{out:month-fingerprint:calls in 2008-05}} calls.

Every cut falls inside a month. The first split's training rows end in {{out:four-ways-to-split:row-order split 1 last training month}}, and {{out:four-ways-to-split:row-order split 1 validation calls in that month}} of its validation calls come from that same month. The other three cuts print the same. Its within-fold ROC AUC is {{out:four-ways-to-split:row-order within-fold ROC AUC}}, and it validates only {{out:four-ways-to-split:row-order calls validated}} calls because the first block is never validated.

The four within-fold ROC AUCs run from {{out:four-ways-to-split:row-order within-fold ROC AUC}} to {{out:four-ways-to-split:random within-fold ROC AUC}}. That is a far wider range than the spread across the four forward folds, {{out:fold-spread:spread}}, which the [next section](#folds-and-spread) reads one fold at a time. The choice of validation scheme rests on what each fold's model knows. This table does not settle it by the size of a score.

## Read each fold with its own interval {#folds-and-spread}

Each forward fold is a different month with a different number of calls, so each gets its own score and interval. Each fold is one month, so its ROC AUC is that month's within-month score, and the [forward score](#forward-folds-by-month) is the four averaged, each weighted by its calls.

| Validation month | Calls | Base rate | ROC AUC | Interval |
| --- | --- | --- | --- | --- |
| March 2009 | {{out:fold-spread:fold 1 calls}} | {{out:fold-spread:fold 1 base rate}} | {{out:fold-spread:fold 1 ROC AUC}} | {{out:fold-spread:fold 1 interval}} |
| April 2009 | {{out:fold-spread:fold 2 calls}} | {{out:fold-spread:fold 2 base rate}} | {{out:fold-spread:fold 2 ROC AUC}} | {{out:fold-spread:fold 2 interval}} |
| May 2009 | {{out:fold-spread:fold 3 calls}} | {{out:fold-spread:fold 3 base rate}} | {{out:fold-spread:fold 3 ROC AUC}} | {{out:fold-spread:fold 3 interval}} |
| June 2009 | {{out:fold-spread:fold 4 calls}} | {{out:fold-spread:fold 4 base rate}} | {{out:fold-spread:fold 4 ROC AUC}} | {{out:fold-spread:fold 4 interval}} |

[Example: fold-spread](../examples/fold-spread.py)

Each forward fold prints its score beside its count and interval, and the spread across the four folds. Each interval is a bootstrap over that fold's own calls. The March interval is the widest, {{out:fold-spread:fold 1 interval width}} wide, because it resamples only {{out:fold-spread:fold 1 calls}} calls. The table gives the other three.

The spread is {{out:fold-spread:spread}}, the highest fold score minus the lowest: June at {{out:fold-spread:fold 4 ROC AUC}} against May at {{out:fold-spread:fold 3 ROC AUC}}. A spread says how much the folds disagree with one another. It is not an interval, and it does not say how far the forward score could move on other calls. Each fold's interval does that for its month, and the forward score has its own.

**Working rule:** When the team ranks each new batch of rows on its own, as it ranks next month's calls, validate on forward folds, score the ranking inside each batch and average the batches weighted by their rows, and report that score with its fold count, the spread across the folds and its interval. Score all the batches at once only when the team ranks them in one list, or when the score is about the size of probabilities rather than their order.

## Choose on the folds, then score the later calls once {#choose-on-folds-score-once}

The later calls are the one set of calls that no choice in this chapter has used. They run from July 2009 to November 2010, {{out:load-calls:calls, later}} calls in all, and they are held out. They are a [held-out set](#score-the-next-months).

They also differ from the development calls. The later calls subscribe at {{out:schemes-against-later-months:later base rate}}, against {{out:load-calls:base rate, development}} in the development calls. What a moved base rate does to a model's probabilities is taken up in [chapter 8](#base-rate-moves), so this section stops at the score.

One model gives the later score for all four schemes: `make_hgb()` trained on all the development calls, which is the fit that any of them would hand over.

[Example: schemes-against-later-months](../examples/schemes-against-later-months.py)

The later calls are scored as the forward folds are, inside each month: their within-month ROC AUC is {{out:schemes-against-later-months:later within-month ROC AUC}} (95% interval {{out:schemes-against-later-months:later within-month interval}}; {{out:load-calls:calls, later}} calls). Pooled over all of them it is {{out:schemes-against-later-months:later pooled ROC AUC}}, so pooling barely moves it.

![Four points for the validation schemes' within-fold ROC AUCs and a dashed line for the later calls' within-month ROC AUC; one point lies above the line and three below it](../examples/figures/four-schemes.svg "Each scheme's within-fold ROC AUC as a point, and the later calls' within-month ROC AUC as a dashed line")

{{fig:four-schemes}} draws each scheme's within-fold ROC AUC as a point and the later calls' within-month ROC AUC as the dashed line. Only the random folds' point, {{out:schemes-against-later-months:random within-fold ROC AUC}}, lies above the line. The grouped, forward and row-order points lie below it, the grouped one nearest.

The gaps that the example prints, the later score minus each scheme's, are {{out:schemes-against-later-months:random later minus within-fold}} for random folds, {{out:schemes-against-later-months:grouped later minus within-fold}} for grouped folds, {{out:schemes-against-later-months:row-order later minus within-fold}} for row-order folds and {{out:schemes-against-later-months:forward later minus within-fold}} for forward folds.

No development scheme forecasts the later calls. Each one estimates development-like months, and the later calls are not like them: they subscribe at {{out:schemes-against-later-months:later base rate}}. The gaps are measured on these calls, and the example does not separate how much of each comes from the later calls being unlike development and how much from the later model's larger training set, all {{out:load-calls:calls, development}} development calls against {{out:splits-by-hand:fold 1 training calls}} to {{out:splits-by-hand:fold 4 training calls}} for the forward folds' models.

It would be tempting to pick the scheme whose within-fold score lands nearest the later score, and this chapter does not do that. The nearest is the random folds' score, the one scheme whose models train on the months they are scored on, and the random folds print no interval, so even that nearness is not shown to exceed resampling noise. Scoring each month on a model trained only on the months before it is the test that matches what the team will do, whatever the later score turns out to be. The case for forward folds rests on what each fold's model may know. A scheme that happened to match the later calls would not have that property any more than one that missed them.

## What goes wrong when validating {#validate-what-goes-wrong}

A validation score can follow every rule in this chapter and still mislead the team about the next batch. The method has limits that a team will meet, and they are listed here with the decisions the chapter made.

Every interval here resamples single calls, inside each month for the forward score, as chapter 2's intervals do. Calls in one month share its economic columns, so calls are not independent of one another, and the intervals treat them as if they were. This is the book's one stated limit on its intervals. Our reading is that the intervals are too narrow as a result, but this chapter does not measure by how much.

A forward fold trains on less data the earlier its month. The March fold trains on {{out:splits-by-hand:fold 1 training calls}} calls, so the early folds measure a model with less history than the one that the team will run later. We read the forward score as understating what a model trained on all the months would do, but no example in this chapter measures that.

A row-order split can cut through a month, so a model is scored on calls from a month it has partly seen, as all four of `TimeSeriesSplit`'s cuts did here. The forward folds never do that, which is why they replace it. The March fold also shows the cost of small folds: its interval is {{out:fold-spread:fold 1 interval width}} wide, and one fold of that size should not carry a decision by itself.

The later calls are one period, July 2009 to November 2010, so the later score is one sample of shift. It says how these models did on that period and on these calls, and it cannot say how much shift the team should expect next time.

The forward score depends on its four months, and the chapter made that choice. The four folds, the forward score and the choice of scheme were all made on the development calls. Another set of validation months would give another number, and the team should keep that in mind when it compares its scores with these.

Time-ordered splits of a series, with the cutoff moved forward at each step, belong to another book: [Time Series Forecasting](https://rollingedition.com/time-series-forecasting/backtest-without-looking-ahead#roll-the-cutoff-forward) covers backtests over series. This book's forward folds split independent rows by month, and they are not a backtest.

The decisions this chapter made are these:

- Validate on the four forward folds, March to June 2009, and not on random or grouped folds.
- Report the forward score as the within-month ROC AUC of the {{out:four-ways-to-split:forward calls validated}} forward calls, with its interval, the fold count and the spread. Quote a pooled ROC AUC only to show what pooling mixes.
- Choose the validation scheme by what each fold's model may know, not by any scheme's score, and not from the later calls.
- Score the later calls once, in the last example of this chapter, and report the gap to each scheme without ranking the schemes by it.

A validation score is a claim about what its model was allowed to know, and the forward folds make that claim on purpose.

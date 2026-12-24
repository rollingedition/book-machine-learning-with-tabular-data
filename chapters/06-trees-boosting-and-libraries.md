---
chapter_id: trees-boosting-and-libraries
---

# Grow trees, boost them, and choose a library

By the end of this chapter you can grow a decision tree and a boosting model by hand, check the hand version against the library on a small sample, and compare four boosting libraries with [chapter 5's](#when-a-linear-model-is-enough) linear model on the same [forward folds](#forward-folds-by-month), with the settings that make each run repeatable. The forward score is the within-month ROC AUC on the forward folds (9,249 calls). The two comparisons of [the library section](#four-libraries-same-folds) resample the calls {{out:libraries-on-forward-folds:bootstrap resamples per interval}} times, as [chapter 2](#a-score-with-an-interval) describes; the chapter's other intervals resample them 1,000 times, so that the examples finish in a practical time.

The linear model is the readable one, and on these months it ranks next month's calls better than the boosting model that [chapter 1](#score-the-next-months) used. Chapter 5 measured that lead and found it established. A result like that invites a conclusion about trees, and the conclusion would be premature. The boosting model of chapter 1 was one setting of one library. Trees can do two things the linear model cannot: bend with a column, so that one range of ages can carry a different weight from the next, and read a category as it is, without a code. So this chapter gives trees a fair hearing before anyone sets them aside. It builds one tree and one boosting model in numpy, lets the trees use the encodings and sizes that a careful team would try, compares the libraries on the same folds, and reads every tree row against the logistic regression.

## Find the first split by hand {#one-split-by-hand}

A **decision tree** predicts by asking a sequence of questions, each about one column, and each a split of the rows at one cut. A cut is a value of the column: calls at or below it go to the left branch, and the rest go right. To choose a question, the tree tries every column and every cut, and keeps the split whose two branches score best. A branch scores by the **log loss** of its calls, the measure of [chapter 2](#precision-log-loss-brier) that rewards a probability close to the outcome and punishes a confident miss. The split with the lowest log loss across its two branches wins.

Run once by hand, the search shows its mechanism, which is the point here. Every tree in the chapter is grown one question at a time like this, though the score of a split varies: the trees of the next section and the forest use Gini impurity, scikit-learn's default, which measures how mixed the calls in a branch are, and the boosting trees use the gain of a Newton step, computed from each call's slope and curvature.

[Example: best-first-split](../examples/best-first-split.py)

The search tries every cut of `age`, `campaign` and `euribor3m` over the 2008 calls and keeps the best cut in each column. At three decimal places the three best cuts tie, bringing the log loss from {{out:best-first-split:base log loss, no split}} to {{out:best-first-split:log loss after the chosen cut}}. The tie is broken on the unrounded losses, which picks `euribor3m`, at the cut {{out:best-first-split:chosen cut}}.

Scikit-learn's tree, asked for the same log loss criterion and one question, finds the same column. Its threshold is {{out:best-first-split:scikit-learn threshold (midpoint of the two values around it)}}, halfway between the two values on either side of the cut, where the hand search reports the value on the left. Both send the same calls left, {{out:best-first-split:calls on the left, scikit-learn}} of them, so the two searches agree on the split. That agreement is printed as a check, and it holds.

The gain from one split is small: here it moves the loss only in the third decimal place. A single split is a weak question on its own. A tree is many such questions asked one after another, each on the calls that the one before it left over, and the next section grows one.

## Grow a tree and watch it overfit {#grow-a-tree-and-overfit}

A deeper tree has more questions, and each question has more room to fit the noise in its training calls. **Overfitting** is fitting the training rows so closely, noise included, that the score on new rows falls. The depth of a tree, meaning how many questions can be asked one after another, is the setting that controls this most directly, and the question is where a team should stop.

Trees of depth 1 to 8, grown with scikit-learn's decision tree, are each scored twice: on the calls it was trained on, and on the forward folds. The training score is the ROC AUC of each fit on its own training calls, averaged over the four forward folds. The forward score is the within-month ROC AUC on the 9,249 forward calls. The training score is averaged over the four folds' training calls, so it sits above the forward score even where nothing is overfitted, and the gap between the two curves is not all overfitting. What shows overfitting is the forward curve's fall as the training curve keeps rising.

[Example: depth-against-score](../examples/depth-against-score.py)

The training score rises at every depth. It is {{out:depth-against-score:depth 1, mean ROC AUC on the training calls of the four forward folds}} at depth 1 and {{out:depth-against-score:depth 8, mean ROC AUC on the training calls of the four forward folds}} at depth 8. The forward score does not follow it. At depth 2 it is {{out:depth-against-score:depth 2, within-month ROC AUC on the forward folds}}, the highest on the curve, and at depth 8 it is {{out:depth-against-score:depth 8, within-month ROC AUC on the forward folds}}. The intervals of depths 2 to 7 overlap, so on these calls the forward curve is flat over that range rather than peaked, and no depth is chosen from it here.

{{fig:depth-scores}} draws the two curves against depth. The training curve climbs steadily. The forward curve rises a little, levels off and falls, and that fall is the overfitting the definition describes.

![Two curves against tree depth from 1 to 8: the training score climbs steadily, and the forward score peaks early and then falls.](../examples/figures/depth-scores.svg "Mean ROC AUC on the training calls and within-month ROC AUC on the forward folds, for trees of depth 1 to 8.")

The depth-one tree scores {{out:depth-against-score:depth 1, within-month ROC AUC on the forward folds}} on the forward folds, which is chance, with an interval of no width. Our reading, which this example does not test, is that the single cut sends every call of a validation month to the same side, so every call in that month gets the same score, and a ranking inside a month cannot separate calls that share a score. [Chapter 3](#why-months-leak) showed that the economic columns mark each month, so a cut on them tends to fall between months rather than inside one. A deeper tree can split the calls within a month, and that is what the forward curve measures.

The deepest tree fits the training calls best and scores worst on the forward folds. Each boosting model of the rest of the chapter is a sequence of small trees, each fitted to what the earlier ones missed. Each tree is capped at a number of leaves, not at a depth, and a tree grown leaf by leaf can reach deeper than the depth-8 tree above.

## Forests and native categories {#forests-and-native-categories}

One tree is unstable. A small change in the training calls can move its first question, and everything after that question moves with it. A **random forest** averages many trees, each grown on a bootstrap sample of the rows with a random subset of columns tried at each split. The trees disagree in different ways, and averaging them cancels much of that disagreement.

A tree or a forest can read a categorical column in two ways. The route this book takes is to give each level an integer code. The other is to pass the category itself, and scikit-learn {{version:scikit-learn}} allows that for trees and forests from version 1.10 ([scikit-learn release notes](https://scikit-learn.org/1.10/whats_new/v1.10.html)). The book's forest reads ordinal codes, the encoding [chapter 5](#encodings-for-each-model) found better for the boosting model too. The forest has 100 trees, each leaf holds at least 20 calls, each split tries a random subset of about the square root of the columns, and it runs on one job with a fixed seed, so two runs give the same numbers.

[Example: forest-on-ordinal-codes](../examples/forest-on-ordinal-codes.py)

The forest scores {{out:forest-on-ordinal-codes:random forest, within-month ROC AUC on the forward folds}} on the forward folds. The logistic regression of chapter 5, fitted inside the same example on the same training folds, scores {{out:forest-on-ordinal-codes:final logistic regression, within-month ROC AUC on the forward folds}}. Its interval here uses 1,000 resamples; the comparison table in the library section uses {{out:libraries-on-forward-folds:bootstrap resamples per interval}}, and its reference row reads {{out:tree-rows-against-logistic:logistic regression (reference), within-month ROC AUC on the forward folds}}. The [paired difference](#compare-on-the-same-calls), logistic regression minus forest, is {{out:forest-on-ordinal-codes:difference, logistic regression minus forest}}. The paired interval excludes 0, so on these calls the logistic regression is ahead, and the gap is established.

The forest's settings are the book's defaults, and the example does not search them. The forest is compared here only as it stands.

## Boosting from scratch {#boosting-from-scratch}

A boosting model starts from one flat prediction, the subscribed share of the training calls, and then corrects it. **Gradient boosting** corrects a flat prediction by adding small trees one after another, each fitted to the gradient of the loss of the model so far. The gradient here is the slope of the loss for each call: how much the loss would rise if the call's score rose a little. Each new tree is fitted to the gradient's negative, so each step goes the way that lowers the loss most, and each tree corrects what the model so far gets wrong.

Two settings govern each step. The **learning rate** scales each new tree's contribution to the model, so a small rate takes small steps and needs more trees to reach the same fit. The trees themselves read the numbers in bins. **Histogram binning** sorts a column's values into at most 255 bins before the trees search for cuts, which cuts the number of cuts to try. The scikit-learn model defaults to 255 bins, as its [documentation for the model](https://scikit-learn.org/1.10/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) says.

The step itself is short. Each leaf holds some calls, and its value, the number the tree adds to their scores, is the sum of their slopes divided by the sum of their curvatures, with a small penalty added to the divisor when one is set. For log loss the curvature of a call is its predicted probability times one minus that probability, so the whole step is a sum and a division of numbers the model already has. Fifty rounds run this way, with the learning rate at 0.1, at most 8 leaves and at least 20 calls in a leaf, and no penalty. The same settings go through scikit-learn's histogram model, and the two are compared.

[Example: boosting-by-hand](../examples/boosting-by-hand.py)

The hand version uses only the numeric columns that have fewer than 255 distinct values in the first 2,000 development calls, which are nine. With fewer values than bins, the library's bin edges fall halfway between neighbouring values, and the hand version cuts at the same places, so the two see the same columns in the same bins. At round 50 both give a log loss of {{out:boosting-by-hand:log loss at round 50, by hand}} on the {{out:boosting-by-hand:calls}} calls. The largest difference between their probabilities is {{out:boosting-by-hand:largest difference between the two probabilities}}, and {{out:boosting-by-hand:calls whose probabilities differ at 3 dp}} calls differ at three decimal places.

The match is what chapter 1 asked the reader to take on trust. It holds for these nine numeric columns on these calls. It says nothing about the categories, which the hand version does not read, and that is the question of the next sections.

## Stop boosting on a forward fold {#stop-boosting-on-a-forward-fold}

Boosting can run more rounds than it needs, and after a point each extra tree fits noise. **Early stopping** ends boosting at the round where the score on a set aside for it stopped improving. The set aside is the stopping set, and the round is chosen on it, so the stopping set must not be the calls the score is measured on.

The scikit-learn model turns early stopping on by default when the training set has more than 10,000 rows, and then holds out a random tenth of the rows to set the round. A random tenth mixes the months: some of the stopping rows come from the months the model also trains on, which is the pattern chapter 3 showed to be unsafe. For that reason `make_hgb()` in this book turns early stopping off, and the boosting models of the chapter run a fixed number of rounds. What early stopping does with a single later month as its stopping set is worth seeing before it stays off.

[Example: early-stopping-rounds](../examples/early-stopping-rounds.py)

LightGBM {{version:lightgbm}} is trained on the 2008 calls, {{out:early-stopping-rounds:calls trained on}} of them. Its stopping set is the March 2009 calls, {{out:early-stopping-rounds:calls in the stopping set (March 2009)}} calls, and training stops once the log loss on that set has not improved for 20 rounds, at most 500 rounds in all. The best round is {{out:early-stopping-rounds:best round, stopped at 20 rounds without improvement}}. A second model runs all 500 rounds, so that round 500 can be scored. Both models are scored on April to June 2009, which neither was trained on.

On those months, the model stopped at the best round scores {{out:early-stopping-rounds:within-month ROC AUC on April to June 2009, round 78}}, and the model run to round 500 scores {{out:early-stopping-rounds:within-month ROC AUC on April to June 2009, round 500}}. The early-stopped model, round 78 minus round 500, is ahead by {{out:early-stopping-rounds:difference, round 78 minus round 500}}, an established gap. The interval covers only the April to June calls, because March is the stopping set. Both models are trained on the 2008 calls only, so their scores are not set beside the comparison's scores.

One month of calls is a thin basis for choosing a round, so this chapter does not tune it; the stopping round also says what happened on these months, not what a team should choose for its next one. The fixed 100 rounds of the next sections are a different setting, and the comparison in those sections runs every library at it.

## Four libraries on the same folds {#four-libraries-same-folds}

"Boosting" names a family, and the libraries that implement it grow their trees differently. Scikit-learn's histogram model and LightGBM both grow leaf by leaf, always splitting the leaf whose split reduces the loss most, up to a cap on leaves, and LightGBM's documentation notes that this can overfit when the data are small ([LightGBM features](https://lightgbm.readthedocs.io/en/v4.7.0/Features.html)). XGBoost grows the same way when it is set to `lossguide`, as the book sets it; by default it grows by depth, and it reads a categorical column by testing each level alone against the rest, unless `max_cat_to_onehot` is set so that it partitions the levels into two sets ([XGBoost categorical data](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html)). Each library therefore reads the same categories its own way. Matching settings are the first step toward a fair comparison, but they do not make the models the same.

Every library gets the same columns, 100 rounds at a learning rate of 0.1, and at most 31 leaves. Beyond those, each library keeps settings of its own. Scikit-learn's model and LightGBM add no penalty and need at least 20 calls in a leaf. XGBoost keeps its default penalty of 1 on the size of its leaf values, and it has no minimum count of calls in a leaf: its leaf minimum is a sum of curvatures, each call adding its probability times one minus that probability, and it sorts each column into 256 bins rather than 255. Each library reads the `category` columns as categories, so the comparison uses native categories. The three libraries are scored on the four forward folds, each a month scored by a model trained on the months before it, and the scores are within month, with intervals.

[Example: libraries-on-forward-folds](../examples/libraries-on-forward-folds.py)

The table gives the three scores. Average precision, which [chapter 2](#precision-log-loss-brier) defined, is printed as a second ranking measure.

| Library, native categories | Within-month ROC AUC | Within-month average precision |
| --- | --- | --- |
| HistGradientBoostingClassifier | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, within-month ROC AUC on the forward folds}} | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, within-month average precision on the forward folds}} |
| LightGBM | {{out:libraries-on-forward-folds:LightGBM, within-month ROC AUC on the forward folds}} | {{out:libraries-on-forward-folds:LightGBM, within-month average precision on the forward folds}} |
| XGBoost | {{out:libraries-on-forward-folds:XGBoost, within-month ROC AUC on the forward folds}} | {{out:libraries-on-forward-folds:XGBoost, within-month average precision on the forward folds}} |

The libraries are compared by their [paired differences](#compare-on-the-same-calls). LightGBM is ahead of each of the other two, and both gaps are established. Scikit-learn's model minus LightGBM is {{out:libraries-on-forward-folds:difference, HistGradientBoostingClassifier minus LightGBM}}, and LightGBM minus XGBoost is {{out:libraries-on-forward-folds:difference, LightGBM minus XGBoost}}; each paired interval excludes 0. Scikit-learn's model and XGBoost are not told apart: their difference, {{out:libraries-on-forward-folds:difference, HistGradientBoostingClassifier minus XGBoost}}, has an interval that includes 0, so the verdict for that pair is no difference that this data can show.

The three libraries also agree on almost nothing. {{out:libraries-on-forward-folds:calls whose three library probabilities agree at 3 dp}} of the 9,249 forward calls get the same probability to three decimal places from all three libraries. Their forward scores are close, but their probabilities are not the same numbers, and the settings they share do not make them one model.

[Chapter 2](#start-from-baselines) set one simple rule beside the boosting model: the rule uses only `poutcome`, the outcome of the previous campaign, and gives each level the subscribed share of the training calls with that level. The rule is counted, not fitted. On the forward folds it scores {{out:libraries-on-forward-folds:one-column rule (poutcome), within-month ROC AUC on the forward folds}}, and the scikit-learn model minus the rule is {{out:libraries-on-forward-folds:difference, HistGradientBoostingClassifier minus the one-column rule}}, no difference that this data can show: on these folds the boosting model is not told apart from a rule that reads one column. Chapter 2 made that comparison on a single split. Here it is made on the four forward folds.

The trees still lack their own encodings and sizes, so the next table adds the rows that give them a fair hearing. The scikit-learn model is scored on ordinal codes, the encoding chapter 5 found better for it. It is also scored at one declared smaller setting: 8 leaves, a learning rate of 0.05, 200 rounds and at least 100 calls in a leaf. That setting is declared, not searched. Taking a smaller setting limits how much the choice flatters the trees, but the choice was still made after the scores were seen. The reference row is the logistic regression of chapter 5, scored on the same folds. The table reads every row against that reference.

[Example: tree-rows-against-logistic](../examples/tree-rows-against-logistic.py)

| Row | Within-month ROC AUC | Logistic regression minus the row |
| --- | --- | --- |
| Logistic regression, the reference | {{out:tree-rows-against-logistic:logistic regression (reference), within-month ROC AUC on the forward folds}} | |
| Logistic regression, `alpha` 1.0 (library default, not chosen on these calls) | {{out:tree-rows-against-logistic:logistic regression, alpha 1.0 (library default, not chosen on these calls), within-month ROC AUC on the forward folds}} | |
| HistGradientBoostingClassifier, ordinal codes, default settings | {{out:tree-rows-against-logistic:HistGradientBoostingClassifier, ordinal codes, within-month ROC AUC on the forward folds}} | {{out:tree-rows-against-logistic:difference, logistic regression minus HistGradientBoostingClassifier, ordinal codes}} |
| HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched) | {{out:tree-rows-against-logistic:HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched), within-month ROC AUC on the forward folds}} | {{out:tree-rows-against-logistic:difference, logistic regression minus HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched)}} |
| HistGradientBoostingClassifier, native categories | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, within-month ROC AUC on the forward folds}} | {{out:tree-rows-against-logistic:difference, logistic regression minus HistGradientBoostingClassifier, native categories}} |
| LightGBM, native categories | {{out:libraries-on-forward-folds:LightGBM, within-month ROC AUC on the forward folds}} | {{out:tree-rows-against-logistic:difference, logistic regression minus LightGBM, native categories}} |
| XGBoost, native categories | {{out:libraries-on-forward-folds:XGBoost, within-month ROC AUC on the forward folds}} | {{out:tree-rows-against-logistic:difference, logistic regression minus XGBoost, native categories}} |

On average precision the logistic regression scores {{out:tree-rows-against-logistic:logistic regression (reference), within-month average precision on the forward folds}}, against {{out:tree-rows-against-logistic:HistGradientBoostingClassifier, ordinal codes, within-month average precision on the forward folds}} for the scikit-learn model on ordinal codes and {{out:tree-rows-against-logistic:HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched), within-month average precision on the forward folds}} for the smaller setting.

Every tree row is behind the reference, and each gap is established. For the default setting on ordinal codes the gap is {{out:tree-rows-against-logistic:difference, logistic regression minus HistGradientBoostingClassifier, ordinal codes}}, and for the smaller setting it is {{out:tree-rows-against-logistic:difference, logistic regression minus HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched)}}. The reference's penalty, though, was chosen in chapter 5 on these same forward calls, which flatters it here. At `alpha` 1.0, a penalty not chosen on these calls, the logistic regression still leads the strongest tree row, the smaller setting, by {{out:tree-rows-against-logistic:difference, logistic regression, alpha 1.0, minus HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched)}}. So the lead is real, but the table's gaps are larger than they would be against a penalty set without these calls. The two widest gaps in the table belong to the scikit-learn model and XGBoost, each on native categories.

Read against each other, the libraries are close, and read against the logistic regression they are behind. On these calls, with these columns, these settings and these four months, the linear model ranks next month's calls better than each tree row of the table and the forest, and each lead is established. CatBoost and the single trees of the depth curve were not read against it by a paired difference.

A possibility the examples do not test is that the linear model's smooth weights suit these columns better than a tree's steps do. The table cannot show whether that is so, and the lead is a result about these calls whatever its cause.

Whether tuning changes the verdict is for chapter 7, which searches the boosting settings against the logistic regression, on the months the search left unused or on the later calls. We still recommend learning boosting. It is the model a team meets most often on tables, its ability to bend with a column and read a category as it is can count for more on a table with other columns, and the way to find out is the one this chapter used: the same folds, a paired difference against a simple model, and settings named before they are scored.

## CatBoost and the months it had not seen {#catboost-on-fewer-rounds}

CatBoost {{version:catboost}} is the fourth library. During training, a call's encoding of a category is computed only from the calls before it in a shuffled order, so the call's own label never enters its code. That is the ordered target statistic, and the CatBoost documentation describes it on its [algorithm stages](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic) page. The book runs CatBoost at 100 rounds and depth 4, a setting at which two fits give the same numbers, which costs it rounds and leaves against the others. Its trees are symmetric, the same question asked across a whole level, and it keeps its default penalty of 3. It takes its categories as strings, and its encoding of them is its own. The comparison here is a stated cost, not a like-for-like contest.

A validation month can hold what training never saw, and this section shows which. The calendar column `month` is one of the categories. The calendar level of March and of April, `mar` and `apr`, never occurs in the 2008 calls. So the March fold meets a `month` level the model has never seen, and the April fold meets one too, because the March calls that it trains on carry `mar` but not `apr`. From May on, the level is in training.

[Example: catboost-forward-folds](../examples/catboost-forward-folds.py)

Pooled over the four folds, CatBoost's ROC AUC is {{out:catboost-forward-folds:CatBoost, pooled ROC AUC (pooled, not the forward score)}}. That number is labelled pooled, because it is not the forward score. Within month, the score is {{out:catboost-forward-folds:CatBoost, within-month ROC AUC on the forward folds}}. The pooled number is low because the pooled ROC AUC ranks calls from different months against one another, and chapter 3 showed that this mixes each month's level with the ranking inside it. Within month, CatBoost's score lies among those of the three libraries of [the comparison](#four-libraries-same-folds) (no paired difference is printed), and the low pooled score does not appear.

The fold scores, each one a single month and so already within month, are set beside the other libraries' on the same folds.

| Library | March 2009 | April 2009 | May 2009 | June 2009 |
| --- | --- | --- | --- | --- |
| CatBoost | {{out:catboost-forward-folds:CatBoost, ROC AUC on 2009-03 alone}} | {{out:catboost-forward-folds:CatBoost, ROC AUC on 2009-04 alone}} | {{out:catboost-forward-folds:CatBoost, ROC AUC on 2009-05 alone}} | {{out:catboost-forward-folds:CatBoost, ROC AUC on 2009-06 alone}} |
| HistGradientBoostingClassifier | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, ROC AUC on 2009-03 alone}} | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, ROC AUC on 2009-04 alone}} | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, ROC AUC on 2009-05 alone}} | {{out:libraries-on-forward-folds:HistGradientBoostingClassifier, ROC AUC on 2009-06 alone}} |
| LightGBM | {{out:libraries-on-forward-folds:LightGBM, ROC AUC on 2009-03 alone}} | {{out:libraries-on-forward-folds:LightGBM, ROC AUC on 2009-04 alone}} | {{out:libraries-on-forward-folds:LightGBM, ROC AUC on 2009-05 alone}} | {{out:libraries-on-forward-folds:LightGBM, ROC AUC on 2009-06 alone}} |
| XGBoost | {{out:libraries-on-forward-folds:XGBoost, ROC AUC on 2009-03 alone}} | {{out:libraries-on-forward-folds:XGBoost, ROC AUC on 2009-04 alone}} | {{out:libraries-on-forward-folds:XGBoost, ROC AUC on 2009-05 alone}} | {{out:libraries-on-forward-folds:XGBoost, ROC AUC on 2009-06 alone}} |

In March and April, the folds whose `month` level was never in training, CatBoost's score is the lowest of the four libraries. In May it is ahead of the other three, and in June it trails LightGBM by under 0.01 and matches XGBoost at three decimal places. Each fold's calls whose `month` level never occurs in that fold's training calls are counted: {{out:catboost-forward-folds:calls in 2009-03 whose month never occurs in the training calls}} in March, {{out:catboost-forward-folds:calls in 2009-04 whose month never occurs in the training calls}} in April, and none in May or June.

The table shows a coincidence, not a cause: the months differ from one another, the CatBoost settings differ from the others', and the other three libraries use the same columns and so meet the same unseen levels, although their scores on those folds are higher and their counts are not printed. The unseen levels line up with CatBoost's low folds, and that is all the table shows. The point of the comparison is to show, once and briefly, how a pooled score can differ from the score within month.

## Same output on every run {#same-output-on-every-run}

A boosting result is only worth comparing if a second fit gives the same numbers. Boosting adds sums across many trees, and a library can add them in a different order when the thread count changes. The XGBoost documentation says that its results can differ between runs because of the order of floating-point summation and multi-threading, though the general accuracy usually stays the same ([XGBoost FAQ](https://xgboost.readthedocs.io/en/stable/faq.html)). LightGBM documents a `deterministic` option for the same purpose, which the book sets together with a fixed seed ([LightGBM parameters](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html)).

Each of the four libraries is fitted twice on the June 2009 fold, trained on the calls before June, and the two sets of probabilities are compared. The book fixes the thread count at two and the seed in every fit.

[Example: threads-and-repeatability](../examples/threads-and-repeatability.py)

The check covers {{out:threads-and-repeatability:training calls}} training calls and {{out:threads-and-repeatability:validation calls (June 2009)}} June calls. Each library gives identical probabilities on its two fits: scikit-learn's histogram model, LightGBM, XGBoost, and CatBoost at 100 rounds and depth 4, as the four lines of the output show. This is what one process can show. A second fit, in the same process, with the same settings and the same thread count, returns the same numbers.

It does not show that the same numbers come out at another thread count or on another machine. The book fixes the thread count when `lib` loads, so this check does not compare thread counts. The book states that limit, and the release machine is checked separately. A team that moves a boosting model to a new machine should run the same check there, and should not take a repeat on one machine as a guarantee for another.

## What goes wrong, and the decisions made {#trees-what-goes-wrong}

A library comparison on one table is tempting to read as a verdict on a family. The result of this chapter is narrower than that. It is a result about these settings, these columns and these months. The trees here are the ones this chapter set up, and the logistic regression is the one that chapter 5 fitted. A team that reads a lead for one of them as a lead for trees in general has made a mistake that none of the examples makes.

The libraries also differ in what their defaults assume. Scikit-learn's model and LightGBM cap the leaves and the calls in a leaf, at 31 and 20 by default; XGBoost grows by depth, 6 levels by default, unless it is set to grow leaf by leaf, and its leaf minimum is a sum of curvatures, not a count of calls. A team that copies one library's settings into another has copied a few numbers, not a model, and the probabilities will differ on almost every call, as the agreement count in [the comparison](#four-libraries-same-folds) shows. The settings of this chapter, and where each library departs from the others, are listed in the section that compares them.

Each library also reads a category its own way, so the same column is not the same encoding. LightGBM and scikit-learn's model sort a column's levels by their gradient statistics at each split, and split a column with few levels one level against the rest; XGBoost tests one level at a time by default, however many the column has, and CatBoost computes ordered target statistics. The scikit-learn forest in this chapter reads ordinal codes, which is a fourth choice. The team should write the encoding down with the model, because two models with the same columns can still disagree about what a category is.

Two pointers for a wider reading. Learning to rank trains a boosting model to order the items of each query, with the same trees and different objectives; LightGBM offers those objectives, and this chapter does not use them. [*A Primer on Search Relevance*](https://rollingedition.com/primer-on-search-relevance/ranking#lambdamart-on-test-queries) covers them. Boosting on series, where the rows are readings over time, has its own backtests and is covered by [*Time Series Forecasting*](https://rollingedition.com/time-series-forecasting/forecast-many-clients-at-once#one-model-for-many-clients). Neither changes the comparison here.

The decisions this chapter made, for the chapters that follow, are these:

- **The forward score is the within-month ROC AUC.** Each comparison reads the paired difference, not two scores side by side, and the trees are read against the logistic regression of chapter 5 on the same folds.
- **The libraries share their columns, their rounds, their learning rate and their number of leaves, not every setting, and their differences are read as paired differences.** The differences are small: LightGBM's lead over each of the other two is established, and those two are not told apart.
- **Early stopping stays off in `make_hgb()`.** It is switched on only in the LightGBM example, to show what a stopping set does.
- **The carry-forward decision is not made here.** This chapter gives the trees a fair hearing against the logistic regression. [The search of chapter 7](#tune-what-goes-wrong) settles which model goes forward, and that choice must be made against the logistic regression on folds that the search does not tune.

What the chapter found is that on these calls the linear model is ahead of each tree row of the table and of the forest, by paired difference, and that giving the trees their own encodings and one smaller setting does not close the gap, even against the logistic regression at a penalty chosen without these calls. CatBoost and the depth-curve trees were not compared that way. A reader should take that as a measurement, with its folds and its months attached, and carry the method forward: the same folds, the paired difference, and a setting named before it is scored.

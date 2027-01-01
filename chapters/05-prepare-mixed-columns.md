---
chapter_id: prepare-mixed-columns
---

# Prepare mixed columns for a model you can read

By the end of this chapter you can prepare each kind of column for the model that reads it, fit a logistic regression by hand and read its coefficients, and measure what each preparation choice does to the forward score. The forward score here is the within-month ROC AUC on the forward folds (9,249 calls).

The calls file mixes numbers, labels, a code for unknown and a number that stands for never. [Chapter 1](#look-at-the-calls) left those codes as raw values, and [chapter 2](#start-from-baselines) fitted a logistic regression on three numeric columns, the only kind of column it could read. A logistic regression can't read a job title or a code as it stands. Given `pdays` as it is in the file, it treats 999 as the largest value of a number, which is not what the value means. Each preparation in this chapter answers one of those problems, and each is measured on the same forward calls, so the choices can be compared.

## A first look at the table {#a-first-look-at-the-table}

Before a column can be prepared, the team has to know what kind of column it is, and the file's own types are not always a reliable guide. This section writes a report a person can open, counts the columns by dtype, and shows where a dtype check misleads.

The example first writes skrub's `TableReport`, a single HTML file that describes every column of a table, with its type, its missing values and its distribution. It writes the report to a temporary folder that is removed when the example ends, and it prints no part of the HTML.

[Example: table-report-summary](../examples/table-report-summary.py)

The development calls have {{out:table-report-summary:columns in the table}} columns. By dtype, the columns are {{out:table-report-summary:columns that are categories}} categories, {{out:table-report-summary:columns that are numbers}} numbers and {{out:table-report-summary:columns that are text}} text column. Those counts describe the table, not the model. The model reads only the honest columns, the ones known when the team picks a client to call, which [chapter 4](#ask-when-each-column-is-known) sets out.

The dtype is the type pandas stores each column with, and a check on it can mislead. In pandas {{version:pandas}}, a column of text gets the `str` dtype by default, not the older `object` dtype ([pandas release notes](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html)). A check that looks for `object` still finds such columns, but it warns, because that behaviour changes in pandas 4; the example shows both. A second check runs the test for `str` and compares the categorical columns with the list that the book's code uses.

[Example: string-columns](../examples/string-columns.py)

The honest columns split into three groups by dtype: ten of category type, five of float and four of integer, 19 in all. The old `object` check still returns `call_month`, and it raises a warning. The `str` check returns the same column, so a check for text has to name `str` to be honest. `call_month` is not one of the 19 honest columns, so the models in this chapter never read it. The run also confirms that a converted text column has the `str` dtype. [Loading the file](#look-at-the-calls) with its text columns as `category` is therefore a deliberate step, not a default.

## A linear model you can read {#a-linear-model-you-can-read}

A logistic regression is the simplest model in this book that reads the columns as numbers. **Logistic regression** is a model for yes-or-no outcomes: it multiplies each input by a learned weight, adds them up and turns the sum into a probability between 0 and 1. Each weight shows which way its input pushes the prediction. Here the outcome is whether the client subscribes, and the inputs are a call's columns. The sum takes in one learned constant as well, the intercept, and the logistic function turns it into the probability. A weight also says how far its column pushes the score, with the other columns held where they are. That is why the model can be read: a person can look at its weights.

The model learns its weights by gradient descent. **Gradient descent** is a way to train a model: work out how the error changes as each weight changes, move every weight a small step in the direction that lowers the error, and repeat until the error stops falling. The process needs a size for the steps and a point at which to stop. Here the error is the model's loss, and the run stops after a fixed 100 steps, taken by hand on the three columns of [chapter 2's baseline](#start-from-baselines): `age`, `campaign` and `previous`. The run scales each column first, subtracting its mean and dividing by its spread, and it takes both numbers from the 2008 calls alone. That is the rule from [chapter 4](#fit-on-training-rows-only): anything a preparation learns comes from the training rows.

[Example: logistic-by-hand](../examples/logistic-by-hand.py)

The hand version and scikit-learn's `LogisticRegression` agree on the intercept and on all three weights to three decimal places. The weights for `age`, `campaign` and `previous` are {{out:logistic-by-hand:age, by hand (standardised)}}, {{out:logistic-by-hand:campaign, by hand (standardised)}} and {{out:logistic-by-hand:previous, by hand (standardised)}}. The largest difference between the two versions, intercept included, is {{out:logistic-by-hand:largest difference between the two}}, so the library does the same arithmetic the book does by hand.

These weights are per standard deviation of each column, because the columns were scaled first. They are not per year or per call. The section on [reading odds ratios](#read-odds-ratios) turns them into a unit a reader can use. The run also uses a penalty of 1.0 on the weights, which the section on [regularisation and scaling](#regularisation-and-scaling) explains.

## Regularisation and scaling {#regularisation-and-scaling}

Once a model has many columns, its weights can grow large to fit noise in the training rows. **Regularisation** is a limit on a model's complexity during training, most often a penalty that grows with the size of its weights. A weight stays large only if the data supports it well, which can reduce [overfitting](#grow-a-tree-and-overfit). Here the limit is such a penalty, and `alpha` sets its strength. A larger `alpha` is a stronger penalty and a smaller weight. The scaling in [a linear model you can read](#a-linear-model-you-can-read) matters here too, because a penalty treats every weight alike, and a column measured in large units would otherwise need only a tiny weight to count.

How strong should the penalty be on the model this chapter builds? That model scales its numbers, gives each categorical column one 0-or-1 column per level (the section on [encodings for each model](#encodings-for-each-model)), and reads `age` as a spline (the section on [age without a straight line](#age-without-a-straight-line)). The grid starts at 1.0 and goes up by factors of ten, and it stops at the first value whose score falls.

[Example: alpha-path](../examples/alpha-path.py)

On this model the penalty moves the forward score, and a strong one ranks better. The within-month ROC AUC is {{out:alpha-path:alpha 1.0, within-month forward ROC AUC}} at `alpha` 1.0, {{out:alpha-path:alpha 10000.0, within-month forward ROC AUC}} at `alpha` 10,000, and {{out:alpha-path:alpha 100000.0, within-month forward ROC AUC}} at `alpha` 100,000, which is below even the score at 1.0.

The printed rule takes the largest value before the score falls, so the chosen value is {{out:alpha-path:chosen alpha}}, with an interval of {{out:alpha-path:alpha 10000.0, within-month forward ROC AUC, 95% interval}}. Its gain over the default is {{out:alpha-path:paired difference, alpha 10000.0 minus alpha 1.0, within-month forward ROC AUC}}, and the paired interval excludes 0, so the gain is established. The grid steps by factors of ten, so values between 1,000 and 100,000 other than 10,000 are not tried.

The output does not say why. One possibility, which no example tests, is that weaker penalties fit patterns of the earlier months that do not carry into the next one.

The choice follows the book's rule from [chapter 3](#choose-on-folds-score-once): settings are chosen on the forward folds, and the later calls stay untouched. The cost is that the chosen value is scored on the same calls it was chosen on, so its forward score is in its favour by an amount this chapter does not measure, and every later choice in the chapter is made the same way. The forward score also reads only the order of the calls within each month, so it says nothing about what the penalty does to the size of the probabilities.

The same run also shows a change in the library. In scikit-learn {{version:scikit-learn}}, the `C` parameter of `LogisticRegression` is deprecated and will be removed in version 1.14. `alpha` replaces it, with `alpha = 1/C`, so the default `alpha` of 1.0 is the old default `C=1.0` ([scikit-learn release notes](https://scikit-learn.org/stable/whats_new/v1.10.html); [the `LogisticRegression` page](https://scikit-learn.org/1.10/modules/generated/sklearn.linear_model.LogisticRegression.html)). The output prints the warning that `C=1.0` raises, and shows that `C=1.0` gives the same coefficients as `alpha=1.0`, to {{out:alpha-path:largest coefficient difference, C=1.0 against alpha=1.0}}. Use `alpha` in any code you write.

## Encodings for each model {#encodings-for-each-model}

A categorical column such as `job` has no order and no size, so a model needs it in a numeric form. The two common forms are the ones this section compares. **One-hot encoding** turns a category into numbers: each possible value gets its own position, which holds 1 for the value present and 0 for all the others. A model can then use the category without treating it as an amount. Here each position is a column, one for each level. **Ordinal encoding** turns a column of categories into numbers by giving each category an integer, such as low 0, medium 1, high 2. The integers carry an order, so a linear model reads an order into the categories even when they have none. In such a model, one-hot gives each level its own weight, and ordinal gives the whole column one.

The boosting model is different. `make_hgb()`, the book's histogram [gradient boosting](#boosting-from-scratch) model, can read a `category` column directly, so a third choice is to give it the category itself. The comparison therefore has two models and two encodings for each. The logistic regression gets one-hot or ordinal codes. The boosting model gets native categories or ordinal codes. Each row of the table is one score on the forward calls, within-month, with its interval.

[Example: encoders-compared](../examples/encoders-compared.py)

| Model | Encoding | Within-month forward ROC AUC |
| --- | --- | --- |
| Logistic regression | One-hot columns | {{out:encoders-compared:logistic regression, one-hot columns, within-month forward ROC AUC}} |
| Logistic regression | Ordinal codes | {{out:encoders-compared:logistic regression, ordinal codes, within-month forward ROC AUC}} |
| Boosting, `make_hgb()` | Native categories | {{out:encoders-compared:boosting, category columns, within-month forward ROC AUC}} |
| Boosting, `make_hgb()` | Ordinal codes | {{out:encoders-compared:boosting, ordinal codes, within-month forward ROC AUC}} |

For the logistic regression, the difference, one-hot minus ordinal, is {{out:encoders-compared:difference, logistic one-hot minus logistic ordinal}}. On these calls the two codings are not told apart: the interval includes 0, so there is no difference that this data can show. The paired interval comes from resampling the same calls for both scores, as [chapter 2](#compare-on-the-same-calls) describes. For the boosting model, the difference, native categories minus ordinal codes, is {{out:encoders-compared:difference, boosting category minus boosting ordinal}}. The ordinal codes are ahead there, and the gap is established, but the interval's upper end is close to 0, so the margin is narrow.

The logistic regression of [when a linear model is enough](#when-a-linear-model-is-enough) still uses one-hot codes, because a level can be read on its own. Each level has its own weight, and the odds ratios of the section on [reading odds ratios](#read-odds-ratios) read one level at a time. An ordinal code cannot be read that way. It is the level's position in the column's sorted category list, so its single weight applies to an alphabetical order that means nothing: `admin.` is 0. On these calls the score shows no cost for the choice.

## Unknown and the sentinel {#unknown-and-the-sentinel}

Two values in the file need a decision before any model reads them. A **missing value**, in a table of data, is a cell in which nothing was recorded, such as an age that a customer did not give. Before a model reads the column, the gap can be filled with a typical value or kept as a value of its own. A **sentinel value** is an ordinary-looking value that stands for something else, such as 999 in a column of days since the last contact, for a customer who was never contacted. A model that takes it for a real number learns from a quantity that was never measured. So the two call for different treatments.

The file has both. Its `unknown` labels mark an answer that a client did not give, which a team may want to keep as a level of its own. Its `pdays` column uses 999 for a client who was never contacted before. The counts below are on the development calls.

[Example: unknown-counts](../examples/unknown-counts.py)

Six categorical columns hold `unknown`. The largest is `default`, with {{out:unknown-counts:unknown in default}} development calls, followed by `education` with {{out:unknown-counts:unknown in education}}. The other four have {{out:unknown-counts:unknown in housing}} or fewer calls each. Four categorical columns have none: `contact`, `day_of_week`, `month` and `poutcome`.

The sentinel dominates its column. Most calls, {{out:unknown-counts:calls with pdays 999}} of them, have `pdays` equal to 999. The subscribed rate among those calls is {{out:unknown-counts:subscribed rate, pdays 999}}. Among the other calls it is {{out:unknown-counts:subscribed rate, other pdays}}. These are descriptions of the calls, not effects of the value. The output does not isolate what makes the two groups differ, so the rates are not a reason to treat 999 in any one way.

## Unknown as a value or a gap {#unknown-as-value-or-gap}

The `unknown` label can be kept as a level of its column, so that a client with no answer counts as one more kind of answer. Or it can be replaced by a missing value, so that the model handles it as a gap. The first is the natural reading of the data. The second is what many pipelines do by default. This section checks what the choice does for `make_hgb()`, the book's boosting model, on the forward calls.

[Example: unknown-as-category-or-missing](../examples/unknown-as-category-or-missing.py)

The two codings give the same within-month ROC AUC. With `unknown` kept as a level, the score is {{out:unknown-as-category-or-missing:boosting, unknown kept as a level, within-month forward ROC AUC}}. With it as a missing value, the score is {{out:unknown-as-category-or-missing:boosting, unknown as a missing value, within-month forward ROC AUC}}. The paired difference is {{out:unknown-as-category-or-missing:difference, kept minus missing}}. The example confirms the design: the calls whose two scores differ number {{out:unknown-as-category-or-missing:calls whose two scores differ}}, so the paired interval has no width, and it includes 0. The verdict is no difference that this data can show.

The design is documented. Histogram gradient boosting treats a missing value in a categorical column as a category of its own ([the categorical features section of the 1.10 user guide](https://scikit-learn.org/1.10/modules/ensemble.html)), and `OneHotEncoder` encodes a missing value as its own category too, so for native categories the two codings are the same model. With ordinal codes, the encoding this chapter gives `make_hgb()`, the two codings do differ: `ordinal_codes` turns a missing value into code -1, below the first level, while `unknown` is the last code. This chapter does not compare them.

## Sentinel as missing with an indicator {#sentinel-as-missing-with-indicator}

Keeping 999 as a number is the easiest preparation, and it is also the one a linear model reads most strangely, since the model sees 999 as a value far from the rest. The other option is to treat 999 as a missing value, fill the gap with the median, and add an indicator column that records which calls had the gap. The indicator keeps one fact about the change: which calls were never contacted, whatever number was filled in. scikit-learn's `SimpleImputer` does both steps when `add_indicator=True` is set ([the `SimpleImputer` page](https://scikit-learn.org/1.10/modules/generated/sklearn.impute.SimpleImputer.html)).

This run compares the same one-hot logistic regression as in the [encodings section](#encodings-for-each-model), once with `pdays` as a number and once with `pdays` as missing plus the indicator, on the forward calls. The median and the scaling are fitted inside each training fold, as in [the pipeline of chapter 4](#fit-on-training-rows-only).

[Example: sentinel-as-missing](../examples/sentinel-as-missing.py)

In this run, {{out:sentinel-as-missing:calls with pdays missing after the change}} calls had `pdays` made missing. Keeping 999 as a number scores {{out:sentinel-as-missing:logistic regression, pdays as a number, within-month forward ROC AUC}}, and the missing version with an indicator scores {{out:sentinel-as-missing:logistic regression, pdays missing with indicator, within-month forward ROC AUC}}. The difference, as a number minus missing with an indicator, is {{out:sentinel-as-missing:difference, as a number minus missing with indicator}}. The paired interval excludes 0, so the difference is established: on these calls, keeping 999 as a number scores higher.

The output does not say why the number scores higher. The filled column and the indicator together carry everything that 999 as a number carries: the raw value is the filled value plus (999 minus the median) times the indicator. So the indicator model can represent anything the number model can. [What goes wrong, and what we decided](#columns-what-goes-wrong) records the choice this book makes.

## Age without a straight line {#age-without-a-straight-line}

A linear model gives `age` one weight, so each extra year adds the same amount to the score. Whether that suits the calls is a question the data has to answer. A **spline** is a smooth curve made of simple pieces joined at points called knots. It lets a linear model follow an input whose effect bends, instead of adding the same amount for every extra unit. Here the run uses five knots and cubic pieces, and compares the logistic regression of the [encodings section](#encodings-for-each-model), with `age` as one scaled column, against the same model with `age` as a spline.

A spline makes more than one column from `age`, and the count is worth reading. With `include_bias=False`, the spline gives `n_knots + degree - 2` columns ([the `SplineTransformer` page](https://scikit-learn.org/1.10/modules/generated/sklearn.preprocessing.SplineTransformer.html)). At five knots and degree 3, that is six columns, and the example prints the same six.

[Example: age-spline](../examples/age-spline.py)

The spline makes {{out:age-spline:columns the spline makes from age}} columns from `age`. With `age` as one column the within-month ROC AUC is {{out:age-spline:logistic regression, age as one column, within-month forward ROC AUC}}, and with the spline it is {{out:age-spline:logistic regression, age as a spline, within-month forward ROC AUC}}. The difference, one column minus spline, is {{out:age-spline:difference, one column minus spline}}. The paired interval excludes 0, so the spline is ahead, and the gap is established.

The spline is still a linear model. Each of its six columns has its own weight, so the reader has six numbers to read where there was one. The odds ratios of the section on [reading odds ratios](#read-odds-ratios) give `age` one number only because they come from the model with no spline, which is one more reason to read them as a reading of that model and not of the calls.

## Reading odds ratios {#read-odds-ratios}

An odds ratio is the odds of an outcome in one case divided by its odds in another, where the odds are the chance that it happens divided by the chance that it doesn't. For a logistic regression, it is the factor by which the odds change when one input rises by one unit and the others stay fixed. Above 1 the outcome becomes more likely, below 1 less likely. Here the outcome is a subscription. An odds ratio is the easiest way to read a logistic regression in its own units, because a weight per standard deviation becomes a factor per unit of the column. For a weight `coef` on a column scaled by `scale`, the odds ratio per unit is e to the power of `coef` / `scale`. For a 0-or-1 level column, the odds ratio is the factor between that level and the reference level. The code fits the model on all development calls, with no spline, at the chosen penalty, and prints the five numeric columns with the largest absolute weights per standard deviation.

At the chosen `alpha`, which is {{out:alpha-path:chosen alpha}}, the penalty shrinks the weights as a group, so the odds ratios sit near 1. What the section can still read is the direction of each, above or below 1, and which columns the model leaned on. It cannot say how large each effect is.

[Example: odds-ratios](../examples/odds-ratios.py)

The five numeric columns are printed in name order, not in size order. The order a reader may take is the one the example selected by, the size of the weight per standard deviation. The five cannot be ranked against each other in raw units, since a unit of `nr_employed` and a unit of `emp_var_rate` are different amounts. The `poutcome` ratio is per level, not per unit: it compares a call whose earlier outcome was a success with an otherwise identical call that had no earlier campaign (`nonexistent`). The one-hot columns are 0 or 1 and are not scaled, unlike the numbers.

| Reading | At the chosen `alpha` | At `alpha` 1.0 |
| --- | --- | --- |
| `cons_conf_idx`, per raw unit | {{out:odds-ratios:cons_conf_idx, odds ratio per raw unit}} | {{out:odds-ratios:cons_conf_idx, odds ratio per raw unit, alpha 1.0}} |
| `emp_var_rate`, per raw unit | {{out:odds-ratios:emp_var_rate, odds ratio per raw unit}} | {{out:odds-ratios:emp_var_rate, odds ratio per raw unit, alpha 1.0}} |
| `euribor3m`, per raw unit | {{out:odds-ratios:euribor3m, odds ratio per raw unit}} | {{out:odds-ratios:euribor3m, odds ratio per raw unit, alpha 1.0}} |
| `nr_employed`, per raw unit | {{out:odds-ratios:nr_employed, odds ratio per raw unit}} | {{out:odds-ratios:nr_employed, odds ratio per raw unit, alpha 1.0}} |
| `pdays`, per raw unit | {{out:odds-ratios:pdays, odds ratio per raw unit}} | {{out:odds-ratios:pdays, odds ratio per raw unit, alpha 1.0}} |
| `poutcome` = `success` against `nonexistent`, per level | {{out:odds-ratios:poutcome = success against reference level nonexistent, odds ratio}} | {{out:odds-ratios:poutcome = success against reference level nonexistent, odds ratio, alpha 1.0}} |

At `alpha` 1.0 the readings change in size, and one changes side: `euribor3m` sits above 1 there and below 1 at the chosen value, so its direction is not settled. The penalty does not move every ratio toward 1 either: `cons_conf_idx` is further from 1 at the chosen value than at `alpha` 1.0.

`cons_conf_idx`, `emp_var_rate` and `nr_employed` are three of the four economic columns that hold one value per month in the development calls, as [chapter 3](#why-months-leak) shows, and `euribor3m` moves with them. So "the others stay fixed" describes combinations that no month has, and these columns cannot be read apart. A column with one value per month adds the same amount to every call of that month, so it does not change the order of calls within a month, which is the order the forward score measures.

Each step in `nr_employed` moves the odds very little, because its unit is large. The `pdays` factor is read differently. Almost every call has 999 (the section on [unknown and the sentinel](#unknown-and-the-sentinel) gives the count), so its per-day factor mostly carries the contrast between never contacted, at 999, and contacted. A factor near 1 per day is a small step, but that contrast spans most of the column's range, so the per-day factor does not measure its size.

The `poutcome` ratio is near 1 at this penalty. That is not evidence that an earlier success does not matter. One possibility, which no example tests, is that `pdays` carries much the same contrast, since a call with an earlier success was contacted before.

Read these as what the model did with the calls, not what a client will do. An odds ratio describes the fitted model. It doesn't say what would happen to a client if the team changed a column, and nothing in these calls randomised the columns to find out. This reading has no spline, so its age effect is one number. The [age spline](#age-without-a-straight-line) model reads age through six columns, and a reader who wants the age effect should look there.

[Chapter 9](#a-glass-box-model) takes this kind of reading further, for models whose parts a person can add up.

## Cross-fitted target encoding {#cross-fitted-target-encoding}

[Chapter 4](#fit-on-training-rows-only) fitted a per-level mean of the label inside each training fold. That idea has a name. **Target encoding** turns a column of categories into numbers by replacing each category with the average outcome of the training rows that have it. For a training row, that average should come from other rows only (cross-fitting), so that the row's own outcome never enters its number.

The cross-fitting is the important part. Here each training call's code comes from the other folds, so it never holds that call's outcome. scikit-learn's `TargetEncoder` does this internally. Its documentation warns that `fit(X, y).transform(X)` gives different codes from `fit_transform(X, y)`, because only the second uses the cross-fitting ([the `TargetEncoder` page](https://scikit-learn.org/1.10/modules/generated/sklearn.preprocessing.TargetEncoder.html)). Its `shuffle` and `random_state` arguments are deprecated since version 1.9, so the example passes a splitter as `cv`, which carries the shuffling.

This example combines `job` and `education` into one column, `job|education`, with a level for each pair that occurs in the 2008 calls, and encodes it by hand and by the library.

[Example: target-encode-by-hand](../examples/target-encode-by-hand.py)

The 2008 calls hold {{out:target-encode-by-hand:levels in the 2008 calls}} levels of the combined column. The hand version encodes every training call and every other development call. Its largest difference from the library is {{out:target-encode-by-hand:largest difference on the training calls}} on the training calls and {{out:target-encode-by-hand:largest difference on the other calls}} on the others. The two agree, so the hand version can be used to explain what the library does.

The library's `smooth="auto"` pulls a rarely seen level's code toward the overall rate, by an amount set from an empirical Bayes estimate ([the same page](https://scikit-learn.org/1.10/modules/generated/sklearn.preprocessing.TargetEncoder.html)). The output does not print that amount, so the chapter says nothing more about it.

## What the table vectorizer selects {#what-the-table-vectorizer-chooses}

By now the chapter has chosen a preparation for each column by hand. skrub's `TableVectorizer` does the same kind of work for a whole table, column by column, from each column's type ([the `TableVectorizer` page](https://skrub-data.org/0.12/reference/generated/skrub.TableVectorizer.html)). It is a shortcut worth knowing. It also sends text and category columns to one encoder or another by their number of distinct values: columns with fewer than 40 by default get one-hot encoding, and the rest go to a high-cardinality transformer. Every categorical column here has fewer than 40 levels, and this section checks what the vectorizer picks for the 19 honest columns.

The vectorizer was fitted on the training rows of the fourth forward fold, which are the calls before June 2009. The run prints the transformer that the vectorizer selects for each column, sorted by name.

[Example: table-vectorizer-choices](../examples/table-vectorizer-choices.py)

Every numeric column is passed through unchanged, and every categorical column is one-hot encoded. The output has {{out:table-vectorizer-choices:output columns}} columns. Boosting fitted on that output scores {{out:table-vectorizer-choices:boosting on the vectorized June 2009 calls, ROC AUC}} on the calls of June 2009.

That score covers one month and one fold, so it is not the forward score. The point of the section is the choice itself. The vectorizer passes the numeric columns through unscaled and one-hot encodes the categorical columns. That matches what the chapter does by hand, except that the chapter scales the numbers, and it adds the spline and the other choices from [regularisation and scaling](#regularisation-and-scaling) to [age without a straight line](#age-without-a-straight-line).

## When a linear model is enough {#when-a-linear-model-is-enough}

The question for a team is whether a model it can read gives up anything on the score. This section answers it on these calls, with three models on the forward calls: a one-column rule, the chapter's final logistic regression, and boosting. The one-column rule uses `poutcome` alone. Each level of `poutcome` gets the subscribed rate of the training calls with that level, counted, not fitted. The final logistic regression uses one-hot codes, `pdays` as a number, the age spline and the chosen `alpha` of {{out:alpha-path:chosen alpha}}. Its `pdays` and age choices are the ones the paired intervals of the sentinel and age sections supported, and its one-hot codes are the readability choice of the [encodings section](#encodings-for-each-model). Boosting is `make_hgb()`, which this chapter does not tune. It is run twice: on native categories, and on ordinal codes, the encoding that the encodings section found better for it.

[Example: linear-or-boosting](../examples/linear-or-boosting.py)

The logistic regression is ahead of boosting on ordinal codes, the encoding that the encodings section found better for boosting. The difference is {{out:linear-or-boosting:difference, logistic regression minus boosting on ordinal codes}}, which is established. The final logistic regression scores {{out:linear-or-boosting:final logistic regression, within-month forward ROC AUC}}, and boosting on ordinal codes scores {{out:linear-or-boosting:boosting, make_hgb() on ordinal codes, within-month forward ROC AUC}}. Against boosting on native categories the lead is larger, at {{out:linear-or-boosting:difference, logistic regression minus boosting}}.

The one-column rule scores {{out:linear-or-boosting:one-column rule (poutcome), within-month forward ROC AUC}}.

Three limits apply to this lead. The boosting model is untuned, and its score is one run of one setting. Every setting of the logistic regression, its penalty, its spline and its `pdays` choice, was picked on these same calls, and boosting's was not. And the calls cover four months of one year, so the lead holds for those months. The output does not say why the linear model ranks ahead. [Chapter 6](#one-split-by-hand) grows a tree from the step a linear model cannot take, and gives boosting its proper hearing, with its own settings and the same forward folds.

## What goes wrong, and what we decided {#columns-what-goes-wrong}

Each choice in this chapter can go wrong in a team's work in a way that the example does not show. A missing-value rule that suits a linear model may not suit a tree, so the team should measure it for each model it uses. The file's codes are answers the data writes down: 999 and `unknown` are not gaps, and turning either into one is a decision the team makes and should write down. A penalty chosen on a ranking score says nothing about the size of the probabilities, which is a check the team has to make before it uses them. The odds ratios of [reading odds ratios](#read-odds-ratios) describe the fitted model, not the clients, and a team that reads them as causes will act on a story the calls do not support.

The decisions this chapter made, for chapter 6 onward, are these:

- **`unknown` stays a level.** The level keeps the answer the client gave, and in these encoders it costs nothing: on the forward calls, a gap and a level give the boosting model the same score.
- **`pdays` stays a number, 999 included, with no indicator.** The paired interval favours it over missing with an indicator.
- **`age` is a five-knot spline in the linear model.** The paired interval favours it over one scaled column.
- **The readable model uses one-hot codes,** because each level then has a weight a person can read, while an ordinal code's one weight applies to an alphabetical order. On these calls the two score the same within the interval.
- **Boosting scores better on ordinal codes than on native categories,** by an interval whose upper end is close to 0. Chapter 6 scores it both ways, and `make_hgb()` itself keeps chapter 1's native categories.
- **`alpha` is {{out:alpha-path:chosen alpha}} in later logistic regressions,** chosen on the forward folds by the rule in [regularisation and scaling](#regularisation-and-scaling).
- **Every preparation is fitted on training rows inside a pipeline,** so no fold's labels or later calls reach a code or a scale.

What the chapter establishes is narrow. Each choice here either moved the forward score by a measured amount or moved it by none, and on these calls the readable model is ahead of boosting. Chapter 6 has to test that lead with boosting given its own settings, before anyone takes it as a result.

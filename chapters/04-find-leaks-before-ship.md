---
chapter_id: find-leaks-before-ship
---

# Find leaks before they ship

By the end of this chapter you can ask of every column when it becomes known, measure how much each leak adds to a score, and run two checks that find leaks nobody named for them. Neither check is a proof, and the chapter says what each one can and cannot find.

A model for next month's calls scored well in the notebook, and nobody on the team could say which column carried the score. Some columns in the calls file are written only after the phone call ends. A score that reads one of them is a score the team will never get on the calls it has yet to make. [Chapter 3](#forward-folds-by-month) gave the book forward folds, so every forward score comes from a model that saw only earlier months, and a leak has a fair place to show. So this chapter builds the checks that a team runs before a score goes into a decision.

## Ask when each column is known {#ask-when-each-column-is-known}

A model may read a column only if the team had its value when it picked the client to call, which is the moment that [chapter 2](#frame-the-prediction) called prediction time. A column written during the call, or after it, breaks that rule, and the score that reads it leaks. Two terms name the danger. **Leakage** is the use, in training or testing a model, of information that would not be available at the moment of prediction, such as readings from after a forecast was made. It can make a test score look better than the model will do in use. **Target leakage** is a kind of leakage: a model learns from a column recorded after the outcome or because of it, such as a cancellation date in a model that predicts cancellations. The column gives the answer away in training and is missing when the prediction is made. Kaufman and colleagues (2011) described the same problem as information about the target that should not be "legitimately available to mine from".

The clearest case in the file is `duration`, the length of the call in seconds. The dataset's notes say it is not known before a call is performed, and [chapter 1](#drop-duration) dropped it on that ground. This section measures what keeping it would have done. Decide before the output how far one column written after the call could move the forward score.

The check runs on two schemes, because the two schemes can disagree about a leak. The random folds shuffle the development calls into five folds, and their score is pooled over the out-of-fold predictions. The forward folds score each month from March to June 2009 with a model trained only on earlier months, and each month is scored alone, and the months are combined as the [within-month ROC AUC](#forward-folds-by-month) of chapter 3. The honest features are the 19 columns known before or at the call, and `duration` is added to them in the second version.

[Example: duration-leak](../examples/duration-leak.py)

Adding `duration` lifts both scores. The table gives each score with its interval, and the count of calls behind it.

| Scheme and calls | Honest features | Honest features plus `duration` |
| --- | --- | --- |
| Random folds on {{out:duration-leak:development calls}} development calls | {{out:duration-leak:random folds, honest 19, pooled ROC AUC}} (interval {{out:duration-leak:random folds, honest 19, interval}}) | {{out:duration-leak:random folds, honest 19 plus duration, pooled ROC AUC}} (interval {{out:duration-leak:random folds, honest 19 plus duration, interval}}) |
| Forward folds on {{out:duration-leak:forward calls}} forward calls | {{out:duration-leak:forward folds, honest 19, within-month ROC AUC}} (interval {{out:duration-leak:forward folds, honest 19, within-month interval}}) | {{out:duration-leak:forward folds, honest 19 plus duration, within-month ROC AUC}} (interval {{out:duration-leak:forward folds, honest 19 plus duration, within-month interval}}) |

The two schemes score different rows, so compare each scheme with its own honest score and not one scheme with the other. The forward score of the honest features is the book's forward score, the one that every later chapter reports with its interval. The random score is often the one a team sees first, and it is the one that looks best. [Chapter 3](#random-folds) showed why it flatters: each model trains on calls from the same months it is graded on.

Two columns need a note before the rule is applied. The dataset's notes describe `campaign` as the number of contacts performed during this campaign for this client, including the last contact. The count of this call is therefore known at the call as the earlier count plus one, but whether this call is the last contact can depend on what happens during the call: a campaign can stop calling a client who subscribes. The book keeps `campaign` as a feature. That is judgement, not something a check measures, and its one-column within-month score is {{out:one-column-models:campaign, within-month ROC AUC}} (interval {{out:one-column-models:campaign, within-month interval}}). No example isolates a leak in it, so this chapter does not call it one.

The economic columns raise the same kind of question. The notes give how often each indicator is updated (monthly, quarterly or daily), but they do not say when each value was published. So "known at the call" for those five columns is an assumption, which the book makes throughout. The checks in this chapter test the assumption only indirectly, through the period and the score, and no check in the book confirms it.

**Working rule:** Ask of every column when it is written, before you read any score. A column written during or after the call is a leak and stays out of the model, even when the score it adds looks like progress.

## Fit on training rows only {#fit-on-training-rows-only}

A leak can also come from preparation, when a step learns from the whole table before the table is split. A **pipeline**, in machine learning, is a chain of data preparation steps and a model, fitted together as one. When it's fitted on the training rows alone, nothing about the rows held back for testing reaches the model through its preparation. In scikit-learn, `make_pipeline` builds one, and scikit-learn's guide to [common pitfalls](https://scikit-learn.org/1.10/common_pitfalls.html) gives the same rule: fit only on training data, never on the test data. Later chapters use pipelines for the same reason.

Two preparations show the leak, and a team might fit either on the whole table without noticing. The first is a per-level mean of the label. For each level of a categorical column, it takes the share of subscribed calls among the training rows that have that level, and gives every call its level's share as a number. The level here is the combination of `job` and `education`, which is known before the call because both columns are. This is the per-level mean that [chapter 5](#cross-fitted-target-encoding) calls target encoding, and the chapter 5 version is built so that a call's own label never reaches its own number. The second is a median imputer and a scaler. The [scaler](#regularisation-and-scaling) puts the numeric columns on one size, and the imputer fills their missing cells with the median. The honest features have no empty cells, so the example sets the value 999, which the file uses for a client never contacted before, to missing, to give the imputer something to fill.

For each preparation, the example makes two versions. In the first, the preparation is fitted on all development calls before any split. For the per-level mean, that puts each validation call's own label, and the labels of later months, into the numbers. The imputer and scaler read no label, so what they take from the validation rows is their median, mean and spread. In the second, each fold fits the preparation on its training rows only. Within each preparation both versions feed the same model: the per-level mean feeds a boosted model that reads that one encoded column and nothing else, and the imputer and scaler feed a [logistic regression](#a-linear-model-you-can-read) on the nine numeric columns. The gap between the two versions' scores is the leak.

[Example: fit-before-split](../examples/fit-before-split.py)

The per-level mean leaks, but only a little. On the forward folds, the gap between the two versions is {{out:fit-before-split:per-level mean, forward folds, gap (all rows minus inside)}} (interval {{out:fit-before-split:per-level mean, forward folds, gap interval}}), and the rule from [chapter 2](#compare-on-the-same-calls) calls it {{out:fit-before-split:per-level mean, forward folds, verdict}}, because its interval excludes zero. Under the random folds, pooled over their out-of-fold predictions, the gap is the same size, {{out:fit-before-split:per-level mean, random folds, gap (all rows minus inside)}}. That one-column model is not the model of the first section, whatever its score.

The imputer and scaler do not establish a leak on these calls. Their forward gap is {{out:fit-before-split:median imputer and scaler, forward folds, gap (all rows minus inside)}}, with an interval of {{out:fit-before-split:median imputer and scaler, forward folds, gap interval}}. The low end prints as -0.000, a hair below zero, so the interval includes zero, and the verdict reads {{out:fit-before-split:median imputer and scaler, forward folds, verdict}}. Under the random folds, pooled over their out-of-fold predictions, the gap is {{out:fit-before-split:median imputer and scaler, random folds, gap (all rows minus inside)}} with the same verdict. The rule to fit inside each fold therefore stands on principle and on the per-level gap, not on this one. The linear model behind these scores reaches {{out:fit-before-split:median imputer and scaler, forward folds, within-month ROC AUC with all rows fitted}} within month on the forward calls, close to 0.5. The comparison is about the gap between the two versions, not about how well this model ranks.

Why put preparation inside the pipeline when the per-level gap is this small? The cost of doing it is nothing: the pipeline runs the same steps on each fold, and the code is no longer. How large a leak is depends on the data. A rare level, or a column whose values the training rows barely cover, could move the score further than it moved here. That reasoning is judgement. These calls show a small gap for the per-level mean, and nothing in this example shows what a larger one would look like.

**Working rule:** Put every step that learns from the data inside a pipeline, and let the pipeline fit it on each split's training rows. Measure the gap when you want to know how much a shortcut would have cost, and keep the step inside the pipeline either way.

## Count duplicate rows across folds {#duplicate-rows-across-folds}

The duplicates check is simpler. A duplicate is a call with the same values as an earlier call in every column that is compared, and a model that has seen an identical row has seen the same inputs and the same label, though it may come from a different call. Whether a copy exists depends on which columns count, so the first question is which columns the team means by "the same call".

[Example: duplicates-across-folds](../examples/duplicates-across-folds.py)

No model is fitted here. The code counts exact copies in the file, and then it counts the validation calls that have a copy in their training rows under each scheme. Across the file, {{out:duplicates-across-folds:extra copies, honest 19 plus label}} rows repeat an earlier row on the 19 honest features, the columns known before or at the call, and the label. Under random folds, {{out:duplicates-across-folds:random 5-fold, validation calls with a copy in training}} of the {{out:duplicates-across-folds:development calls}} development calls have an exact copy among the training rows of their fold.

The count changes with the columns. Adding `duration` to the comparison cuts the extra copies to {{out:duplicates-across-folds:extra copies, honest 19, label and duration}}. Those {{out:duplicates-across-folds:extra copies, honest 19, label and duration}} are the likely copies of one call. Most of the {{out:duplicates-across-folds:extra copies, honest 19 plus label}} are different calls whose coarse columns coincide, and a profile that recurs is no leak if such profiles also recur among the calls the model will score. The honest features and the label give the figure that matters for splitting, because `duration` is not known when the team picks a client. So the question of which columns make two calls equal comes before any count.

Under random folds, a matching row in training lets a model score a call whose inputs and label it has already seen, and this chapter does not measure how much that adds to the random score. Under forward folds the count is zero by construction: `month` is one of the columns compared, so a call can match only a call from its own month, and no forward fold trains on the month it scores.

**Working rule:** Count duplicates on the columns the model reads plus the label, before you split, and name those columns in the report. When rows match, check whether they are one call recorded twice or different calls that share coarse values, before you drop any.

## Score one column at a time {#one-column-at-a-time}

Some leaks sit in a single column, and the quickest way to find one is to score each column alone. A one-column model reads one column and nothing else, so its score is what that column does by itself. The check scores each of the 19 honest features, the columns known before or at the call, this way, on the forward folds, and flags each column whose score, turned round, reaches a bar set below.

A score below 0.5 means the column ranks calls the wrong way round. A column that does that reliably is informative in the other direction, so each score is printed twice: raw, and turned round, which is the larger of the score and one minus it. The raw score is never dropped.

[Example: one-column-models](../examples/one-column-models.py)

Keep one line from this output: no honest feature, read alone, reaches the flag. The highest turned-round score is {{out:one-column-models:highest honest turned round}}, against a flag at {{out:one-column-models:flag at}}, and the honest features flagged are {{out:one-column-models:honest columns flagged}}.

The top five, turned round, are {{out:one-column-models:top five, place 1}}, {{out:one-column-models:top five, place 2}}, {{out:one-column-models:top five, place 3}}, {{out:one-column-models:top five, place 4}} and {{out:one-column-models:top five, place 5}}. The interval for the top score is {{out:one-column-models:age, within-month interval}}.

Five honest columns are economic, and all five score near chance on their own. `cons_price_idx`, `cons_conf_idx`, `nr_employed` and `emp_var_rate` each score exactly {{out:one-column-models:cons_price_idx, within-month ROC AUC}}, with an interval of {{out:one-column-models:cons_price_idx, within-month interval}}. [Chapter 3](#why-months-leak) found one combination of these four values in each month, so every call in a month carries the same values, and a score that cannot separate the calls of one month comes out at exactly 0.500. `month` scores {{out:one-column-models:month, within-month ROC AUC}} as well, with the same zero-width interval. `euribor3m` takes different values inside a month and scores {{out:one-column-models:euribor3m, within-month ROC AUC}} (interval {{out:one-column-models:euribor3m, within-month interval}}), which is close to chance. The rate fell from month to month, so in March, April and May every forward call lies below every value its model trained on. A tree cannot predict beyond the values it was trained on, so it gives every call in each of those months the same prediction, and each of them scores exactly 0.5. Only June's values overlap the months before it, and June's calls give the small rise above 0.5. The next section shows what the adversarial rule does with the same columns.

One limit sits outside the score: `month` is the only categorical feature with levels that the 2008 calls never had. {{out:one-column-models:month, test calls with a level unseen in 2008}} of the {{out:one-column-models:next-months test calls}} calls from March to June 2009 carry such a level. The model treats those levels as missing, and since every call in a month carries the same level, that moves the month's scores together without reordering its calls. The other nine categorical features have no unseen levels among those calls.

The flag at {{out:one-column-models:flag at}} is a choice, and this book made it after it had measured the planted columns in the probes behind this chapter. The bar sits between the highest honest feature and the two planted columns that this rule catches. The book generated those columns, and they are not in the public data ([described below](#planted-leaks)), so this check cannot show that a bar chosen in advance would have caught them. Another table could need another bar. Treat the flag as the place to start a question, which is what the next sections do.

## Treat a too-good score as a question {#a-too-good-score}

A forward score close to the top of the range is a reason to read the columns before the score is reported. The book's module for the checks sets that bar at {{out:duration-leak:too-good bar for a forward score}}: an alarm on a whole model's score. The forward leaks in this chapter stay under it. With `duration` added, the forward score reads {{out:duration-leak:forward folds, honest 19 plus duration, within-month ROC AUC}}, a leak that the bar does not see. That is why the chapter checks columns one at a time, and does not wait for a score to look too good.

The habit matters because a leak looks like progress. In [the duration example](#ask-when-each-column-is-known) the random score with `duration` added reads {{out:duration-leak:random folds, honest 19 plus duration, pooled ROC AUC}}, and the within-month forward score with it sits well above the honest forward score, {{out:duration-leak:forward folds, honest 19, within-month ROC AUC}}. Each of those numbers reads as a success until someone asks when the column was written. A score that rises after one column is added is a score whose columns have not yet been read.

**Working rule:** When a score rises well above the honest features' score, read the columns before you report it, and start with the ones written last. Report the score only after each of those columns has an answer to the question of when it was known. Write the answer down beside the score, with its source, such as the dataset's notes or the team's own system log, so that a reader can check it.

## The three planted columns {#planted-leaks}

The two checks that remain run on 22 candidate columns, and three of them were planted by the book; this section says what they are.

The calls file has 25 columns. Twenty-one come from the source file, and the rest are the call's month, which the book rebuilds from row order, and three columns that were not in the source. [Chapter 1](#look-at-the-calls) said those three were planted for this chapter. The book generated them from a fixed seed, and the data card's section on planted columns gives the rule for each: `planted_followup_code` and `planted_account_opened_30d` are drawn from the outcome, so they are far more common among subscribers, while `planted_export_batch` is drawn from the period alone, with no outcome in it. So every reader gets the same columns, and every use of them in this chapter calls them planted.

`planted_followup_code` stands for a record of which follow-up was arranged after the call: `docs_sent`, `callback_booked` or `no_followup`. It is known only after the call. `planted_account_opened_30d` stands for whether the client opened an account within 30 days after the call, 1 for yes and 0 for no, so it is known only in the 30 days after the call. `planted_export_batch` stands for the batch label stamped on the export file, `batch_a` or `batch_b`, written at export, after the outcomes.

The planted columns give the checks an answer key, which a real table never supplies. The rules read each column's values and never its name, but the one-column bar was placed with these columns' scores in view ([above](#one-column-at-a-time)), and the adversarial bar met below was placed the same way, so finding the planted columns shows that the checks run, not that the bars would hold on another table. The names appear only in the printed output, so that you can see which candidates were planted.

## Train a classifier to tell the later calls apart {#train-rows-against-later-rows}

The [one-column rule](#one-column-at-a-time) measures a column's own strength. A different check looks at the period. **Adversarial validation** is a way to check whether two sets of rows differ, such as training data and the data that a model will be used on. A classifier is trained to tell them apart. If it beats guessing on rows it wasn't trained on, they differ, and the columns that it relies on show where. An early public description of the method, and of its name, is a 2016 blog post, [Adversarial validation, part one](http://fastml.com/adversarial-validation-part-one/), and the method is short enough to run on any table.

Here one set is the development calls, which are the training rows, and the other is the later calls, which the book holds back from every choice and scores once per chapter. The 19 honest features carry no outcome, so on them this check describes the calls and does not score them. The classifier is trained to say whether a call is a later one, from its features, and it is scored on calls it did not see.

[Example: tell-train-from-later](../examples/tell-train-from-later.py)

The classifier separates the two periods almost perfectly. Its out-of-fold score is {{out:tell-train-from-later:honest 19, all calls, out-of-fold ROC AUC for later calls}}, pooled over both periods; this is not a forward score, on {{out:tell-train-from-later:development calls}} development calls and {{out:tell-train-from-later:later calls}} later calls. A score of 0.5 would mean the two periods look alike, and this score says they do not look alike at all.

The one-column ranking shows where the difference sits, and the first five columns are all economic. Read alone, they score from {{out:tell-train-from-later:one column, place 1}} at the top down to {{out:tell-train-from-later:one column, place 5}} at the fifth place. Four of the five are the economic columns whose values give each month its fingerprint in chapter 3. The fifth, `euribor3m`, is not part of that fingerprint.

That is why a flag here is a question and not a verdict. The five economic columns are real, and they are known at the call under the assumption made earlier in this chapter. So the question is: when is this column known, and why does it tell training calls from later ones? For these five, the answer is that each value belongs to its period: the month for four of them, the day for `euribor3m`, and no one should drop them because the flag fired. The check's bar says where to look, and the column's timing says what to do.

The planted columns from the section before appear in the same ranking, and the output labels them so you can find them. `planted_export_batch` scores {{out:tell-train-from-later:planted_export_batch (planted), one-column ROC AUC}} alone, and ranks place {{out:tell-train-from-later:planted_export_batch (planted), place among the 22}} of the 22 candidates. The other two planted columns score lower here: `planted_account_opened_30d` reaches {{out:tell-train-from-later:planted_account_opened_30d (planted), one-column ROC AUC}} (place {{out:tell-train-from-later:planted_account_opened_30d (planted), place among the 22}}), and `planted_followup_code` reaches {{out:tell-train-from-later:planted_followup_code (planted), one-column ROC AUC}} (place {{out:tell-train-from-later:planted_followup_code (planted), place among the 22}}). Those two were drawn from the outcome, so they score here because more of the later calls subscribed, not because they were written at a different time. The adversarial check does not test whether a column leaks. It tests whether the column differs between periods, which is a different question with a different answer.

## Run both checks on every candidate {#checks-on-all-candidates}

The last example runs the one-column rule and the adversarial rule on all 22 candidate columns: the 19 honest features and the 3 planted ones. The flags are computed from the scores alone, and the planted names come up only in the printed lists. It also adds each planted column to the honest features, one at a time, and reads the forward score with and without it.

[Example: find-the-planted-leak](../examples/find-the-planted-leak.py)

The one-column rule flags {{out:find-the-planted-leak:one-column flagged columns}}, at a flag of {{out:find-the-planted-leak:one-column flag at}}. No honest feature is flagged. The adversarial rule, at its own flag of {{out:find-the-planted-leak:adversarial flag at}}, flags {{out:find-the-planted-leak:adversarial flagged columns}}. Five of those six names are honest economic features, and the sixth is `planted_export_batch`. Its one-column within-month score is {{out:find-the-planted-leak:planted_export_batch, one-column within-month ROC AUC}}, so only the adversarial rule catches it. Between them the two rules catch every planted column: {{out:find-the-planted-leak:planted columns caught by either check}}.

The table sets each planted column's two single-column scores beside its effect on the forward score. The last column adds the planted column to the 19 honest features and reads the within-month forward ROC AUC on the same forward calls.

| Planted column | One-column, turned round | Adversarial, alone | Forward, with it added |
| --- | --- | --- | --- |
| `planted_followup_code` | {{out:find-the-planted-leak:planted_followup_code, one-column within-month turned round}} | {{out:find-the-planted-leak:planted_followup_code (planted), one-column adversarial ROC AUC}} | {{out:find-the-planted-leak:honest 19 plus planted_followup_code, forward within-month ROC AUC}} |
| `planted_account_opened_30d` | {{out:find-the-planted-leak:planted_account_opened_30d, one-column within-month turned round}} | {{out:find-the-planted-leak:planted_account_opened_30d (planted), one-column adversarial ROC AUC}} | {{out:find-the-planted-leak:honest 19 plus planted_account_opened_30d, forward within-month ROC AUC}} |
| `planted_export_batch` | {{out:find-the-planted-leak:planted_export_batch, one-column within-month turned round}} | {{out:find-the-planted-leak:planted_export_batch (planted), one-column adversarial ROC AUC}} | {{out:find-the-planted-leak:honest 19 plus planted_export_batch, forward within-month ROC AUC}} |

Two of the planted columns lift the forward score far above the honest features' score, and the third leaves it where it was. Adding `planted_followup_code` gives a gap of {{out:find-the-planted-leak:honest 19 plus planted_followup_code, gap over honest 19}} (interval {{out:find-the-planted-leak:honest 19 plus planted_followup_code, gap interval}}), and adding `planted_account_opened_30d` gives a gap of {{out:find-the-planted-leak:honest 19 plus planted_account_opened_30d, gap over honest 19}} (interval {{out:find-the-planted-leak:honest 19 plus planted_account_opened_30d, gap interval}}).

Adding `planted_export_batch` leaves the score where it was, at {{out:find-the-planted-leak:honest 19 plus planted_export_batch, forward within-month ROC AUC}} against {{out:find-the-planted-leak:honest 19, forward within-month ROC AUC}} without it, and its gap is {{out:find-the-planted-leak:honest 19 plus planted_export_batch, gap over honest 19}} (interval {{out:find-the-planted-leak:honest 19 plus planted_export_batch, gap interval}}). The interval cannot separate that gap from zero. The batch column is still a leak, because the data card says it is written after the outcomes, but it was generated from the period and not from the outcome, so it holds nothing that could lift a score inside a month. A column can break the timing rule and still leave a score alone, so a score is only one symptom, and the timing question still has to be asked.

The adversarial rule also flags the five honest economic features, and [the answer to that flag](#train-rows-against-later-rows) stands: keeping them is a decision, and the flag is the reason to make it in writing.

The two bars, one at {{out:find-the-planted-leak:one-column flag at}} and one at {{out:find-the-planted-leak:adversarial flag at}}, are judgement. Both are this book's working values for this table, not standards from the field. They would move if the table moved, and the printed scores are what the team should check when they do.

## What the checks miss, and what we decided {#leaks-what-goes-wrong}

The checks in this chapter find only the kinds of leak they test. A [survey of published work across 17 fields](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/), by Kapoor and Narayanan (2023), lists eight kinds of leakage, and the checks in this chapter cover only some of them. The one-column rule tests one column's strength alone. The adversarial rule tests whether a column differs between periods. Neither tests whether the team selected features using the whole table, and the duplicates count is a count, not a flag. A table can pass both checks and still leak through a step that these checks never run.

The leak that matters most in this chapter was known in advance: `duration`, which the first section ruled out. The checks never see it, because it is excluded from the candidates, so the team has to know it from the notes. Reading each column for its timing is a step no rule does for you.

The assumption about the economic columns, [set out in the first section](#ask-when-each-column-is-known), is the one these calls cannot settle, because the notes give update frequencies and not publication dates. The adversarial flag is the nearest the book has to a test, and it tests whether the columns differ between periods, not when they were published. A team with its own table should check each economic value against the day it was published.

The five economic columns describe the same economy, so a model that reads them together probably shares its credit among them. This chapter's examples do not measure that sharing, and [chapter 9](#explain-what-goes-wrong) shows what an importance measured within month can see of these columns, and why it cannot show how credit is shared among them.

A 2026 preprint by Roth, which this chapter has not reproduced, tested 2,047 tabular benchmark datasets and reports that normalisation leakage mattered least, while selection leakage mattered most at practical dataset sizes ([arXiv](https://arxiv.org/abs/2604.04199)). If that holds for tables with a time order too, it fits the small gap here, and it points at feature selection, which none of this chapter's checks tests.

The decisions this chapter made are these:

- `duration` stays out of every model in the book, because it is not known before the call is placed.
- Every preparation that learns from the data is fitted inside a pipeline, on each split's training rows.
- A flag is a question. The one-column flag at {{out:one-column-models:flag at}} and the adversarial flag at {{out:find-the-planted-leak:adversarial flag at}} are judgement.
- The five economic features stay in the model, and the flag on them is answered with when each value is known, not with the rule.

A leak is a fact about a column's timing, and a score can hide it for a long time. The checks in this chapter find the leaks that look like leaks. The team still has to ask, column by column, when each value was written.

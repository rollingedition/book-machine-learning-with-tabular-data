"""Predict five calls from a 200-call context of 2008 calls, with nothing fitted, and check the answer against scikit-learn.

The context is the model: `knn_in_context` takes the five nearest context calls on three standardised numeric columns
and returns the share of them that subscribed. scikit-learn's KNeighborsClassifier, five neighbours, brute force, on the
same standardised columns, gives the same probabilities, so the largest difference prints as 0.000. Nothing is fitted.
"""
from lib import settings  # first: thread limits and warnings apply before numpy and scikit-learn load

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from lib import report
from lib.context import knn_in_context
from lib.data import TARGET, load_calls

COLUMNS = ["age", "campaign", "euribor3m"]
CONTEXT_CALLS, QUERY_CALLS = 200, 5

df = load_calls()
in_2008 = np.flatnonzero(df["call_month"].str.startswith("2008").to_numpy())
picked = np.random.default_rng(settings.SEED).choice(in_2008, size=CONTEXT_CALLS + QUERY_CALLS, replace=False)
context, query = np.sort(picked[:CONTEXT_CALLS]), np.sort(picked[CONTEXT_CALLS:])
x_context, y_context = df.iloc[context][COLUMNS].to_numpy(float), df[TARGET].to_numpy()[context]
x_query = df.iloc[query][COLUMNS].to_numpy(float)

by_hand = knn_in_context(x_context, y_context, x_query, k=5)
scaler = StandardScaler().fit(x_context)
library = KNeighborsClassifier(n_neighbors=5, weights="uniform", algorithm="brute")
library = library.fit(scaler.transform(x_context), y_context).predict_proba(scaler.transform(x_query))[:, 1]

report.show("context calls, 2008", report.count(CONTEXT_CALLS))
report.show("subscribed in the context", report.count(int(y_context.sum())))
report.show("query calls", report.count(QUERY_CALLS))
for number, probability in enumerate(by_hand, start=1):
    report.show(f"query call {number}, probability of subscribing", report.score(probability))
report.show("largest difference from scikit-learn's KNeighborsClassifier", report.score(np.abs(by_hand - library).max()))

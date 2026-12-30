import random, datetime as dt
from app import Engine, RESIDENTS
from ml import train, evaluate

model = train()
r = evaluate(model)
print("Fall F1: %.3f  recall: %.3f  overall accuracy: %.3f" % (r["report"]["fall"]["f1-score"], r["report"]["fall"]["recall"], r["report"]["accuracy"]))
print("Confusion", r["labels"], r["confusion"])
eng, rng = Engine(model), random.Random(42)
for day in range(7):
    for rid, mix in RESIDENTS.items():
        for k in range(40):  # sampled episodes per day
            ts = dt.datetime(2026, 1, 1 + day, 6) + dt.timedelta(minutes=20 * k)
            eng.run(rid, rng.choice(mix), rng.randrange(10**6), ts)
for rid in RESIDENTS:
    print(rid, eng.trend(rid))

"""Контроль ложных находок: по 10 искусственных наборов со связью и без неё.
Запуск из корня: PYTHONPATH=. python scripts/null_control.py"""
from escalation import experiment
from escalation.synthetic import generate
m=[0,0]
for s in range(10):
    d=experiment.run(generate(signal=0.0,seed=100+s),n_boot=300,n_boot_coef=40)["decisions"]; m[0]+=d["main"]; m[1]+=any(d[h] for h in("H1","H2","H3","H4"))
print("null: main",m[0],"/10, sub",m[1],"/10")
p=sum(experiment.run(generate(signal=1.0,seed=200+s),n_boot=300,n_boot_coef=10)["decisions"]["main"] for s in range(10)); print("signal main",p,"/10")

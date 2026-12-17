"""Какой точности оценок ждать при разном объёме выборки (симуляция на искусственных диалогах).
Запуск из корня: PYTHONPATH=. python scripts/precision_simulation.py
Печатает: объём, диалогов в тесте, полуширину 95%-ДИ для основной гипотезы и H1–H3."""
from escalation import experiment
from escalation.synthetic import generate
import numpy as np
for nd,nc in((2000,600),(10000,3000),(20000,6000)):
    R=[]
    for seed in range(3):
        r=experiment.run(generate(nc,nd,seed=seed),n_boot=300,n_boot_coef=10,seed=seed)
        t=r["tests"]; R.append([r["sizes"]["test"]["dialogs"]]+[(t[k]["high"]-t[k]["low"])/2 for k in("main","H1","H2","H3")])
    print(nd,np.round(np.mean(R,0),4),flush=True)

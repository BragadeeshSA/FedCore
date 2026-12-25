# FedCore

Code and results for the paper *FedCore: Fair and Stable Settlement for Energy Communities with Federated Forecasting and On-Chain Audit* by Bragadeesh Srinivasan Ananthanarayanan (corresponding author, sa_bragadeesh@yahoo.co.in), Jayakumar Chandrasekaran and Surendar Madhawa, Dr. APJ Abdul Kalam School of Engineering, Garden City University, Bengaluru, India.

FedCore divides the electricity cost of a community of homes in two stages. One linear program schedules rooftop solar, batteries, shiftable demand, an external renewable plant and the utility, and its multipliers give each home a bill that no group of homes can improve by leaving. Forecast errors are then charged at the suppliers' real tariffs. Homes train the load forecast together without sharing meter data, and a smart contract checks prices, penalties and balance.

![Daily cycle of FedCore](paper/figures/arch.png)

A step-by-step description of the study, and of the code behind each step, is in [PROJECT_FLOW.md](PROJECT_FLOW.md).

## Quick start

```
git clone https://github.com/BragadeeshSA/FedCore.git
cd FedCore
pip install numpy scipy
cd code
python smoke_test.py
```

This needs no download and takes a few seconds. It recomputes the regulator's tariffs and checks Theorems 1 to 3 on small random communities by enumerating every group. `python make_figures.py` (also needs matplotlib) redraws the result figures from the stored results.

## Main results

Cost saving against homes that optimise alone at the retail tariff, with the group-captive wind plant at INR 4.92/kWh:

| | StoreNet | Ausgrid | IIT Bombay |
|---|---|---|---|
| No penalty on forecast errors | 10.7% | 11.8% | 7.2% |
| Penalty of INR 1/kWh, with 95% interval over days | 4.9% [4.4, 5.7] | 7.2% [5.8, 8.6] | 4.1% [3.9, 4.9] |
| Gain from cooperation on equal terms, without and with penalty (points) | 6.1 and 13.5 | 6.8 and 13.6 | 2.9 and 8.6 |

An exact search over all groups on 140 community-days found none that gains by leaving FedCore's day-ahead bills. All tables are in `paper/`.

## Contents

| Path | What it is |
|---|---|
| `code/fedcore/market.py` | Dispatch, prices, day-ahead bills, error settlement, both supplier contracts, comparison rules |
| `code/fedcore/fed.py` | Federated training, personalisation, contribution scores, attacks and privacy noise |
| `code/fedcore/exp.py` | Experiments on one community |
| `code/fedcore/storenet.py`, `ausgrid.py`, `real.py` | Loaders for StoreNet, Ausgrid and IIT Bombay |
| `code/game.py` | Worst group by integer programming, exact nucleolus and Shapley value |
| `code/run_experiments.py` | All main runs, and the monthly banking rule of the Karnataka regulator |
| `code/ausgrid_tests.py`, `ausgrid_price_tests.py` | Robustness, community size, penalty, equipment, feeder and timing tests |
| `code/device_tests.py` | Battery model against the metered StoreNet batteries, and the saving that remains with offline homes and weaker batteries |
| `code/node_test.py` | Runs each StoreNet home as its own program that exchanges messages with the operator on one computer, and compares the result with the simulator (software test, no physical devices) |
| `code/uddin_setup.py` | FedCore in the case described by Uddin et al. (arXiv:2612.25925): 20 Ausgrid homes, New South Wales tariff, no external plant, twelve random draws. The paper uses the case with controlled load included |
| `code/extra_forecasters.py` | Ridge regression, gradient boosting, LSTM, FedPer and the centralised network with fine-tuning |
| `code/wind_tariff.py` | Recomputes the regulator's wind and solar tariffs |
| `code/chain/` | Solidity contract, compiled build, tests and their results |
| `code/results/` | Stored results of all runs (Python pickles; open them only from a copy you trust) |
| `code/make_tables.py`, `make_figures.py` | The result numbers, tables and figures of the paper. The comparison with published studies (`paper/tab_comp.tex`) was compiled by hand |
| `paper/` | The numbers, tables and figures |
| `PROJECT_FLOW.md` | The aim of the project, the steps of the study, the findings and the limits |

## Data

The household data are not redistributed. Please download them from their sources and cite them:

- StoreNet, Ireland: https://doi.org/10.6084/m9.figshare.c.6829134
- Ausgrid solar home electricity data, Australia: https://pierreh.eu/ausgrid-solar-data/ (record: https://data.nsw.gov.au/data/dataset/solar-home-electricty-data)
- SEIL residential data, IIT Bombay, India: https://seil.cse.iitb.ac.in/residential-dataset/

## Reproduce the paper

Run everything in `code/`. The full set takes several hours on two cores.

```
pip install -r ../requirements.txt
python prepare_data.py StoreNet_Data.zip Ausgrid_solar_home_data.zip residential_data.zip
python make_forecasts.py
python extra_forecasters.py $(seq 6001 6004) $(seq 7401 7412) $(seq 5401 5420)
for m in cap cap2 tp supplier game; do python run_experiments.py $m; done
python ausgrid_tests.py
python device_tests.py faults && python device_tests.py summary
python uddin_setup.py
python make_tables.py && python make_figures.py
```

`cap` is the group-captive contract, `tp` the third-party contract, `supplier` the comparison of prices and plant types, and `game` the exact group tests. `cap2` repeats the group and misreporting tests and replaces those parts of `cap`. `make_tables.py` needs the files from the first two steps as well as the stored results.

Contract tests:

```
cd chain && npm install solc@0.8.28 && node compile.js
python test_chain.py dividend && python test_chain.py proportional
```

The stored contract results were run with a captive price of INR 4.85 instead of 4.92. This changes the amounts billed, not the gas or the checks. `fedcore/sim.py` and `helpers_robustness.py` supply a data container and helper functions; no synthetic demand or solar enters the results.

## Licence

MIT, see `LICENSE`. The licence covers the code and the results, not the household datasets.

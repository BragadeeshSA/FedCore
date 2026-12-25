# FedCore: project flow

This document explains what the project set out to do, how the work was carried out step by step, and which part of the code belongs to each step. It is written for a reader who is new to the topic. The commands are in the [README](README.md).

## 1. The problem

Homes with solar panels and batteries can form an **energy community**. They share their own energy and also buy from an external renewable plant and from the utility. Two questions then have to be answered every day:

1. **How is the cost of the planned schedule divided?** The division should be fair enough that no home, and no group of homes, would be better off outside the community.
2. **Who pays when the forecasts are wrong?** Actual use always differs from the plan, and the suppliers charge for the difference at their own tariffs.

FedCore answers both questions in one settlement. Homes train a shared load forecast without giving away their meter data, and a smart contract lets every member check the bills.

## 2. One day in FedCore

```mermaid
flowchart LR
    A["1. Forecast<br/>each home predicts its load<br/>with a federated model"] --> B["2. Dispatch<br/>one linear program schedules<br/>all batteries and sources"]
    B --> C["3. Day-ahead bills<br/>from the hourly prices<br/>of the linear program"]
    C --> D["4. Delivery<br/>meters record the<br/>actual use"]
    D --> E["5. Error settlement<br/>errors charged at the<br/>suppliers' real tariffs"]
    E --> F["6. Audit<br/>smart contract checks prices,<br/>penalties and balance"]
```

| Step | What happens | Code |
|---|---|---|
| 1. Forecast | Homes send model updates, not data. The common model is then fine-tuned in each home | `code/fedcore/fed.py` |
| 2. Dispatch | The lowest-cost schedule for solar, batteries, shiftable load, the external plant and the utility | `solve` in `code/fedcore/market.py` |
| 3. Day-ahead bills | The hourly prices of the linear program give each home a bill. The bills add up exactly to the cost | `solve` in `code/fedcore/market.py` |
| 4. and 5. Errors | The extra cost is recovered exactly. Two rules are offered: *proportional* (the default) and *dividend* | `realtime` in `code/fedcore/market.py` |
| 6. Audit | Only commitments and totals are stored, so the daily cost does not grow with the number of homes | `code/chain/FedCore.sol` |

## 3. How the study was carried out

```mermaid
flowchart TD
    D1["Three public datasets<br/>StoreNet, Ausgrid, IIT Bombay"] --> P["Data preparation"]
    T["Tariff orders of the<br/>Karnataka regulator"] --> S["Prices of the two<br/>supply contracts"]
    P --> F["Forecasts<br/>federated and eight others"]
    F --> M["Main experiments<br/>cost, bills, errors"]
    S --> M
    M --> G["Stability and fairness<br/>search over all groups"]
    M --> R["Robustness<br/>penalty, equipment, attacks, feeder"]
    M --> V["Closeness to practice<br/>batteries, separate programs, faults"]
    M --> C["Comparison with<br/>published studies"]
    M --> B["Smart contract tests<br/>gas and violations"]
    G --> O["Tables, figures and<br/>numbers of the paper"]
    R --> O
    V --> O
    C --> O
    B --> O
```

### Step 1: Prepare the data
Three metered datasets are used one after the other, and each answers a different question.

| Dataset | Homes used | Question |
|---|---|---|
| StoreNet, Ireland | 20, one real community with metered batteries | Does the model agree with a real community? |
| Ausgrid, Australia | 289, in communities of 96 | Do the results hold at a larger scale? |
| IIT Bombay, India | 24, one real building | Do the findings carry over to Indian homes? |

![The three studies](paper/figures/flow.png)

The records are averaged to hourly values, and days with logging faults are left out. The household data are not part of this repository.
*Code:* `prepare_data.py`, `fedcore/storenet.py`, `fedcore/ausgrid.py`, `fedcore/real.py`

### Step 2: Find realistic prices
The tariffs come from the orders of the Karnataka regulator. Two contracts for the external plant are compared: **group captive** (INR 4.92/kWh, the members own a share of the plant) and **third party** (INR 6.15/kWh). The generation tariffs are recalculated as a check.
*Code:* `wind_tariff.py`, class `Tariff` in `fedcore/market.py`

### Step 3: Train the forecasts
The federated model is compared with eight others, among them local and centralised networks, ridge regression, gradient boosting and an LSTM.
*Code:* `make_forecasts.py`, `extra_forecasters.py`

### Step 4: Run the main experiments
FedCore is compared with homes that optimise alone. The case with and the case without a penalty on forecast errors are both computed, so that the effect of cooperation can be separated from the effect of a cheaper supplier.
*Code:* `run_experiments.py cap`, `cap2`, `tp` and `supplier`

### Step 5: Test stability and fairness
In communities of ten homes, all 1023 groups are checked. In full communities, the group that is treated worst is found exactly by integer programming. The bills are compared with the Shapley value, the nucleolus and two common pricing rules.
*Code:* `game.py` through `run_experiments.py game`

### Step 6: Test robustness
The penalty, the export rate, the share of homes with solar and batteries, the community size, attacks on the training and the voltage on a benchmark feeder are varied.
*Code:* `ausgrid_tests.py`, `ausgrid_price_tests.py`

### Step 7: Test closeness to practice
Three tests show how far the simulation can be trusted:
- the battery model is fitted to six months of the StoreNet batteries and tested on the next six;
- each StoreNet home runs as its own program and exchanges messages with the operator over network connections;
- the saving is recalculated with homes offline and batteries weaker than planned.

*Code:* `device_tests.py`, `node_test.py`

### Step 8: Compare with published work
FedCore is run in the case described by Uddin *et al.* (arXiv:2612.25925), with 20 Ausgrid homes and an Australian tariff.
*Code:* `uddin_setup.py`

### Step 9: Test the smart contract
The cost of each operation is measured on a local Ethereum virtual machine. Sixteen kinds of violation are attempted, such as forged meter data and altered bills.
*Code:* `chain/FedCore.sol`, `chain/test_chain.py`

### Step 10: Write the tables and figures
The result numbers and figures are written from the stored results. The one exception is the comparison table `paper/tab_comp.tex`: it also contains values reported in other papers and was compiled by hand. `make_tables.py` also needs the prepared data and forecasts of Steps 1 and 3.
*Code:* `make_tables.py`, `make_figures.py`

## 4. What was found

Values are given in the order StoreNet, Ausgrid, IIT Bombay.

| Question | Result |
|---|---|
| Does any group gain by leaving the day-ahead settlement? | None, in an exact search on 140 community-days. Under two common pricing rules, some group gains on every day |
| How much is saved against homes that optimise alone at the retail tariff? | 10.7, 11.8 and 7.2 % without a penalty on errors; 4.9, 7.2 and 4.1 % with INR 1/kWh |
| Which supply contract is better? | Group captive wind. The third-party contract gave no advantage over having no external plant |
| Is federated learning as accurate as pooled data? | Yes. Its benefit is privacy, not higher accuracy |
| Does the battery model match real batteries? | The total over six months is 0.5 % low, and 17 of 20 homes are within 5 %. Single days are less exact |
| What remains if devices do not work as planned? | 4.2, 6.0 and 3.7 % with a tenth of the homes offline and weaker batteries |
| How does it compare in a published case? | 22.2 % saving; 16.1 % is reported for the method of that study. The repeated case is slightly more favourable: its simplest rule saves 10.4 % here and 8.4 % in the study |

## 5. Limits of the work

- No trial with physical devices was made. The home programs were run on one computer.
- The batteries in Ausgrid and IIT Bombay are assumed, and the Irish and Australian homes are billed at Indian prices.
- The saving depends on the tariffs, on the penalty and on the price of the plant.
- After delivery, some groups can still gain slightly from leaving. The paper proves a limit for this gain and shows that no rule removes it without paying members for deviating.
- Gas was measured on a local virtual machine, so fees and delay on a public network are not known.

## 6. Where to start

| Aim | Start with |
|---|---|
| See that the code works | `python smoke_test.py` in `code/` (no download, a few seconds) |
| Understand the method | `code/fedcore/market.py`, then `code/chain/FedCore.sol` |
| Redraw the figures | `python make_figures.py` in `code/` (uses the stored results) |
| Repeat the whole study | "Reproduce the paper" in the [README](README.md) |

The code was written with the help of Claude (Anthropic), as stated in the paper.

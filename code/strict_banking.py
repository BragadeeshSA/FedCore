
import os; os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325",SUPPLY="cap")
import numpy as np, sys; sys.argv=["x","cap"]
import run_experiments as R, fedcore.exp as E, fedcore.market as M
def strict(net,A,s):
    c=E.forecasts(s)[0]; D=c.get("days",E.DAYS); return R.strict(net,A,D,M.Tariff(kind="cap",ipp=c["ipp"]))

import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325")
import fedcore.exp as E
for s in [*range(6001,6005),*range(7401,7413),*range(5401,5421),*range(7501,7507),5501]: E.forecasts(s); print(s,flush=True)

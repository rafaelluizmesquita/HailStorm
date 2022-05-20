import numpy as np
import pandas as pd
from datetime import datetime,timedelta
def load_attitude_data(tlaunch=datetime(2016, 12, 25, 17, 10, 0)):

    csvDir = '../data/'
    csvFile = 'attitudedata.csv'

    attSol = pd.read_csv(csvDir+csvFile, skiprows=0)

    oldTimeCol = 'time'
    newTimeCol = 'Time'

    cols = attSol.columns.tolist()
    cols = [colName.lstrip(' ') for colName in cols]

    cols[0] = newTimeCol
    attSol.columns = cols

    # Get utc, put at front
    utc = np.array([tlaunch+timedelta(0, tVal)
                    for tVal in attSol[newTimeCol].values])

    attSol['utc'] = utc
    cols = attSol.columns.tolist()
    cols = cols[-1:] + cols[:-1]
    attSol = attSol[cols].copy()

    # attSol.set_index(utc, inplace=True)
    # attSol.index.name = 'utc'

    attSol.set_index(newTimeCol, inplace=True)

    drop_duplicates =True
    if drop_duplicates:
        dupeInds = np.where(attSol.index.duplicated())[0]
        if dupeInds.size > 0:
            print("Dropping dupes ...")
            attSol = attSol.loc[~attSol.index.duplicated(keep='first')]

    return attSol

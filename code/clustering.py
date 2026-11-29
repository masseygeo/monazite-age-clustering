
import numpy as np
import pandas as pd



def manual_assign_labels(
        df, 
        intervals, 
        label_col='label'
        ):
    
    df = df.copy()
    df[label_col] = -1
    for k, (lower, upper) in enumerate(intervals):
        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
        mask = (df['age'] >= lower) & (df['age'] < upper)
        df.loc[mask, label_col] = k
    return df
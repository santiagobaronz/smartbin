# generate_data.py
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate(n=2000, seed=42):
    np.random.seed(seed)
    base = []
    for i in range(n):
        ts = datetime.now() - timedelta(hours=np.random.randint(0, 24*30))
        hour = ts.hour
        dow = ts.weekday()
        temp = 15 + 10*np.sin(hour/24*2*np.pi) + np.random.randn()*2
        level = np.clip(np.random.beta(2,5)*100 + (dow>=5)*10, 0, 100) # more fill on weekends
        # time until full (hours) = simple function (higher level -> smaller time)
        noise = np.random.randn()*6
        time_to_full = max(0.5, (100-level)/ (0.8 + 0.01*temp) + noise)
        will_fill_24h = int(time_to_full <= 24)
        base.append(dict(ts=ts, hour=hour, dow=dow, temp=temp, level=level,
                         time_to_full=time_to_full, will_fill_24h=will_fill_24h))
    df = pd.DataFrame(base)
    return df

if __name__ == "__main__":
    df = generate(3000)
    df.to_csv("data/smartbin_data.csv", index=False)
    print("saved data/smartbin_data.csv")

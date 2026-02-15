import pandas as pd
from datetime import datetime

path=r"C:/Users/Volodymyr/Downloads/GOOG_2004-08-19_2025-08-20.csv"
df=pd.read_csv(path, on_bad_lines='skip')
df=df.drop(0)
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['month_year'] = df['date'].dt.month.astype(str) + '.' + df['date'].dt.year.astype(str)

date_dummies = pd.get_dummies(df['month_year'], prefix='date')
df = pd.concat([df, date_dummies], axis=1)
df = df.drop(['date', 'month_year'], axis=1)
df=df.astype('float32')
#print(df.head(), df.dtypes)


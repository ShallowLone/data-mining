import pandas as pd
# 读取数据
data = pd.read_csv("spotify_songs.csv")
# 数据速览
# Display all column names
print(data.columns)
# Display the first 5 rows with all columns
print(data.iloc[:, :25].head())

# 数据基本信息
data.info()
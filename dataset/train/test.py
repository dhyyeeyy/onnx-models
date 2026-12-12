import pandas as pd
dfcsv = pd.read_csv("onnx-models/dataset/train/Exness_XAUUSD_2019.zip")
df = pd.read_parquet("F:/FINRL/onnx-models/dataset/train/Exness_XAUUSD_2019.parquet")

print("--------------------------")
print(df.head(5))
print("--------------------------")
print(dfcsv.head(5))
import pandas as pd

df = pd.read_csv("KAG_energydata_complete.csv")

print(df.head())
print(df.shape)

# Check missing values
print(df.isnull().sum())

# Check duplicates
print("Duplicate rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

print("After removing duplicates:", df.shape)

import matplotlib.pyplot as plt

plt.figure()
plt.plot(df['Appliances'])
plt.title("Energy Usage Over Time")
plt.xlabel("Time Index")
plt.ylabel("Appliances Energy")
plt.show()


df['date'] = pd.to_datetime(df['date'])
df['Hour'] = df['date'].dt.hour

df.groupby('Hour')['Appliances'].mean().plot(kind='bar')
plt.title("Average Energy Usage by Hour")
plt.xlabel("Hour")
plt.ylabel("Energy")
plt.show()


labels = ['Appliances', 'Lights']
sizes = [df['Appliances'].sum(), df['lights'].sum()]

plt.pie(sizes, labels=labels, autopct='%1.1f%%')
plt.title("Energy Distribution")
plt.show()


import seaborn as sns

plt.figure()
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
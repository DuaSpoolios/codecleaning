import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import MultiLabelBinarizer

#1. LOAD DATA
df= pd.read_csv("data/popular_anime.csv")
print("Original Shape:", df.shape)
print(df.head())

#2. REMOVE DUPLICATES
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)

#3. HANDLE MISSING VALUES
# Drop any row missing important info (score OR genres)
df = df.dropna(subset=['score', 'genres'])

#Fill missing numeric values (episodes) with median
df['episodes'] = df['episodes'].fillna(df['episodes'].median())

#4. FIX DATA TYPES
df['aired_from'] = pd.to_datetime(df['aired_from'], errors='coerce')
df['aired_to'] = pd.to_datetime(df['aired_to'], errors='coerce')
df['episodes'] = pd.to_numeric(df['episodes'], errors='coerce')
df['score'] = pd.to_numeric(df['score'], errors='coerce')

#5. SPLIT GENRES
df['genres'] = df['genres'].str.split(', ')

mlb = MultiLabelBinarizer()
genre_df = pd.DataFrame(mlb.fit_transform(df['genres']), columns=mlb.classes_)
df = pd.concat([df, genre_df], axis=1)

#6. NORMALIZE SCORE (optional but good for modeling)
scaler = MinMaxScaler()
df['score_normalized'] = scaler.fit_transform(df[['score']])

#7. FINAL COLUMN SELECTION
# Keep only useful columns for modeling
clean_df = df.drop(columns=['image','trailer','synopsis'], errors='ignore')

#8. SAVE CLEANED FILE
clean_df.to_csv("data/clean_popular_anime.csv", index=False)
print("Saved cleaned dataset! Shape:", clean_df.shape)
print(clean_df.head())

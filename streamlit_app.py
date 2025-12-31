import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("spotify_songs.csv")

# -----------------------------
# Feature Selection & Scaling
# -----------------------------
features = [
    'danceability', 'energy', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# KMeans Clustering
# -----------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_songs(song_name, n=5):
    if song_name not in df['track_name'].values:
        return pd.DataFrame({"Message": ["Song not found"]})

    cluster = df[df['track_name'] == song_name]['cluster'].values[0]

    recommendations = df[
        (df['cluster'] == cluster) &
        (df['track_name'] != song_name)
    ][['track_name', 'track_artist', 'playlist_genre']].head(n)

    return recommendations

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎵 Spotify Song Recommendation System")
st.write("Select a song to get similar song recommendations.")

song_list = sorted(df['track_name'].dropna().astype(str).unique())
selected_song = st.selectbox("Choose a song:", song_list)

if st.button("Recommend Songs"):
    st.subheader("Recommended Songs")
    result = recommend_songs(selected_song)
    st.dataframe(result)



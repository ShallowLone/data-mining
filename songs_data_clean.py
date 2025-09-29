# 数据工具库
import pandas as pd
import re
# 歌词处理的nlp工具库
import nltk
from nltk.corpus import stopwords
from collections import Counter

# 下载 stopwords 数据
nltk.download('stopwords')

# 读取数据
data = pd.read_csv("spotify_songs.csv")

# 字段选择
keep_cols = [x for x in data.columns if not x.startswith("track") and not x.startswith("playlist")]
keep_cols.append("playlist_genre")
df = data[keep_cols].copy()

# 只保留英文歌曲
subdf = df[(df.language == "en") & (df.playlist_genre != "latin")].copy().drop(columns = "language")

# 歌词规整化，全部小写
pattern = r"[^a-zA-Z ]"
subdf.lyrics = subdf.lyrics.apply(lambda x: re.sub(pattern, "", x.lower()))

# 移除停用词
subdf.lyrics = subdf.lyrics.apply(lambda x: ' '.join([word for word in x.split() if word not in (stopwords.words("english"))]))

# 查看歌词中的词汇出现的频次
# 连接所有歌词
all_text = " ".join(subdf.lyrics)

# 统计词频
word_count = Counter(all_text.split())

# 如果一个词在200首以上的歌里都出现，则保留，否则视作低频过滤掉
keep_words = [k for k, v in word_count.items() if v > 200]

# 构建一个副本
lyricdf = subdf.copy().reset_index(drop=True)

# 字段名称规范化
lyricdf.columns = ["audio_" + x if not x in ["lyrics", "playlist_genre"] else x for x in lyricdf.columns]

# 歌词内容
lyricdf.lyrics = lyricdf.lyrics.apply(lambda x: Counter([word for word in x.split() if word in keep_words]))

# 构建词汇词频 DataFrame
unpacked_lyrics = pd.DataFrame.from_records(lyricdf.lyrics).add_prefix("lyrics_")

# 缺失填充为 0
unpacked_lyrics = unpacked_lyrics.fillna(0)

# 拼接并删除原始歌词列
lyricdf = pd.concat([lyricdf, unpacked_lyrics], axis=1).drop(columns="lyrics")

# 排序
reordered_cols = [col for col in lyricdf.columns if not col.startswith("lyrics_")] + sorted([col for col in lyricdf.columns if col.startswith("lyrics_")])
lyricdf = lyricdf[reordered_cols]

# 存储为新的 csv 文件
lyricdf.to_csv("music_data.csv", index=False)

from sklearn.manifold import TSNE
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# 读取数据
data = pd.read_csv("music_data.csv")

# 切分为音频与歌词
audio = data[[x for x in data.columns if x.startswith("audio")]]
lyric = data[[x for x in data.columns if x.startswith("lyric")]]
# 特征字段
y = data.playlist_genre

# 数据幅度缩放
scaler = MinMaxScaler()
audio_features = scaler.fit_transform(audio)
lyric_features = scaler.fit_transform(lyric)

# PCA降维
pca = PCA()
lyric_pca = pca.fit_transform(lyric_features)
var_explained_ratio = pca.explained_variance_ratio_

# 绘制图形
fig, ax = plt.subplots()
plt.margins(x=0.01)

cum_var_explained = np.cumsum(var_explained_ratio)

# 绘制累积方差解释率
ax.fill_between(range(len(cum_var_explained)), cum_var_explained,
                alpha=0.4, color="tab:orange", label="Cum. Var.")
ax.set_ylim(0, 1)

# 绘制单个主成分的方差解释率
ax2 = ax.twinx()
ax2.plot(range(len(var_explained_ratio)), var_explained_ratio,
         alpha=1, color="tab:blue", lw=4, ls="--", label="Var per PC")
ax2.set_ylim(0, 0.005)

ax.hlines(0.6, 0, var_explained_ratio.shape[0], color="tab:green", lw=3, alpha=0.6, ls=":")
ax.hlines(0.8, 0, var_explained_ratio.shape[0], color="tab:green", lw=3, alpha=0.6, ls=":")

# 添加图例
lines, labels = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines + lines2, labels + labels2)

# 设置百分比格式
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1))

ax.set_ylabel("Cum. Prop. of Variance Explained")
ax2.set_ylabel("Prop. of Variance Explained per PC", rotation=270, labelpad=30)
ax.set_title("Variance Explained by Number of Principal Components")
ax.set_xlabel("Number of Principal Components")

plt.show()

# t-SNE 数据处理
tsne_processed = pd.concat([
    pd.Series(y, name="genre"),
    pd.DataFrame(audio_features, columns=audio.columns),
    pd.DataFrame(lyric_pca).add_prefix("lyrics_pc_")
], axis=1)

# t-SNE 降维及绘制
all_tsne = pd.DataFrame()

for cutoff in ["1806", "1000", "500", "100"]:
    # 创建 t-SNE 对象
    tsne = TSNE(init="random", learning_rate="auto")
    # 使用 t-SNE 进行降维，排除 y 标签列
    tsne_results = tsne.fit_transform(tsne_processed.loc[:, "audio_danceability":f"lyrics_pc_{cutoff}"])

    # 显示较好格式的 Cutoff 名称
    if cutoff == "1806":
        cutoff = "All 1806"

    tsne_df = pd.DataFrame({
        "y": y,
        "tsne-2d-one": tsne_results[:, 0],
        "tsne-2d-two": tsne_results[:, 1],
        "Cutoff": cutoff
    })

    # 保存结果
    all_tsne = pd.concat([all_tsne, tsne_df], axis=0)

# 使用 FacetGrid 绘图
g = sns.FacetGrid(all_tsne, col="Cutoff", hue="y", col_wrap=2, height=6, palette=sns.color_palette("hls", 4))

# 绘制散点图
g.map(sns.scatterplot, "tsne-2d-one", "tsne-2d-two", alpha=0.3)

# 添加标题和图例
g.fig.suptitle("t-SNE Plots vs Number of Principal Components Included", y=1)
g.add_legend()

# 显示图像
plt.show()

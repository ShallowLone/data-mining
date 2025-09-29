# 导入通用库
import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
# from sklearn.metrics import f1_score
import lightgbm as lgb
from optuna.integration import LightGBMPruningCallback
from keras.layers import Dense, Input, LeakyReLU, BatchNormalization
from keras.callbacks import EarlyStopping
from keras import Model
from sklearn.metrics import confusion_matrix, f1_score
import seaborn as sns
import matplotlib.pyplot as plt

# 读取数据
data = pd.read_csv("music_data.csv")


# 定义自编码器
def autoencode(lyric_tr, n_components):
    """自编码器：用于歌词特征降维"""
    n_inputs = lyric_tr.shape[1]

    # 定义encoder
    visible = Input(shape=(n_inputs,))
    e = Dense(n_inputs * 2)(visible)
    e = BatchNormalization()(e)
    e = LeakyReLU()(e)

    e = Dense(n_inputs)(e)
    e = BatchNormalization()(e)
    e = LeakyReLU()(e)

    bottleneck = Dense(n_components)(e)

    # 定义decoder
    d = Dense(n_inputs)(bottleneck)
    d = BatchNormalization()(d)
    d = LeakyReLU()(d)

    d = Dense(n_inputs * 2)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU()(d)

    output = Dense(n_inputs, activation='linear')(d)

    # 编译模型
    model = Model(inputs=visible, outputs=output)
    model.compile(optimizer='adam', loss='mse')

    # 训练模型
    callbacks = EarlyStopping(patience=20, restore_best_weights=True)
    model.fit(lyric_tr, lyric_tr, epochs=200, batch_size=16, verbose=1, validation_split=0.2, callbacks=callbacks)

    # 获取encoder
    encoder = Model(inputs=visible, outputs=bottleneck)
    return encoder


# 数据预处理
def pre_process(train, test, reduction_method="pca", n_components=400):
    """对数据进行预处理"""

    # 提取标签与特征
    y_train = train.playlist_genre
    y_test = test.playlist_genre
    X_train = train.drop(columns="playlist_genre")
    X_test = test.drop(columns="playlist_genre")

    # 标签编码
    label_encoder = LabelEncoder()
    label_train = label_encoder.fit_transform(y_train)
    label_test = label_encoder.transform(y_test)

    # 数据归一化
    scaler = MinMaxScaler()
    X_norm_tr = scaler.fit_transform(X_train)
    X_norm_te = scaler.transform(X_test)

    X_norm_tr = pd.DataFrame(X_norm_tr, columns=X_train.columns)
    X_norm_te = pd.DataFrame(X_norm_te, columns=X_test.columns)

    # 处理音频类别型特征
    X_norm_tr["audio_mode"] = X_train["audio_mode"].astype("category").reset_index(drop=True)
    X_norm_tr["audio_key"] = X_train["audio_key"].astype("category").reset_index(drop=True)
    X_norm_te["audio_mode"] = X_test["audio_mode"].astype("category").reset_index(drop=True)
    X_norm_te["audio_key"] = X_test["audio_key"].astype("category").reset_index(drop=True)

    # 歌词特征提取
    lyric_tr = X_norm_tr.loc[:, "lyrics_aah":]
    lyric_te = X_norm_te.loc[:, "lyrics_aah":]

    # 降维方法选择
    if reduction_method == "pca":
        pca = PCA(n_components)
        reduced_tr = pd.DataFrame(pca.fit_transform(lyric_tr)).add_prefix("lyrics_pca_")
        reduced_te = pd.DataFrame(pca.transform(lyric_te)).add_prefix("lyrics_pca_")
    elif reduction_method == "svd":
        svd = TruncatedSVD(n_components)
        reduced_tr = pd.DataFrame(svd.fit_transform(lyric_tr)).add_prefix("lyrics_svd_")
        reduced_te = pd.DataFrame(svd.transform(lyric_te)).add_prefix("lyrics_svd_")
    elif reduction_method == "keras":
        encoder = autoencode(lyric_tr, n_components)
        reduced_tr = pd.DataFrame(encoder.predict(lyric_tr)).add_prefix("lyrics_keras_")
        reduced_te = pd.DataFrame(encoder.predict(lyric_te)).add_prefix("lyrics_keras_")

    # 合并音频特征和降维后的歌词特征
    X_norm_tr = pd.concat([X_norm_tr.loc[:, :"audio_duration_ms"], reduced_tr], axis=1)
    X_norm_te = pd.concat([X_norm_te.loc[:, :"audio_duration_ms"], reduced_te], axis=1)

    return X_norm_tr, label_train, X_norm_te, label_test, label_encoder


# 分层切分数据
train_raw, test_raw = train_test_split(data, test_size=0.2, shuffle=True, random_state=42, stratify=data.playlist_genre)

# 设置降维维度
n_components = 500
reduction_method = "pca"

# 预处理数据
X_train, y_train, X_test, y_test, label_encoder = pre_process(train_raw, test_raw, reduction_method=reduction_method,
                                                              n_components=n_components)


# 定义F1评估函数
def lgb_f1_score(preds, data):
    labels = data.get_label()
    preds = preds.reshape(5, -1).T
    preds = preds.argmax(axis=1)
    f_score = f1_score(labels, preds, average='macro')
    return 'f1_score', f_score, True


# 固定的LightGBM参数
fixed_params = {
    'objective': 'multiclass',
    'metric': "None",
    'num_class': 5,
    'verbosity': -1,
}


# 定义目标函数
def objective(trial, X, y):
    # 候选超参数
    param = {**fixed_params,
             'boosting_type': 'gbdt',
             'num_leaves': trial.suggest_int('num_leaves', 2, 3000, step=20),
             'feature_fraction': trial.suggest_float('feature_fraction', 0.2, 0.99, step=0.05),
             'bagging_fraction': trial.suggest_float('bagging_fraction', 0.2, 0.99, step=0.05),
             'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
             'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
             'n_estimators': trial.suggest_int('n_estimators', 200, 5000),
             'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
             'max_depth': trial.suggest_int('max_depth', 3, 12),
             'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 2000, step=5),
             'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
             'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
             'min_gain_to_split': trial.suggest_float('min_gain_to_split', 0, 10),
             'max_bin': trial.suggest_int('max_bin', 200, 300),
             }

    # 5折交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True)
    cv_scores = np.empty(5)

    for idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train_cv, X_test_cv = X.iloc[train_idx], X.iloc[test_idx]
        y_train_cv, y_test_cv = y[train_idx], y[test_idx]

        train_data = lgb.Dataset(X_train_cv, label=y_train_cv, categorical_feature="auto")
        val_data = lgb.Dataset(X_test_cv, label=y_test_cv, categorical_feature="auto", reference=train_data)

        # 训练模型
        model = lgb.train(params=param, train_set=train_data, valid_sets=val_data,
                          callbacks=[LightGBMPruningCallback(trial, "f1_score"),
                                     lgb.log_evaluation(period=100),
                                     lgb.early_stopping(50)],
                          feval=lgb_f1_score)

        # 预测与计算f1得分
        preds = np.argmax(model.predict(X_test_cv), axis=1)
        cv_scores[idx] = f1_score(y_test_cv, preds, average="macro")

    return np.mean(cv_scores)


# 超参数优化
n_trials = 200
study = optuna.create_study(direction="maximize", study_name="LGBM Classifier",
                            pruner=optuna.pruners.HyperbandPruner())
study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=n_trials)

# 可视化结果
from optuna.visualization import plot_param_importances, plot_parallel_coordinate, plot_optimization_history

plot_param_importances(study).show()
plot_parallel_coordinate(study).show()
plot_optimization_history(study).show()

# 打印最佳参数
print("Best params: ", study.best_params)

# 训练最终模型
best_params = {**fixed_params, **study.best_params}
final_model = lgb.LGBMClassifier(**best_params)
final_model.fit(X_train, y_train)

# 测试集预测
predictions = final_model.predict(X_test)

# 计算f1得分
f1 = f1_score(y_test, predictions, average="macro")
print(f"F1 score on test set: {f1}")

# 计算混淆矩阵
conf_matrix = confusion_matrix(y_test, predictions)

# 打印混淆矩阵
print("Confusion Matrix:")
print(conf_matrix)

# 可视化混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Confusion Matrix')
plt.show()
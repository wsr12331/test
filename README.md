# test
import pickle
import numpy as np
import pandas as pd
import jieba
import re
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import StratifiedKFold


def load_model(model_path="fraud_model.pkl"):
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
    return data['vectorizer'], data['tfidf_matrix'], data['stopwords']


def preprocess(text, stopwords):
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    words = jieba.lcut(text)
    words = [w for w in words if w not in stopwords and len(w) > 1]
    return ' '.join(words)


def predict(text, vectorizer, tfidf_matrix, stopwords, threshold=0.70):
    """
    预测单条短信是否为诈骗
    返回: (相似度分数, 预测类别 1-诈骗, 0-正常)
    """
    proc = preprocess(text, stopwords)
    vec = vectorizer.transform([proc])
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity(vec, tfidf_matrix)[0]
    max_sim = np.max(sims)
    pred = 1 if max_sim >= threshold else 0
    return max_sim, pred


def evaluate_model(test_df, vectorizer, tfidf_matrix, stopwords, threshold=0.70):
    """
    测试集评估
    test_df: DataFrame，必须包含 '短信内容' 和 '标签' 列
    返回: 各项指标字典
    """
    texts = test_df['短信内容'].tolist()
    y_true = test_df['标签'].tolist()
    y_pred = []
    sim_scores = []
    for text in texts:
        sim, pred = predict(text, vectorizer, tfidf_matrix, stopwords, threshold)
        y_pred.append(pred)
        sim_scores.append(sim)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("=" * 60)
    print(f"测试集评估结果 (阈值 = {threshold})")
    print("=" * 60)
    print(f"准确率 (Accuracy):  {acc:.4f}")
    print(f"精确率 (Precision): {prec:.4f}")
    print(f"召回率 (Recall):    {rec:.4f}")
    print(f"F1分数 (F1-score):  {f1:.4f}")
    print("\n混淆矩阵:")
    print(cm)
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=['正常(0)', '诈骗(1)']))
    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'cm': cm}


def find_best_threshold(val_df, vectorizer, tfidf_matrix, stopwords, thresholds):
    """在验证集上遍历阈值，返回最佳阈值（基于F1分数）"""
    texts = val_df['短信内容'].tolist()
    y_true = val_df['标签'].tolist()
    best_f1 = 0
    best_th = 0.70
    for th in thresholds:
        y_pred = []
        for text in texts:
            _, pred = predict(text, vectorizer, tfidf_matrix, stopwords, th)
            y_pred.append(pred)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    print(f"最佳阈值: {best_th:.2f} (F1={best_f1:.4f})")
    return best_th


def cross_validate(all_data, vectorizer, tfidf_matrix, stopwords, n_splits=5):
    """
    使用保存的模型进行交叉验证（注意：这里只评估，不重新训练模型）
    实际交叉验证需要重新训练，但这里演示如何使用已有模型在多个划分上评估
    """
    X = all_data['短信内容'].tolist()
    y = all_data['标签'].tolist()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_f1 = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        # 注意：这里使用的模型是固定的（用原始训练集训练的），
        # 真正的交叉验证应该在每一折上重新训练模型。
        # 此处的演示只是为了展示不同测试子集上的性能波动。
        test_df = all_data.iloc[test_idx]
        metrics = evaluate_model(test_df, vectorizer, tfidf_matrix, stopwords)
        fold_f1.append(metrics['f1'])
        print(f"Fold {fold + 1} F1: {metrics['f1']:.4f}")
    print(f"平均F1: {np.mean(fold_f1):.4f} (+/- {np.std(fold_f1):.4f})")


if __name__ == "__main__":
    vectorizer, tfidf_matrix, stopwords = load_model("fraud_model.pkl")
    print("模型加载成功。")

    test_file = "virtual_sms_data.csv"  # 或 .csv
    try:
        if test_file.endswith('.xlsx'):
            test_df = pd.read_excel(test_file)
        else:
            test_df = pd.read_csv(test_file, encoding='utf-8')
    except FileNotFoundError:
        print("错误：未找到测试数据文件，请准备 test_data.xlsx 或 test_data.csv")
        exit(1)

  
    if '短信内容' not in test_df.columns or '标签' not in test_df.columns:
        print("错误：测试数据必须包含 '短信内容' 和 '标签' 列")
        exit(1)
    evaluate_model(test_df, vectorizer, tfidf_matrix, stopwords, threshold=0.7)

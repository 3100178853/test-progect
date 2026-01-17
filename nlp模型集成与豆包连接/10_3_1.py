import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Embedding, LSTM, Dropout
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# -------------------------- 路径配置（适配当前项目结构） --------------------------
# 数据集路径：AI_QuestionAnswering/data/下的文件
train_dir = "../data/cnews.train.txt"
test_dir = "../data/cnews.test.txt"
val_dir = "../data/cnews.val.txt"
vocab_dir = "../data/cnews.vocab.txt"
# 模型保存路径：AI_QuestionAnswering/tmp/
save_dir = "../tmp"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
model_save_path = os.path.join(save_dir, "my_model.h5")


# -------------------------- 工具函数 --------------------------
def open_file(filename, mode='r'):
    """打开文件（兼容不同编码）"""
    return open(filename, mode, encoding='utf-8', errors='ignore')


def read_file(filename):
    """读取文件：按行解析为文本和标签"""
    contents, labels = [], []
    with open_file(filename) as f:
        for line in f:
            try:
                label, content = line.strip().split('\t')
                contents.append(content)
                labels.append(label)
            except:
                continue
    return contents, labels


def build_vocab(train_dir, vocab_dir, vocab_size=5000):
    """构建词汇表"""
    data_train, _ = read_file(train_dir)
    all_data = []
    for content in data_train:
        all_data.extend(list(content))

    # 统计词频并排序
    word_count = pd.Series(all_data).value_counts()
    word_count = word_count[:vocab_size - 1]  # 预留一个位置给未知词
    word_count.index = range(1, len(word_count) + 1)
    word_count.index.name = 'id'
    word_count.to_csv(vocab_dir, header=['count'])


def read_vocab(vocab_dir):
    """读取词汇表：返回{词:id}和{id:词}"""
    word_to_id = {}
    with open_file(vocab_dir) as f:
        next(f)  # 跳过表头
        for line in f:
            try:
                id_, word, _ = line.strip().split()
                word_to_id[word] = int(id_)
            except:
                continue
    id_to_word = {v: k for k, v in word_to_id.items()}
    return word_to_id, id_to_word


def read_category():
    """读取分类类别：返回{类别:id}和{id:类别}"""
    categories = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']
    cat_to_id = dict(zip(categories, range(len(categories))))
    id_to_cat = {v: k for k, v in cat_to_id.items()}
    return cat_to_id, id_to_cat


def process_file(filename, word_to_id, cat_to_id, max_length=600):
    """处理文件：将文本转为id序列，标签转为id"""
    contents, labels = read_file(filename)
    data_id, label_id = [], []
    for i in range(len(contents)):
        # 文本转id（未知词用0表示）
        data_id.append([word_to_id[x] if x in word_to_id else 0 for x in list(contents[i])])
        # 标签转id
        label_id.append(cat_to_id[labels[i]])
    # 序列填充/截断到固定长度
    x_pad = sequence.pad_sequences(data_id, maxlen=max_length)
    y_pad = tf.keras.utils.to_categorical(label_id, num_classes=len(cat_to_id))
    return x_pad, y_pad


def get_data(train_dir, test_dir, val_dir, vocab_dir, max_length=600):
    """获取训练/测试/验证数据"""
    # 构建词汇表（如果不存在）
    if not os.path.exists(vocab_dir):
        build_vocab(train_dir, vocab_dir)
    # 读取词汇表和类别
    word_to_id, _ = read_vocab(vocab_dir)
    cat_to_id, _ = read_category()
    # 处理数据
    x_train, y_train = process_file(train_dir, word_to_id, cat_to_id, max_length)
    x_test, y_test = process_file(test_dir, word_to_id, cat_to_id, max_length)
    x_val, y_val = process_file(val_dir, word_to_id, cat_to_id, max_length)
    return x_train, y_train, x_test, y_test, x_val, y_val


# -------------------------- 模型训练 --------------------------
if __name__ == '__main__':
    # 1. 加载数据
    x_train, y_train, x_test, y_test, x_val, y_val = get_data(
        train_dir, test_dir, val_dir, vocab_dir, max_length=600
    )
    # 词汇表大小
    word_to_id, _ = read_vocab(vocab_dir)
    vocab_size = len(word_to_id) + 1  # 包含未知词
    # 类别数
    cat_to_id, _ = read_category()
    num_classes = len(cat_to_id)

    # 2. 构建模型
    model = Sequential()
    model.add(Embedding(vocab_size, 128, input_length=600))
    model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(num_classes, activation='softmax'))
    # 编译模型
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    # 3. 训练模型
    print("开始训练模型...")
    history = model.fit(
        x_train, y_train,
        batch_size=64,
        epochs=10,
        validation_data=(x_val, y_val)
    )

    # 4. 保存模型
    model.save(model_save_path)
    print(f"模型已保存到：{model_save_path}")
    del model

    # -------------------------- 模型测试 --------------------------
    # 导入训练好的模型
    model1 = load_model(model_save_path)
    # 对测试集进行预测
    y_pre = model1.predict(x_test)
    # 计算混淆矩阵
    confm = confusion_matrix(np.argmax(y_pre, axis=1), np.argmax(y_test, axis=1))
    # 打印模型评价
    print(classification_report(np.argmax(y_pre, axis=1), np.argmax(y_test, axis=1)))

    # 混淆矩阵可视化
    plt.figure(figsize=(8, 8), dpi=600)
    # 设置绘图的字体
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['SimHei']
    sns.heatmap(confm.T, square=True, annot=True,
                fmt='d', cbar=False, linewidths=.8,
                cmap="YlGnBu")
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.title('混淆矩阵')
    plt.show()
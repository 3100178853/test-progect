import os
import json
import http.client
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
import jieba
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, GRU
from tensorflow.keras.models import Sequential
from tensorflow.keras import Input

# -------------------------- 全局配置 --------------------------
app = Flask(__name__, static_url_path='/static')

# 1. 豆包API配置
DOUBAO_API_KEY = "2682e460-0ad8-4eea-b3f0-3703d47a20d0"
DOUBAO_MODEL = "doubao-seed-1-6-flash-250828"
DOUBAO_API_DOMAIN = "ark.cn-beijing.volces.com"
DOUBAO_API_PATH = "/api/v3/chat/completions"

# 2. 本地模型路径（修正：从code文件夹回到上一级找data和tmp）
# 当前文件（app.py）所在目录是code，上级目录是AI_QuestionAnswering
PARENT_DIR = os.path.dirname(os.path.dirname(__file__))  # 定位到AI_QuestionAnswering
BASE_DIR = os.path.join(PARENT_DIR, "data")  # AI_QuestionAnswering/data
SAVE_DIR = os.path.join(PARENT_DIR, "tmp")   # AI_QuestionAnswering/tmp
TEXT_CLASSIFY_MODEL_PATH = os.path.join(SAVE_DIR, "my_model.h5")
SENTIMENT_MODEL_PATH = os.path.join(SAVE_DIR, "sentiment_model.h5")
TRANSLATE_CHECKPOINT_DIR = os.path.join(SAVE_DIR, "training_checkpoints")
VOCAB_DIR = os.path.join(BASE_DIR, "cnews.vocab.txt")

# 3. 分类类别配置
CATEGORIES = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']


# -------------------------- 本地模型初始化 --------------------------
# 文本分类模型
text_classify_model = None
word_to_id = None
id_to_cat = None
try:
    # 读取词汇表
    with open(VOCAB_DIR, "r", encoding="utf-8") as f:
        words = [line.strip() for line in f]
    word_to_id = dict(zip(words, range(len(words))))
    # 类别映射
    cat_to_id = dict(zip(CATEGORIES, range(len(CATEGORIES))))
    id_to_cat = {v: k for k, v in cat_to_id.items()}
    # 加载模型
    text_classify_model = load_model(TEXT_CLASSIFY_MODEL_PATH)
    print("文本分类模型加载成功")
except Exception as e:
    print(f"文本分类模型加载失败：{str(e)}")


# 情感分析模型
sentiment_model = None
sentiment_dicts = None
try:
    # 加载情感分析词汇表
    neg = pd.read_excel(os.path.join(BASE_DIR, "neg.xls"), header=None)
    pos = pd.read_excel(os.path.join(BASE_DIR, "pos.xls"), header=None)
    pn_all = pd.concat([pos, neg], ignore_index=True)
    pn_all[0] = pn_all[0].astype(str)
    # 分词
    cut_word = lambda x: list(jieba.cut(x))
    pn_all["words"] = pn_all[0].apply(cut_word)
    # 构建词汇表
    w = []
    for i in pn_all["words"]:
        w.extend(i)
    sentiment_dicts = pd.DataFrame(pd.Series(w).value_counts())
    sentiment_dicts["id"] = list(range(1, len(sentiment_dicts)+1))
    # 加载模型
    sentiment_model = load_model(SENTIMENT_MODEL_PATH)
    print("情感分析模型加载成功")
except Exception as e:
    print(f"情感分析模型加载失败：{str(e)}")


# 机器翻译模型（Seq2Seq+注意力）
class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.W1 = Dense(units)
        self.W2 = Dense(units)
        self.V = Dense(1)
    def call(self, query, values):
        hidden_with_time_axis = tf.expand_dims(query, 1)
        score = self.V(tf.nn.tanh(self.W1(values) + self.W2(hidden_with_time_axis)))
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

class Encoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, enc_units, batch_sz):
        super().__init__()
        self.batch_sz = batch_sz
        self.enc_units = enc_units
        self.embedding = Embedding(vocab_size, embedding_dim)
        self.gru = GRU(self.enc_units, return_sequences=True, return_state=True)
    def call(self, x, hidden):
        x = self.embedding(x)
        output, state = self.gru(x, initial_state=hidden)
        return output, state
    def initialize_hidden_state(self):
        return tf.zeros((self.batch_sz, self.enc_units))

class Decoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, dec_units, batch_sz):
        super().__init__()
        self.batch_sz = batch_sz
        self.dec_units = dec_units
        self.embedding = Embedding(vocab_size, embedding_dim)
        self.gru = GRU(self.dec_units, return_sequences=True, return_state=True)
        self.fc = Dense(vocab_size)
        self.attention = BahdanauAttention(self.dec_units)
    def call(self, x, hidden, enc_output):
        context_vector, attention_weights = self.attention(hidden, enc_output)
        x = self.embedding(x)
        x = tf.concat([tf.expand_dims(context_vector, 1), x], axis=-1)
        output, state = self.gru(x)
        output = tf.reshape(output, (-1, output.shape[2]))
        x = self.fc(output)
        return x, state, attention_weights

# 初始化翻译模型
translate_encoder = None
translate_decoder = None
inp_lang_tokenizer = None
targ_lang_tokenizer = None
max_length_inp = None
max_length_targ = None
try:
    from tensorflow.keras.preprocessing.text import Tokenizer
    import re
    import io
    # 预处理句子函数（补充定义，之前代码中缺失）
    def preprocess_sentence(w):
        w = re.sub(r'([?.!,])', r' \1 ', w)
        return '<start> ' + w + ' <end>'
    # 加载翻译数据集
    path_to_file = os.path.join(BASE_DIR, "en-ch.txt")
    def create_dataset(path, num_examples):
        lines = io.open(path, encoding='UTF-8').read().strip().split('\n')
        word_pairs = [[preprocess_sentence(w) for w in l.split('\t')] for l in lines[:num_examples]]
        return zip(*word_pairs)
    en, sp = create_dataset(path_to_file, 2000)
    # 分词器
    inp_lang_tokenizer = Tokenizer(filters='')
    inp_lang_tokenizer.fit_on_texts(sp)
    input_tensor = inp_lang_tokenizer.texts_to_sequences(sp)
    input_tensor = sequence.pad_sequences(input_tensor, padding='post')
    targ_lang_tokenizer = Tokenizer(filters='')
    targ_lang_tokenizer.fit_on_texts(en)
    target_tensor = targ_lang_tokenizer.texts_to_sequences(en)
    target_tensor = sequence.pad_sequences(target_tensor, padding='post')
    # 模型参数
    vocab_inp_size = len(inp_lang_tokenizer.word_index) + 1
    vocab_tar_size = len(targ_lang_tokenizer.word_index) + 1
    embedding_dim = 256
    units = 1024
    BATCH_SIZE = 64
    max_length_targ, max_length_inp = max(len(t) for t in target_tensor), max(len(t) for t in input_tensor)
    # 加载模型
    translate_encoder = Encoder(vocab_inp_size, embedding_dim, units, BATCH_SIZE)
    translate_decoder = Decoder(vocab_tar_size, embedding_dim, units, BATCH_SIZE)
    checkpoint = tf.train.Checkpoint(encoder=translate_encoder, decoder=translate_decoder)
    latest_ckpt = tf.train.latest_checkpoint(TRANSLATE_CHECKPOINT_DIR)
    if latest_ckpt:
        checkpoint.restore(latest_ckpt)
        print("翻译模型加载成功")
except Exception as e:
    print(f"翻译模型加载失败：{str(e)}")


# -------------------------- 功能函数 --------------------------
def detect_intent(text):
    """识别用户意图：聊天/分类/情感/翻译"""
    text = text.lower()
    if any(key in text for key in ["分类", "类别", "属于什么类型"]):
        return "classify"
    elif any(key in text for key in ["情感", "心情", "开心", "难过", "评价"]):
        return "sentiment"
    elif any(key in text for key in ["翻译", "英文", "英译中", "中译英"]):
        return "translate"
    else:
        return "chat"


def process_classify(text):
    """文本分类"""
    if not text_classify_model:
        return "文本分类模型未就绪"
    # 预处理文本
    data_id = [word_to_id[x] for x in list(text) if x in word_to_id]
    x_pad = sequence.pad_sequences([data_id], maxlen=600)
    # 预测
    pred_probs = text_classify_model.predict(x_pad, verbose=0)[0]
    pred_id = np.argmax(pred_probs)
    return f"文本分类结果：{id_to_cat[pred_id]}（置信度：{round(pred_probs[pred_id], 2)}）"


def process_sentiment(text):
    """情感分析"""
    if not sentiment_model:
        return "情感分析模型未就绪"
    # 预处理文本
    cut_word = lambda x: list(jieba.cut(x))
    words = cut_word(text)
    sent = [sentiment_dicts["id"][w] if w in sentiment_dicts.index else 0 for w in words]
    sent_pad = sequence.pad_sequences([sent], maxlen=50)
    # 预测
    score = sentiment_model.predict(sent_pad, verbose=0)[0][0]
    sentiment = "积极" if score > 0.5 else "消极"
    return f"情感分析结果：{sentiment}（置信度：{round(score if score>0.5 else 1-score, 2)}）"


def process_translate(text):
    """机器翻译"""
    if not translate_encoder:
        return "翻译模型未就绪"
    # 预处理文本
    text = text.replace("翻译", "").strip()
    sentence = preprocess_sentence(text)
    inputs = [inp_lang_tokenizer.word_index.get(i, 0) for i in sentence.split(' ')]
    inputs = sequence.pad_sequences([inputs], maxlen=max_length_inp, padding='post')
    inputs = tf.convert_to_tensor(inputs)
    # 预测
    hidden = [tf.zeros((1, units))]
    enc_out, enc_hidden = translate_encoder(inputs, hidden)
    dec_hidden = enc_hidden
    dec_input = tf.expand_dims([targ_lang_tokenizer.word_index['<start>']], 0)
    result = ''
    for _ in range(max_length_targ):
        predictions, dec_hidden, _ = translate_decoder(dec_input, dec_hidden, enc_out)
        predicted_id = tf.argmax(predictions[0]).numpy()
        result += targ_lang_tokenizer.index_word.get(predicted_id, '') + ' '
        if targ_lang_tokenizer.index_word.get(predicted_id) == '<end>':
            break
        dec_input = tf.expand_dims([predicted_id], 0)
    return f"翻译结果：{result.replace('<end>', '').strip()}"


def chat_with_doubao(sentence):
    """豆包API聊天"""
    payload = json.dumps({
        "model": DOUBAO_MODEL,
        "messages": [
            {"role": "system", "content": "你是友好的中文助手，回答简洁自然"},
            {"role": "user", "content": sentence}
        ],
        "max_tokens": 2048,
        "temperature": 0.7
    }, ensure_ascii=False)
    headers = {
        'Authorization': f'Bearer {DOUBAO_API_KEY}',
        'Content-Type': 'application/json; charset=utf-8'
    }
    conn = http.client.HTTPSConnection(DOUBAO_API_DOMAIN)
    try:
        conn.request("POST", DOUBAO_API_PATH, payload.encode('utf-8'), headers)
        res = conn.getresponse()
        data = res.read().decode('utf-8')
        response_data = json.loads(data)
        if "choices" in response_data:
            return response_data["choices"][0]["message"]["content"]
        else:
            return f"豆包API错误：{response_data.get('error', {}).get('message', '未知错误')}"
    except Exception as e:
        return f"聊天请求失败：{str(e)}"
    finally:
        conn.close()


# -------------------------- 接口路由 --------------------------
@app.route('/message', methods=['POST'])
def reply():
    req_msg = request.form.get('msg', '').strip() or "你好"
    # 识别意图
    intent = detect_intent(req_msg)
    # 处理请求
    if intent == "classify":
        res_msg = process_classify(req_msg.replace("分类", "").strip())
    elif intent == "sentiment":
        res_msg = process_sentiment(req_msg.replace("情感", "").strip())
    elif intent == "translate":
        res_msg = process_translate(req_msg)
    else:
        res_msg = chat_with_doubao(req_msg)
    # 格式化回复
    res_msg = res_msg.strip().replace('_UNK', '^_^') or '我们来聊聊天吧~'
    return jsonify({'text': res_msg}), 200, {'Content-Type': 'application/json; charset=utf-8'}


@app.route("/")
def index():
    return render_template('index.html')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8808, debug=True)
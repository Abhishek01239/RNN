import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional, Input
from tensorflow.keras.models import Model

MAX_LEN = 50
EMBEDDING_DIM = 64
LSTM_UNITS = 128
BATCH_SIZE = 32
EPOCHS = 5

train = pd.read_csv("train.csv", sep="\s+", encoding="latin1")
valid = pd.read_csv("valid.csv", sep="\s+", encoding="latin1")
test = pd.read_csv("test.csv", sep="\s+", encoding="latin1")
word_col = None
tag_col = None

for col in train.columns:
    if col.lower() in ["word","token","tokens"]:
        word_col = col
    if col.lower() in ["tag","label","ner_tag","ner_tags"]:
        tag_col = col

if word_col is None or tag_col is None:
    raise Exception("Could not detect word/tag columns")

print("Using word column:", word_col)
print("Using tag column:", tag_col)

words = list(set(train[word_col].astype(str).values))
words.append("PAD")

tags = list(set(train[tag_col].astype(str).values))

word2idx = {w:i for i,w in enumerate(words)}
tag2idx = {t:i for i,t in enumerate(tags)}

idx2tag = {i:t for t,i in tag2idx.items()}

print("Vocabulary size:", len(words))
print("Number of tags:", len(tags))

def build_sentences(data):

    sentences = []
    sentence = []

    for word, tag in zip(data[word_col], data[tag_col]):

        sentence.append((str(word), str(tag)))

        if str(word) == ".":
            sentences.append(sentence)
            sentence = []

    if sentence:
        sentences.append(sentence)

    return sentences


train_sentences = build_sentences(train)
valid_sentences = build_sentences(valid)
test_sentences = build_sentences(test)

print("Train sentences:", len(train_sentences))

def convert_data(sentences):

    X = [[word2idx[w[0]] for w in s] for s in sentences]
    y = [[tag2idx[w[1]] for w in s] for s in sentences]

    X = pad_sequences(
        X,
        maxlen=MAX_LEN,
        padding="post",
        value=word2idx["PAD"]
    )

    y = pad_sequences(
        y,
        maxlen=MAX_LEN,
        padding="post",
        value=tag2idx[list(tag2idx.keys())[0]]
    )

    y = tf.keras.utils.to_categorical(y, num_classes=len(tags))

    return X, y


X_train, y_train = convert_data(train_sentences)
X_valid, y_valid = convert_data(valid_sentences)
X_test, y_test = convert_data(test_sentences)

print("Training shape:", X_train.shape)

input_layer = Input(shape=(MAX_LEN,))

model = Embedding(
    input_dim=len(words),
    output_dim=EMBEDDING_DIM
)(input_layer)

model = Bidirectional(
    LSTM(LSTM_UNITS, return_sequences=True)
)(model)

output = Dense(
    len(tags),
    activation="softmax"
)(model)

model = Model(input_layer, output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(

    X_train,
    y_train,

    batch_size=BATCH_SIZE,
    epochs=EPOCHS,

    validation_data=(X_valid, y_valid)

)

loss, acc = model.evaluate(X_test, y_test)

print("Test Accuracy:", acc)

model.save("ner_bilstm_model.h5")

print("Model saved successfully.")
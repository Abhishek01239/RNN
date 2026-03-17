import numpy as np
import tensorflow as tf

from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

LATENT_DIM = 256
BATCH_SIZE = 32
EPOCHS = 50

input_texts = []
target_texts = []

with open("chat.txt", encoding = "utf-8") as f:
    for line in f:
        inp, out = line.strip().split("\t")

        input_texts.append(inp)
        target_texts.append("\t" + out + "\n")

input_tokenizer = Tokenizer()
input_tokenizer.fit_on_texts(input_texts)

target_tokenizer = Tokenizer()
target_tokenizer.fit_on_texts(target_texts)

input_seq = input_tokenizer.texts_to_sequences(input_texts)
target_seq = target_tokenizer.texts_to_sequences(target_texts)

max_encoder_len = max(len(x) for x in input_seq)
max_decoder_len = max(len(x) for x in target_seq)
num_encoder_tokens = len(input_tokenizer.word_index) + 1
num_decoder_tokens = len(target_tokenizer.word_index) +1

encoder_input_data = pad_sequences(input_seq, maxlen = max_encoder_len, padding = "post")
decoder_input_data = pad_sequences(target_seq, maxlen = max_decoder_len, padding = "post")

decoder_target_data = np.zeros(
    (len(input_texts), max_decoder_len, num_decoder_tokens),
    dtype = "float32"
)

for i, seq in enumerate(target_seq):
    for t, word in enumerate(seq[1:]):
        decoder_target_data[i, t, word] = 1.0

encoder_inputs = Input(shape = (None,))
enc_emb = Embedding(num_encoder_tokens, LATENT_DIM)(encoder_inputs)

encoder_lstm = LSTM(LATENT_DIM, return_sequences = True, return_state = True)
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)

decoder_inputs = Input(shape=(None,))
dec_emb = Embedding(num_decoder_tokens, LATENT_DIM)(decoder_inputs)

decoder_lstm = LSTM(LATENT_DIM, return_sequences = True, return_state= True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state = [state_h, state_c])

attention = tf.keras.layers.Attention()(
    [decoder_outputs, encoder_outputs]
)

decoder_concat = tf.keras.layers.Concatenate(axis = -1)(
    [decoder_outputs, attention]
)

decoder_dense = Dense(num_decoder_tokens, activation = "softmax")
output = decoder_dense(decoder_concat)

model = Model([encoder_inputs, decoder_inputs], output)

model.compile(
    optimizer="adam",
    loss = "categorical_crossentropy",
    metrics = ["accuracy"]
)

model.summary()

model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size= BATCH_SIZE,
    epochs = EPOCHS
)

model.save("chatbot_attention.h5")

print("Model trained and saved")
# Extracted from the final PolyChat AI notebook. Original neural definitions are unchanged.
import gc, json, math, re, time, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
import sentencepiece as spm
MAX_CONTEXT_TURNS = CHAT_CONTEXT_TURNS = 5
MAX_INPUT_LENGTH = 192
MAX_TARGET_LENGTH = 96
MT5_MAX_INPUT = 256
MT5_MAX_TARGET = 128
MT5_EXPECTED_PARAMETERS = 300176768
MT5_EMBEDDING_KEYS = ['shared.weight','encoder.embed_tokens.weight','decoder.embed_tokens.weight']
SENTINEL_PATTERN = re.compile(r'<extra_id_\d+>')
RAG_TOP_K = 3
RAG_MIN_SCORE = .08
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHAT_MODELS = {}
RAG_INDEX = {}


# Original notebook cell index 12
def encode_input(text, max_length=MAX_INPUT_LENGTH):

    language_tag, body = text.split(" ", 1)

    if language_tag == "[EN]":
        language_id = EN_ID

    elif language_tag == "[AR]":
        language_id = AR_ID

    else:
        raise ValueError("Invalid language tag")

    tokens = sp.encode(body, out_type=int)

    # Reserve positions for BOS, language and EOS
    available_length = max_length - 3

    # Preserve the most recent context
    tokens = tokens[-available_length:]

    return [BOS_ID, language_id] + tokens + [EOS_ID]

# Original notebook cell index 12
def encode_target(text, max_length=MAX_TARGET_LENGTH):

    tokens = sp.encode(text, out_type=int)

    tokens = tokens[:max_length - 2]

    return [BOS_ID] + tokens + [EOS_ID]

# Original notebook cell index 12
def decode_sequence(ids):

    ids = [
        int(token)
        for token in ids
        if int(token) not in [PAD_ID, BOS_ID, EOS_ID]
    ]

    return sp.decode(ids)

# Original notebook cell index 14
def count_parameters(model):

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable
    }

# Original notebook cell index 19
class LSTMEncoder(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.embedding = nn.Embedding(
            config["vocab_size"],
            config["embedding_dim"],
            padding_idx=config["pad_id"]
        )

        self.dropout = nn.Dropout(config["dropout"])

        self.lstm = nn.LSTM(
            input_size=config["embedding_dim"],
            hidden_size=config["encoder_hidden"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            bidirectional=True,
            batch_first=True
        )

        self.hidden_bridge = nn.Linear(
            config["encoder_hidden"] * 2,
            config["decoder_hidden"]
        )

        self.cell_bridge = nn.Linear(
            config["encoder_hidden"] * 2,
            config["decoder_hidden"]
        )

    def forward(self, src, src_lengths):

        embedded = self.dropout(
            self.embedding(src)
        )

        packed = pack_padded_sequence(
            embedded,
            src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, (hidden, cell) = self.lstm(
            packed
        )

        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src.size(1)
        )

        # Combine forward and backward states
        hidden = torch.cat(
            [hidden[0::2], hidden[1::2]],
            dim=-1
        )

        cell = torch.cat(
            [cell[0::2], cell[1::2]],
            dim=-1
        )

        hidden = torch.tanh(
            self.hidden_bridge(hidden)
        ).contiguous()

        cell = torch.tanh(
            self.cell_bridge(cell)
        ).contiguous()

        return outputs, (hidden, cell)

# Original notebook cell index 19
class BahdanauAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        encoder_dim = config["encoder_hidden"] * 2
        decoder_dim = config["decoder_hidden"]
        attention_dim = config["attention_dim"]

        self.encoder_projection = nn.Linear(
            encoder_dim,
            attention_dim,
            bias=False
        )

        self.decoder_projection = nn.Linear(
            decoder_dim,
            attention_dim,
            bias=False
        )

        self.energy = nn.Linear(
            attention_dim,
            1,
            bias=False
        )

    def forward(
        self,
        encoder_outputs,
        decoder_outputs,
        src_mask
    ):

        encoder_features = self.encoder_projection(
            encoder_outputs
        ).unsqueeze(1)

        decoder_features = self.decoder_projection(
            decoder_outputs
        ).unsqueeze(2)

        # Additive attention scores
        scores = self.energy(
            torch.tanh(
                encoder_features + decoder_features
            )
        ).squeeze(-1)

        # Prevent attention to padding tokens
        scores = scores.masked_fill(
            src_mask.unsqueeze(1),
            float("-inf")
        )

        weights = torch.softmax(
            scores.float(),
            dim=-1
        ).to(encoder_outputs.dtype)

        # Weighted sum of encoder states
        context = torch.bmm(
            weights,
            encoder_outputs
        )

        return context, weights

# Original notebook cell index 19
class LSTMDecoder(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.embedding = nn.Embedding(
            config["vocab_size"],
            config["embedding_dim"],
            padding_idx=config["pad_id"]
        )

        self.dropout = nn.Dropout(config["dropout"])

        self.lstm = nn.LSTM(
            input_size=config["embedding_dim"],
            hidden_size=config["decoder_hidden"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            batch_first=True
        )

        self.attention = BahdanauAttention(config)

        combined_dim = (
            config["decoder_hidden"]
            + config["encoder_hidden"] * 2
        )

        self.projection = nn.Linear(
            combined_dim,
            config["embedding_dim"]
        )

        self.output_layer = nn.Linear(
            config["embedding_dim"],
            config["vocab_size"]
        )

    def forward(
        self,
        decoder_input,
        hidden_state,
        encoder_outputs,
        src_mask
    ):

        embedded = self.dropout(
            self.embedding(decoder_input)
        )

        decoder_outputs, hidden_state = self.lstm(
            embedded,
            hidden_state
        )

        context, attention_weights = self.attention(
            encoder_outputs,
            decoder_outputs,
            src_mask
        )

        combined = torch.cat(
            [decoder_outputs, context],
            dim=-1
        )

        features = torch.tanh(
            self.projection(combined)
        )

        logits = self.output_layer(
            self.dropout(features)
        )

        return logits, hidden_state, attention_weights

# Original notebook cell index 19
class LSTMSeq2Seq(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        self.encoder = LSTMEncoder(config)
        self.decoder = LSTMDecoder(config)

        self.pad_id = config["pad_id"]

    def forward(
        self,
        src,
        decoder_input,
        src_lengths
    ):

        src_mask = src == self.pad_id

        encoder_outputs, hidden_state = self.encoder(
            src,
            src_lengths
        )

        logits, _, _ = self.decoder(
            decoder_input,
            hidden_state,
            encoder_outputs,
            src_mask
        )

        return logits

# Original notebook cell index 19
@torch.inference_mode()
def generate_lstm_batch(
    model,
    input_texts,
    max_new_tokens=MAX_TARGET_LENGTH - 1
):

    model.eval()

    device = next(model.parameters()).device

    sequences = [
        torch.tensor(
            encode_input(text),
            dtype=torch.long
        )
        for text in input_texts
    ]

    src = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=PAD_ID
    ).to(device)

    src_lengths = (src != PAD_ID).sum(dim=1).cpu()

    src_mask = src == PAD_ID

    encoder_outputs, hidden_state = model.encoder(
        src,
        src_lengths
    )

    batch_size = src.size(0)

    current_token = torch.full(
        (batch_size, 1),
        BOS_ID,
        dtype=torch.long,
        device=device
    )

    finished = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=device
    )

    generated_tokens = []

    blocked_tokens = [
        PAD_ID,
        BOS_ID,
        EN_ID,
        AR_ID,
        USER_ID,
        SYSTEM_ID
    ]

    for _ in range(max_new_tokens):

        logits, hidden_state, _ = model.decoder(
            current_token,
            hidden_state,
            encoder_outputs,
            src_mask
        )

        scores = logits[:, -1, :].clone()

        scores[:, blocked_tokens] = float("-inf")

        next_token = scores.argmax(dim=-1)

        next_token = torch.where(
            finished,
            torch.full_like(next_token, EOS_ID),
            next_token
        )

        generated_tokens.append(next_token)

        finished = finished | (next_token == EOS_ID)

        if finished.all():
            break

        current_token = next_token.unsqueeze(1)

    generated = torch.stack(
        generated_tokens,
        dim=1
    ).cpu().tolist()

    responses = []

    for sequence in generated:

        if EOS_ID in sequence:
            sequence = sequence[:sequence.index(EOS_ID)]

        responses.append(
            sp.decode(sequence).strip()
        )

    return responses

# Original notebook cell index 28
class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_length, dropout):

        super().__init__()

        positions = torch.arange(
            max_length
        ).unsqueeze(1).float()

        frequencies = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        encoding = torch.zeros(max_length, d_model)

        encoding[:, 0::2] = torch.sin(
            positions * frequencies
        )

        encoding[:, 1::2] = torch.cos(
            positions * frequencies
        )

        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        positions = self.encoding[:, :x.size(1)]

        return self.dropout(
            x + positions.to(x.dtype)
        )

# Original notebook cell index 28
def scaled_dot_product_attention(
    query,
    key,
    value,
    mask=None,
    dropout=None
):

    scores = torch.matmul(
        query,
        key.transpose(-2, -1)
    ) / math.sqrt(query.size(-1))

    # True means this position is blocked
    if mask is not None:
        scores = scores.masked_fill(
            mask, float("-inf")
        )

    weights = torch.softmax(
        scores.float(), dim=-1
    ).to(value.dtype)

    if dropout is not None:
        weights = dropout(weights)

    output = torch.matmul(weights, value)

    return output, weights

# Original notebook cell index 28
class CustomMultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout):

        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)

        self.output_projection = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):

        batch_size, seq_length, _ = x.shape

        return x.reshape(
            batch_size,
            seq_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

    def forward(
        self, query, key, value, mask=None
    ):

        q = self.split_heads(
            self.query_projection(query)
        )

        k = self.split_heads(
            self.key_projection(key)
        )

        v = self.split_heads(
            self.value_projection(value)
        )

        output, weights = scaled_dot_product_attention(
            q, k, v,
            mask=mask,
            dropout=self.dropout
        )

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.reshape(
            query.size(0),
            query.size(1),
            self.d_model
        )

        return self.output_projection(output), weights

# Original notebook cell index 28
class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):

        return self.network(x)

# Original notebook cell index 28
class CustomEncoderLayer(nn.Module):

    def __init__(self, config):

        super().__init__()

        d_model = config["d_model"]
        dropout = config["dropout"]

        self.attention = CustomMultiHeadAttention(
            d_model,
            config["num_heads"],
            dropout
        )

        self.feed_forward = FeedForward(
            d_model,
            config["d_ff"],
            dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):

        normalized = self.norm1(x)

        attention_output, _ = self.attention(
            normalized,
            normalized,
            normalized,
            src_mask
        )

        x = x + self.dropout(attention_output)

        x = x + self.dropout(
            self.feed_forward(self.norm2(x))
        )

        return x

# Original notebook cell index 28
class CustomDecoderLayer(nn.Module):

    def __init__(self, config):

        super().__init__()

        d_model = config["d_model"]
        heads = config["num_heads"]
        dropout = config["dropout"]

        self.self_attention = CustomMultiHeadAttention(
            d_model, heads, dropout
        )

        self.cross_attention = CustomMultiHeadAttention(
            d_model, heads, dropout
        )

        self.feed_forward = FeedForward(
            d_model,
            config["d_ff"],
            dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        encoder_output,
        src_mask,
        tgt_mask
    ):

        # Masked decoder self-attention
        normalized = self.norm1(x)

        attention_output, _ = self.self_attention(
            normalized,
            normalized,
            normalized,
            tgt_mask
        )

        x = x + self.dropout(attention_output)

        # Encoder-decoder cross-attention
        cross_output, _ = self.cross_attention(
            self.norm2(x),
            encoder_output,
            encoder_output,
            src_mask
        )

        x = x + self.dropout(cross_output)

        # Feed-forward network
        x = x + self.dropout(
            self.feed_forward(self.norm3(x))
        )

        return x

# Original notebook cell index 28
class CustomTransformer(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config
        self.d_model = config["d_model"]
        self.pad_id = config["pad_id"]

        # Shared bilingual embedding
        self.embedding = nn.Embedding(
            config["vocab_size"],
            self.d_model,
            padding_idx=self.pad_id
        )

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=self.d_model ** -0.5
        )

        with torch.no_grad():
            self.embedding.weight[self.pad_id].zero_()

        self.position = PositionalEncoding(
            self.d_model,
            config["max_length"],
            config["dropout"]
        )

        self.encoder_layers = nn.ModuleList([
            CustomEncoderLayer(config)
            for _ in range(config["num_encoder_layers"])
        ])

        self.decoder_layers = nn.ModuleList([
            CustomDecoderLayer(config)
            for _ in range(config["num_decoder_layers"])
        ])

        self.encoder_norm = nn.LayerNorm(self.d_model)
        self.decoder_norm = nn.LayerNorm(self.d_model)

    def create_src_mask(self, src):

        return (src == self.pad_id).unsqueeze(1).unsqueeze(2)

    def create_tgt_mask(self, tgt):

        length = tgt.size(1)

        padding_mask = (
            tgt == self.pad_id
        ).unsqueeze(1).unsqueeze(2)

        causal_mask = torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=tgt.device
            ),
            diagonal=1
        )

        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        return padding_mask | causal_mask

    def embed(self, tokens):

        x = self.embedding(tokens)

        x = x * math.sqrt(self.d_model)

        return self.position(x)

    def encode(self, src, src_mask):

        x = self.embed(src)

        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return self.encoder_norm(x)

    def decode(
        self,
        tgt,
        encoder_output,
        src_mask,
        tgt_mask
    ):

        x = self.embed(tgt)

        for layer in self.decoder_layers:

            x = layer(
                x,
                encoder_output,
                src_mask,
                tgt_mask
            )

        x = self.decoder_norm(x)

        # Weight tying: reuse embedding matrix
        logits = F.linear(
            x,
            self.embedding.weight
        )

        return logits

    def forward(
        self,
        src,
        decoder_input,
        src_lengths=None
    ):

        src_mask = self.create_src_mask(src)

        tgt_mask = self.create_tgt_mask(decoder_input)

        encoder_output = self.encode(
            src, src_mask
        )

        return self.decode(
            decoder_input,
            encoder_output,
            src_mask,
            tgt_mask
        )

# Original notebook cell index 28
@torch.inference_mode()
def generate_transformer_batch(
    model,
    input_texts,
    max_new_tokens=MAX_TARGET_LENGTH - 1
):

    model.eval()

    device = next(model.parameters()).device

    sequences = [
        torch.tensor(
            encode_input(text),
            dtype=torch.long
        )
        for text in input_texts
    ]

    src = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=PAD_ID
    ).to(device)

    src_mask = model.create_src_mask(src)

    # Encode source only once
    encoder_output = model.encode(src, src_mask)

    generated = torch.full(
        (src.size(0), 1),
        BOS_ID,
        dtype=torch.long,
        device=device
    )

    finished = torch.zeros(
        src.size(0),
        dtype=torch.bool,
        device=device
    )

    blocked_tokens = [
        PAD_ID,
        BOS_ID,
        EN_ID,
        AR_ID,
        USER_ID,
        SYSTEM_ID
    ]

    for _ in range(max_new_tokens):

        tgt_mask = model.create_tgt_mask(generated)

        logits = model.decode(
            generated,
            encoder_output,
            src_mask,
            tgt_mask
        )

        scores = logits[:, -1, :].clone()

        scores[:, blocked_tokens] = float("-inf")

        next_token = scores.argmax(dim=-1)

        next_token = torch.where(
            finished,
            torch.full_like(next_token, EOS_ID),
            next_token
        )

        generated = torch.cat(
            [generated, next_token.unsqueeze(1)],
            dim=1
        )

        finished = finished | (next_token == EOS_ID)

        if finished.all():
            break

    responses = []

    for sequence in generated[:, 1:].cpu().tolist():

        if EOS_ID in sequence:
            sequence = sequence[:sequence.index(EOS_ID)]

        responses.append(sp.decode(sequence).strip())

    return responses

# Original notebook cell index 39
def format_mt5_input(text):

    language_tag, body = text.split(" ", 1)

    if language_tag == "[EN]":

        prefix = "respond in English: [EN] "

    elif language_tag == "[AR]":

        prefix = "respond in Arabic: [AR] "

    else:

        raise ValueError(
            f"Unknown language tag: {language_tag}"
        )

    return prefix, body

# Original notebook cell index 39
def encode_mt5_inputs(texts):

    formatted = [
        format_mt5_input(text)
        for text in texts
    ]

    prefixes = [
        item[0] for item in formatted
    ]

    bodies = [
        item[1] for item in formatted
    ]

    full_texts = [
        prefix + body
        for prefix, body in formatted
    ]

    all_ids = mt5_tokenizer(
        full_texts,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )["input_ids"]

    encoded_inputs = []
    original_lengths = []

    for prefix, body, ids in zip(
        prefixes, bodies, all_ids
    ):

        original_lengths.append(len(ids) + 1)

        # Preserve language instruction and recent
        # context when truncation is necessary.
        if len(ids) + 1 > MT5_MAX_INPUT:

            prefix_ids = mt5_tokenizer.encode(
                prefix,
                add_special_tokens=False
            )

            body_ids = mt5_tokenizer.encode(
                body,
                add_special_tokens=False
            )

            available = (
                MT5_MAX_INPUT
                - len(prefix_ids)
                - 1
            )

            ids = (
                prefix_ids
                + body_ids[-available:]
            )

        ids = ids + [MT5_EOS_ID]

        encoded_inputs.append(ids)

    return encoded_inputs, original_lengths

# Original notebook cell index 42
def verify_mt5_architecture(model):

    shared_pointer = model.shared.weight.data_ptr()

    encoder_pointer = (
        model.encoder.embed_tokens.weight.data_ptr()
    )

    decoder_pointer = (
        model.decoder.embed_tokens.weight.data_ptr()
    )

    output_pointer = (
        model.lm_head.weight.data_ptr()
    )

    assert (
        shared_pointer
        == encoder_pointer
        == decoder_pointer
    ), "Encoder-decoder embedding sharing failed"

    assert (
        shared_pointer != output_pointer
    ), "Output projection must remain separate"

    parameters = count_parameters(model)["total"]

    assert parameters == MT5_EXPECTED_PARAMETERS, (
        f"Unexpected parameter count: {parameters:,}"
    )

    assert model.config.tie_word_embeddings is False

    return parameters

# Original notebook cell index 42
def build_mt5_architecture(config):

    # Input embeddings are shared between the
    # encoder and decoder, but not the output head.
    config.tie_word_embeddings = False

    config.use_cache = False

    model = AutoModelForSeq2SeqLM.from_config(
        config
    )

    # Explicitly restore encoder-decoder sharing.
    model.set_input_embeddings(model.shared)

    model.config.tie_word_embeddings = False
    model.config.use_cache = False

    return model

# Original notebook cell index 42
def restore_mt5_weights(model, state_dict):

    # Identify the original shared embedding tensor.
    shared_key = next(
        (
            key for key in MT5_EMBEDDING_KEYS
            if key in state_dict
        ),
        None
    )

    assert shared_key is not None, (
        "Original shared embeddings not found"
    )

    assert "lm_head.weight" in state_dict, (
        "Original output projection not found"
    )

    shared_weights = state_dict[shared_key]

    # Safetensors checkpoints may store the shared
    # embedding matrix under only one alias.
    # Verify all existing aliases before restoring.
    for key in MT5_EMBEDDING_KEYS:

        if key in state_dict:

            assert torch.equal(
                state_dict[key],
                shared_weights
            ), f"Inconsistent shared weights: {key}"

        state_dict[key] = shared_weights

    # Strict loading ensures no pretrained layer
    # is silently left randomly initialized.
    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.set_input_embeddings(model.shared)

    verify_mt5_architecture(model)

    return model

# Original notebook cell index 42
def load_mt5_checkpoint(folder):

    folder = Path(folder)

    config = AutoConfig.from_pretrained(
        folder
    )

    model = build_mt5_architecture(config)

    state_dict = torch.load(
        folder / "model_state.pt",
        map_location="cpu",
        weights_only=True
    )

    model = restore_mt5_weights(
        model,
        state_dict
    )

    del state_dict

    gc.collect()

    model = model.float().to(DEVICE)

    verify_mt5_architecture(model)

    model.eval()

    return model

# Original notebook cell index 42
def clean_mt5_prediction(text):

    text = str(text)

    # Remove pretraining sentinel tokens.
    text = SENTINEL_PATTERN.sub("", text)

    # Remove other tokenizer control tokens.
    text = re.sub(
        r"</?s>|<pad>|<unk>",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Punctuation-only outputs are not valid responses.
    if not any(char.isalnum() for char in text):

        return ""

    return text

# Original notebook cell index 42
@torch.inference_mode()
def generate_mt5_raw_batch(
    model,
    input_texts,
    max_new_tokens=MT5_MAX_TARGET
):

    model.eval()

    device = next(
        model.parameters()
    ).device

    encoded, _ = encode_mt5_inputs(
        input_texts
    )

    input_ids = pad_sequence(
        [
            torch.tensor(
                ids,
                dtype=torch.long
            )
            for ids in encoded
        ],
        batch_first=True,
        padding_value=MT5_PAD_ID
    ).to(device)

    attention_mask = (
        input_ids != MT5_PAD_ID
    ).long()

    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
        use_cache=True
    )

    responses = []

    for sequence in generated.cpu().tolist():

        # Preserve generated sentinel tokens for
        # diagnostic evaluation.
        tokens = []

        for token_id in sequence:

            if token_id == MT5_EOS_ID:
                break

            if token_id == MT5_PAD_ID:
                continue

            tokens.append(token_id)

        response = mt5_tokenizer.decode(
            tokens,
            skip_special_tokens=False
        ).strip()

        responses.append(response)

    return responses

# Original notebook cell index 42
def generate_mt5_batch(
    model,
    input_texts,
    max_new_tokens=MT5_MAX_TARGET
):

    raw_predictions = generate_mt5_raw_batch(
        model,
        input_texts,
        max_new_tokens=max_new_tokens
    )

    return [
        clean_mt5_prediction(text)
        for text in raw_predictions
    ]

# Original notebook cell index 52
def build_chat_input(history, language):

    if language not in ["en", "ar"]:

        raise ValueError(
            "Language must be en or ar"
        )

    language_tag = (
        "[EN]" if language == "en"
        else "[AR]"
    )

    recent_history = history[
        -CHAT_CONTEXT_TURNS:
    ]

    context_parts = [language_tag]

    for turn in recent_history:

        speaker = turn["role"]

        text = re.sub(
            r"\s+",
            " ",
            str(turn["text"])
        ).strip()

        role_tag = (

            "[USER]"

            if speaker == "user"

            else "[SYSTEM]"
        )

        context_parts.append(
            f"{role_tag} {text}"
        )

    return " ".join(context_parts)

# Original notebook cell index 52
def detect_chat_language(text):

    arabic_letters = 0

    english_letters = 0

    for character in str(text):

        if not character.isalpha():
            continue

        name = unicodedata.name(
            character,
            ""
        )

        if "ARABIC" in name:

            arabic_letters += 1

        elif "LATIN" in name:

            english_letters += 1

    total = (
        arabic_letters + english_letters
    )

    if total == 0:

        return "unknown"

    if arabic_letters / total >= 0.80:

        return "ar"

    if english_letters / total >= 0.80:

        return "en"

    return "mixed"

# Original notebook cell index 52
@torch.inference_mode()
def generate_chat_reply(
    model_name,
    history,
    language
):

    if model_name not in CHAT_MODELS:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    model, generation_function = (
        CHAT_MODELS[model_name]
    )

    model.eval()

    model_input = build_chat_input(
        history,
        language
    )

    device = next(
        model.parameters()
    ).device

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    start_time = time.perf_counter()

    response = generation_function(

        model,

        [model_input]

    )[0]

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response = str(response).strip()

    return {

        "response":
            response,

        "model_input":
            model_input,

        "response_time_ms":
            elapsed_ms,

        "detected_language":
            detect_chat_language(response),

        "valid_response":

            any(
                char.isalnum()
                for char in response
            )
    }

# Original notebook cell index 54
def release_chat_models():

    for model, _ in CHAT_MODELS.values():

        model.cpu()

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

# Original notebook cell index 54
def activate_chat_model(model_name):

    if model_name not in CHAT_MODELS:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    # Keep only the selected model on the GPU.
    for name, (model, _) in CHAT_MODELS.items():

        if name != model_name:

            model.cpu()

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    model, _ = CHAT_MODELS[model_name]

    model.to(DEVICE)

    model.eval()

    return model

# Original notebook cell index 56
def normalize_rag_text(text):

    text = unicodedata.normalize(
        "NFKC",
        str(text)
    ).lower()

    # Normalize Arabic letter variants.
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ـ": ""
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Remove Arabic diacritics.
    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text
    )

    # Normalize Arabic and Persian digits.
    normalized = []

    for char in text:

        try:

            normalized.append(
                str(unicodedata.decimal(char))
            )

        except (ValueError, TypeError):

            normalized.append(char)

    text = "".join(normalized)

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text

# Original notebook cell index 56
DOMAIN_KEYWORDS = {

    "restaurant": [
        "restaurant",
        "restaurants",
        "food",
        "cuisine",
        "dinner",
        "table",
        "مطعم",
        "مطاعم",
        "طعام",
        "مطبخ",
        "وجبة",
        "طاولة"
    ],

    "hotel": [
        "hotel",
        "hotels",
        "guesthouse",
        "accommodation",
        "stay",
        "room",
        "parking",
        "فندق",
        "فنادق",
        "إقامة",
        "غرفة",
        "ليال",
        "موقف سيارات"
    ],

    "train": [
        "train",
        "trains",
        "station",
        "departure",
        "arrival",
        "journey",
        "transport",
        "قطار",
        "رحلة",
        "محطة",
        "مغادرة",
        "وصول",
        "حافلة"
    ],

    "attraction": [
        "attraction",
        "attractions",
        "museum",
        "park",
        "theatre",
        "tourist",
        "visit",
        "متحف",
        "حديقة",
        "مسرح",
        "سياحة",
        "زيارة",
        "معالم"
    ]
}

# Original notebook cell index 56
def detect_rag_domain(history):

    # Use user messages only, to avoid retrieving
    # information based on hallucinated model replies.

    user_messages = [

        turn["text"]

        for turn in history

        if turn["role"] == "user"
    ]

    # Prefer the most recent explicit domain.
    for message in reversed(user_messages):

        normalized = normalize_rag_text(
            message
        )

        scores = {}

        for domain, keywords in (
            DOMAIN_KEYWORDS.items()
        ):

            score = sum(

                normalize_rag_text(keyword)
                in normalized

                for keyword in keywords
            )

            scores[domain] = score

        best_domain = max(
            scores,
            key=scores.get
        )

        if scores[best_domain] > 0:

            return best_domain

    return None

# Original notebook cell index 56
def build_rag_query(history):

    user_messages = [

        turn["text"]

        for turn in history

        if turn["role"] == "user"
    ]

    if not user_messages:

        return ""

    # Use the recent user requirements.
    recent_messages = user_messages[-5:]

    # Give the latest user message more weight.
    query = " ".join(

        recent_messages

        + [recent_messages[-1]]
    )

    return normalize_rag_text(query)

# Original notebook cell index 58
AREA_ALIASES = {
    "centre": [
        "centre", "center", "central",
        "downtown", "city centre", "city center",
        "وسط المدينة", "مركز المدينة", "الوسط"
    ],
    "north": [
        "north", "northern",
        "الشمال", "شمال", "شمالي"
    ],
    "south": [
        "south", "southern",
        "الجنوب", "جنوب", "جنوبي"
    ],
    "east": [
        "east", "eastern",
        "الشرق", "شرق", "شرقي"
    ],
    "west": [
        "west", "western", "westside",
        "الغرب", "غرب", "غربي"
    ]
}

# Original notebook cell index 58
PRICE_ALIASES = {
    "cheap": [
        "cheap", "affordable", "budget",
        "inexpensive", "low price",
        "رخيص", "رخيصة", "رخيصا",
        "رخيصة الثمن", "منخفضة",
        "اقتصادي", "اقتصادية"
    ],
    "moderate": [
        "moderate", "mid range",
        "reasonable price", "medium price",
        "معتدل", "معتدلة", "متوسط",
        "متوسطة", "معقولة"
    ],
    "expensive": [
        "expensive", "high end",
        "غالي", "غالية", "باهظ",
        "باهظة", "مرتفعة"
    ]
}

# Original notebook cell index 58
FOOD_ALIASES = {
    "indian": [
        "indian", "هندي", "هندية", "هنديا", "الهندي"
    ],
    "italian": [
        "italian", "إيطالي", "إيطالية", "إيطاليا", "الإيطالي"
    ],
    "chinese": [
        "chinese", "صيني", "صينية", "صينيا", "الصيني"
    ],
    "turkish": [
        "turkish", "تركي", "تركية", "تركيا", "التركي"
    ],
    "thai": [
        "thai", "تايلاندي", "تايلاندية", "تايلانديا"
    ],
    "french": [
        "french", "فرنسي", "فرنسية", "فرنسيا"
    ],
    "british": [
        "british", "بريطاني", "بريطانية"
    ],
    "european": [
        "european", "أوروبي", "أوروبية"
    ],
    "lebanese": [
        "lebanese", "لبناني", "لبنانية"
    ],
    "mediterranean": [
        "mediterranean", "متوسطي", "البحر المتوسط"
    ],
    "international": [
        "international", "عالمي", "عالمية"
    ],
    "asian oriental": [
        "asian oriental", "آسيوي شرقي", "آسيوي"
    ],
    "japanese": [
        "japanese", "ياباني", "يابانية"
    ],
    "seafood": [
        "seafood", "sea food",
        "مأكولات بحرية", "طعام بحري"
    ],
    "vegetarian": [
        "vegetarian", "نباتي", "نباتية"
    ]
}

# Original notebook cell index 58
DAY_ALIASES = {
    "monday": ["monday", "الاثنين", "الإثنين"],
    "tuesday": ["tuesday", "الثلاثاء"],
    "wednesday": ["wednesday", "الأربعاء"],
    "thursday": ["thursday", "الخميس"],
    "friday": ["friday", "الجمعة"],
    "saturday": ["saturday", "السبت"],
    "sunday": ["sunday", "الأحد"]
}

# Original notebook cell index 58
PARKING_ALIASES = {
    "yes": [
        "free parking", "with parking",
        "has parking", "parking",
        "موقف سيارات", "مواقف سيارات",
        "موقف للسيارات", "مواقف للسيارات"
    ],
    "no": [
        "without parking", "no parking",
        "بدون موقف سيارات",
        "بدون مواقف سيارات"
    ]
}

# Original notebook cell index 58
INTERNET_ALIASES = {
    "yes": [
        "wifi", "wi-fi", "internet",
        "free wifi", "واي فاي",
        "إنترنت", "انترنت"
    ],
    "no": [
        "without internet", "no wifi",
        "بدون إنترنت"
    ]
}

# Original notebook cell index 58
ATTRACTION_ALIASES = {
    "museum": ["museum", "متحف"],
    "park": ["park", "حديقة"],
    "theatre": ["theatre", "theater", "مسرح"],
    "cinema": ["cinema", "سينما"],
    "swimmingpool": ["swimming pool", "مسبح"]
}

# Original notebook cell index 58
def contains_phrase(text, phrase):

    phrase = normalize_rag_text(phrase)

    pattern = (
        r"(?<!\w)"
        + re.escape(phrase)
        + r"(?!\w)"
    )

    return bool(re.search(pattern, text))

# Original notebook cell index 58
def extract_slot_value(text, aliases):

    text = normalize_rag_text(text)

    matches = []

    for canonical, variants in aliases.items():

        for variant in variants:

            normalized = normalize_rag_text(variant)

            if contains_phrase(text, normalized):

                matches.append(
                    (len(normalized), canonical)
                )

    if not matches:
        return None

    # Prefer specific phrases over short phrases.
    # Example: "without parking" over "parking".
    matches.sort(reverse=True)

    longest = matches[0][0]

    values = {
        value
        for length, value in matches
        if length == longest
    }

    if len(values) != 1:
        return None

    return next(iter(values))

# Original notebook cell index 58
def get_active_user_messages(history):

    messages = [
        turn["text"]
        for turn in history
        if turn["role"] == "user"
    ]

    active_domain = None
    start_index = 0

    for index, message in enumerate(messages):

        detected = detect_rag_domain([
            {
                "role": "user",
                "text": message
            }
        ])

        if detected is not None:

            if (
                active_domain is not None
                and detected != active_domain
            ):

                # Do not mix old hotel constraints
                # with a new restaurant or train request.
                start_index = index

            active_domain = detected

    return (
        active_domain,
        messages[start_index:]
    )

# Original notebook cell index 58
def get_database_values(language, domain, field):

    group = knowledge_base_df[
        (knowledge_base_df["language"] == language)
        &
        (knowledge_base_df["domain"] == domain)
    ]

    values = set()

    for record in group["record"]:

        value = record.get(field)

        if isinstance(value, str):

            if value.strip() and value != "?":

                values.add(value)

    return sorted(
        values,
        key=lambda value: (
            -len(normalize_rag_text(value)),
            value
        )
    )

# Original notebook cell index 58
def find_known_entity(text, values, min_length=3):

    text = normalize_rag_text(text)

    matches = []

    for value in values:

        normalized = normalize_rag_text(value)

        if len(normalized) < min_length:
            continue

        if contains_phrase(text, normalized):

            matches.append(value)

    if not matches:
        return None

    longest = len(
        normalize_rag_text(matches[0])
    )

    candidates = [
        value
        for value in matches
        if len(normalize_rag_text(value)) == longest
    ]

    if len(candidates) != 1:
        return None

    return candidates[0]

# Original notebook cell index 58
def extract_train_route(text, language):

    text = normalize_rag_text(text)

    if language == "en":

        pattern = r"\bfrom\s+(.+?)\s+to\s+(.+)"

    else:

        pattern = r"(?:^|\s)من\s+(.+?)\s+الي\s+(.+)"

    match = re.search(pattern, text)

    if not match:
        return None

    departure_values = get_database_values(
        language,
        "train",
        "departure"
    )

    destination_values = get_database_values(
        language,
        "train",
        "destination"
    )

    departure = find_known_entity(
        match.group(1),
        departure_values
    )

    destination = find_known_entity(
        match.group(2),
        destination_values
    )

    return {
        "departure": departure,
        "destination": destination
    }

# Original notebook cell index 58
def time_to_minutes(value):

    match = re.fullmatch(
        r"(\d{1,2}):(\d{2})",
        str(value).strip()
    )

    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2))

    if not (
        0 <= hour <= 23
        and 0 <= minute <= 59
    ):
        return None

    return hour * 60 + minute

# Original notebook cell index 58
def extract_time_constraints(text):

    text = normalize_rag_text(text)

    constraints = {}

    patterns = {
        "arrive_by": [
            r"arrive by\s+(\d{1,2}:\d{2})",
            r"arrival by\s+(\d{1,2}:\d{2})"
        ],
        "arrive_before": [
            r"arrive before\s+(\d{1,2}:\d{2})",
            r"الوصول قبل\s*(?:الساعه\s*)?(\d{1,2}:\d{2})"
        ],
        "leave_after": [
            r"leave after\s+(\d{1,2}:\d{2})",
            r"depart after\s+(\d{1,2}:\d{2})",
            r"المغادره بعد\s*(?:الساعه\s*)?(\d{1,2}:\d{2})"
        ],
        "leave_at": [
            r"leave at\s+(\d{1,2}:\d{2})",
            r"depart at\s+(\d{1,2}:\d{2})",
            r"المغادره\s*(?:الساعه\s*)?(\d{1,2}:\d{2})"
        ]
    }

    for field, variants in patterns.items():

        for pattern in variants:

            match = re.search(pattern, text)

            if match:

                minutes = time_to_minutes(
                    match.group(1)
                )

                if minutes is not None:

                    constraints[field] = minutes

    return constraints

# Original notebook cell index 58
def extract_rag_constraints(
    history,
    language,
    domain=None
):

    detected_domain, user_messages = (
        get_active_user_messages(history)
    )

    domain = domain or detected_domain

    constraints = {}

    unresolved = []

    for message in user_messages:

        text = normalize_rag_text(message)

        # Common location and price constraints.
        if domain in [
            "restaurant",
            "hotel",
            "attraction"
        ]:

            area = extract_slot_value(
                text,
                AREA_ALIASES
            )

            price = extract_slot_value(
                text,
                PRICE_ALIASES
            )

            if area:
                constraints["area"] = area

            if price:
                constraints["pricerange"] = price

            # Identify named entities from the database.
            entity_names = get_database_values(
                language,
                domain,
                "name"
            )

            entity = find_known_entity(
                text,
                entity_names,
                min_length=5
            )

            if entity:
                constraints["name"] = entity

        # Restaurant requirements.
        if domain == "restaurant":

            cuisine = extract_slot_value(
                text,
                FOOD_ALIASES
            )

            if cuisine:

                constraints["food"] = cuisine

        # Hotel requirements.
        elif domain == "hotel":

            parking = extract_slot_value(
                text,
                PARKING_ALIASES
            )

            internet = extract_slot_value(
                text,
                INTERNET_ALIASES
            )

            if parking:
                constraints["parking"] = parking

            if internet:
                constraints["internet"] = internet

            stars = re.search(
                r"([1-5])\s*[- ]?\s*stars?",
                text
            )

            if not stars:

                stars = re.search(
                    r"([1-5])\s*(?:نجوم|نجمه)",
                    text
                )

            if stars:

                constraints["stars"] = stars.group(1)

        # Transportation requirements.
        elif domain == "train":

            route = extract_train_route(
                text,
                language
            )

            if route is not None:

                constraints.pop("departure", None)
                constraints.pop("destination", None)

                unresolved = [
                    item
                    for item in unresolved
                    if item not in [
                        "departure",
                        "destination"
                    ]
                ]

                for field, value in route.items():

                    if value:

                        constraints[field] = value

                    else:

                        unresolved.append(field)

            day = extract_slot_value(
                text,
                DAY_ALIASES
            )

            if day:
                constraints["day"] = day

            new_times = extract_time_constraints(
                text
            )

            if new_times:

                if (
                    "arrive_by" in new_times
                    or "arrive_before" in new_times
                ):

                    constraints.pop("arrive_by", None)
                    constraints.pop("arrive_before", None)

                if (
                    "leave_at" in new_times
                    or "leave_after" in new_times
                ):

                    constraints.pop("leave_at", None)
                    constraints.pop("leave_after", None)

                constraints.update(new_times)

            elif re.search(r"\d{1,2}:\d{2}", text):

                unresolved.append(
                    "unrecognized_time_constraint"
                )

        # Attraction requirements.
        elif domain == "attraction":

            attraction_type = extract_slot_value(
                text,
                ATTRACTION_ALIASES
            )

            if attraction_type:

                constraints["type"] = attraction_type

    if domain == "train":

        for field in [
            "departure",
            "destination"
        ]:

            if field not in constraints:

                unresolved.append(field)

    return {

        "domain": domain,

        "constraints": constraints,

        "unresolved": sorted(set(unresolved))
    }

# Original notebook cell index 58
def record_matches_constraints(
    record,
    constraints
):

    for field, expected in constraints.items():

        if field in [
            "arrive_by",
            "arrive_before",
            "leave_after",
            "leave_at"
        ]:

            database_field = (
                "arriveBy"
                if field.startswith("arrive")
                else "leaveAt"
            )

            actual = time_to_minutes(
                record.get(database_field, "")
            )

            if actual is None:
                return False

            if (
                field == "arrive_by"
                and actual > expected
            ):
                return False

            if (
                field == "arrive_before"
                and actual >= expected
            ):
                return False

            if (
                field == "leave_after"
                and actual <= expected
            ):
                return False

            if (
                field == "leave_at"
                and actual != expected
            ):
                return False

        else:

            actual = normalize_rag_text(
                record.get(field, "")
            )

            expected_normalized = (
                normalize_rag_text(expected)
            )

            if actual != expected_normalized:

                return False

    return True

# Original notebook cell index 58
def retrieve_hybrid_knowledge(
    history,
    language,
    domain=None,
    top_k=3
):

    start = time.perf_counter()

    extracted = extract_rag_constraints(
        history,
        language,
        domain
    )

    domain = extracted["domain"]

    constraints = extracted["constraints"]

    unresolved = extracted["unresolved"]

    result = {

        "domain": domain,

        "constraints": constraints,

        "unresolved": unresolved,

        "results": [],

        "matching_records": 0,

        "status": "no_match"
    }

    index_key = (language, domain)

    if index_key not in RAG_INDEX:

        result["status"] = "unknown_domain"

    elif unresolved:

        result["status"] = "needs_clarification"

    elif not constraints:

        result["status"] = "no_constraints"

    else:

        index = RAG_INDEX[index_key]

        records = index["records"]

        matching_indices = [

            i

            for i, record in enumerate(
                records["record"]
            )

            if record_matches_constraints(
                record,
                constraints
            )
        ]

        result["matching_records"] = len(
            matching_indices
        )

        if matching_indices:

            query = build_rag_query(history)

            query_vector = (
                index["vectorizer"].transform(
                    [query]
                )
            )

            scores = cosine_similarity(

                query_vector,

                index["matrix"][matching_indices]

            ).ravel()

            order = np.argsort(
                -scores,
                kind="stable"
            )[:top_k]

            for rank in order:

                row_index = matching_indices[rank]

                row = records.iloc[row_index]

                result["results"].append({

                    "document_id": row["document_id"],

                    "language": language,

                    "domain": domain,

                    "source": row["source"],

                    "similarity": float(scores[rank]),

                    "document": row["document"],

                    "record": row["record"]
                })

            result["status"] = "matched"

    result["retrieval_time_ms"] = (
        time.perf_counter() - start
    ) * 1000

    return result

# Original notebook cell index 58
EVIDENCE_FIELDS = {

    "restaurant": [
        "name", "food", "area",
        "pricerange", "address", "phone"
    ],

    "hotel": [
        "name", "area", "pricerange",
        "parking", "internet", "stars",
        "address", "phone", "price"
    ],

    "train": [
        "trainID", "departure", "destination",
        "day", "leaveAt", "arriveBy",
        "duration", "price"
    ],

    "attraction": [
        "name", "type", "area",
        "address", "entrance fee",
        "phone", "openhours"
    ]
}

# Original notebook cell index 58
def compact_evidence(item):

    record = item["record"]

    domain = item["domain"]

    fields = EVIDENCE_FIELDS.get(
        domain,
        []
    )

    parts = []

    for field in fields:

        value = record.get(field)

        if value is None or value == "?":

            continue

        if isinstance(value, (dict, list)):

            value = json.dumps(
                value,
                ensure_ascii=False
            )

        parts.append(
            f"{field}: {value}"
        )

    return " | ".join(parts)

# Original notebook cell index 58
def build_hybrid_augmented_history(
    history,
    retrieval,
    language
):

    if not retrieval["results"]:

        return [
            turn.copy()
            for turn in history
        ]

    assert history[-1]["role"] == "user"

    # Supply the highest-ranked matching record.
    evidence = compact_evidence(
        retrieval["results"][0]
    )

    prefix = (

        "معلومات من قاعدة البيانات: "

        if language == "ar"

        else "Database information: "
    )

    return (

        [
            turn.copy()
            for turn in history[:-1][-3:]
        ]

        + [{
            "role": "assistant",
            "text": prefix + evidence
        }]

        + [history[-1].copy()]
    )

# Original notebook cell index 58
@torch.inference_mode()
def generate_hybrid_rag_reply(
    model_name,
    history,
    language,
    use_rag=True
):

    activate_chat_model(model_name)

    start = time.perf_counter()

    retrieval = {

        "domain": None,

        "constraints": {},

        "unresolved": [],

        "results": [],

        "matching_records": 0,

        "retrieval_time_ms": 0.0,

        "status": "disabled"
    }

    generation_history = history

    if use_rag:

        retrieval = retrieve_hybrid_knowledge(
            history,
            language
        )

        generation_history = (
            build_hybrid_augmented_history(

                history,

                retrieval,

                language
            )
        )

    generated = generate_chat_reply(

        model_name,

        generation_history,

        language
    )

    # Preserve model output separately from
    # database-backed evidence.
    # Never treat a generated booking as real.

    return {

        **generated,

        "rag_enabled": use_rag,

        "retrieval_status": retrieval["status"],

        "constraints": retrieval["constraints"],

        "unresolved": retrieval["unresolved"],

        "matching_records": retrieval[
            "matching_records"
        ],

        "retrieved_sources": retrieval["results"],

        "rag_evidence_supplied": bool(
            retrieval["results"]
        ),

        "generation_fact_verified": False,

        "retrieval_time_ms": retrieval[
            "retrieval_time_ms"
        ],

        "total_response_time_ms": (
            time.perf_counter() - start
        ) * 1000
    }

# Original notebook cell index 61
def rag_status_message(result, language):

    status = result["retrieval_status"]
    count = result["matching_records"]

    if status == "matched":

        return (
            f"عدد السجلات المطابقة: {count}"
            if language == "ar"
            else f"Matching database records: {count}"
        )

    if status == "no_match":

        return (
            "لا توجد سجلات تطابق جميع المتطلبات المستخرجة."
            if language == "ar"
            else "No records match all extracted requirements."
        )

    if status == "needs_clarification":

        fields = ", ".join(result["unresolved"])

        return (
            f"معلومات تحتاج إلى توضيح: {fields}"
            if language == "ar"
            else f"More information required: {fields}"
        )

    if status == "no_constraints":

        return (
            "لم يتم تحديد متطلبات بحث كافية."
            if language == "ar"
            else "No supported search requirements identified."
        )

    if status == "unknown_domain":

        return (
            "لا توجد قاعدة بيانات مناسبة لهذا الطلب."
            if language == "ar"
            else "No supported database domain identified."
        )

    return "RAG disabled"

# Portable inference entry points (new; no training on import).
MODEL_NAMES = ('LSTM', 'Custom Transformer', 'Pretrained mT5')
ROOT = None

def initialize(root):
    """Initialize local tokenizers and original travel index from the Cell 25 archive."""
    global ROOT, sp, PAD_ID, BOS_ID, EOS_ID, EN_ID, AR_ID, USER_ID, SYSTEM_ID
    global mt5_tokenizer, MT5_PAD_ID, MT5_EOS_ID, knowledge_base_df, RAG_INDEX
    root = Path(root).expanduser().resolve()
    if ROOT == root:
        return
    if ROOT is not None:
        raise RuntimeError('Restart the process before selecting a different model archive.')
    required = ['tokenizers/polychat_bpe.model', 'tokenizers/mT5',
                'models/LSTM/best_model.pt', 'models/LSTM/model_config.json',
                'models/Transformer/best_model.pt', 'models/Transformer/model_config.json',
                'models/mT5/full_training/best_model/config.json',
                'models/mT5/full_training/best_model/model_state.pt', 'rag/knowledge_base.json']
    missing = [name for name in required if not (root/name).exists()]
    if missing:
        raise FileNotFoundError(f'Invalid export root {root}; missing {missing}')
    sp = spm.SentencePieceProcessor(model_file=str(root/'tokenizers/polychat_bpe.model'))
    PAD_ID, BOS_ID, EOS_ID = sp.pad_id(), sp.bos_id(), sp.eos_id()
    EN_ID, AR_ID, USER_ID, SYSTEM_ID = [sp.piece_to_id(t) for t in ['[EN]','[AR]','[USER]','[SYSTEM]']]
    assert (sp.get_piece_size(),PAD_ID,BOS_ID,EOS_ID,EN_ID,AR_ID,USER_ID,SYSTEM_ID)==(16000,0,2,3,4,5,6,7)
    mt5_tokenizer = AutoTokenizer.from_pretrained(str(root/'tokenizers/mT5'), local_files_only=True, use_fast=True)
    MT5_PAD_ID, MT5_EOS_ID = mt5_tokenizer.pad_token_id, mt5_tokenizer.eos_token_id
    assert (MT5_PAD_ID, MT5_EOS_ID)==(0,1)
    knowledge_base_df = pd.DataFrame(json.loads((root/'rag/knowledge_base.json').read_text(encoding='utf-8')))
    assert len(knowledge_base_df)==6100, 'Unexpected knowledge base size'
    RAG_INDEX = {}
    for (language, domain), group in knowledge_base_df.groupby(['language','domain']):
        group = group.reset_index(drop=True)
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,4), sublinear_tf=True,max_features=50000,dtype=np.float32)
        matrix = vectorizer.fit_transform(group['normalized_document'])
        RAG_INDEX[language,domain] = {'vectorizer':vectorizer,'matrix':matrix,'records':group}
    for record in knowledge_base_df[knowledge_base_df['domain']=='restaurant']['record']:
        cuisine = str(record.get('food','')).strip().lower()
        if cuisine and cuisine!='?':
            FOOD_ALIASES.setdefault(cuisine,[cuisine])
    ROOT = root

def ensure_model(name):
    if ROOT is None:
        raise RuntimeError('Call initialize(export_root) first.')
    if name not in MODEL_NAMES:
        raise ValueError(name)
    if name in CHAT_MODELS:
        return CHAT_MODELS[name][0]
    release_chat_models()
    if name=='Pretrained mT5':
        model = load_mt5_checkpoint(ROOT/'models/mT5/full_training/best_model').cpu()
        generator, expected = generate_mt5_batch, 300176768
    else:
        folder = ROOT/'models'/('LSTM' if name=='LSTM' else 'Transformer')
        config = json.loads((folder/'model_config.json').read_text())
        cls, generator, expected = (LSTMSeq2Seq,generate_lstm_batch,13324992) if name=='LSTM' else (CustomTransformer,generate_transformer_batch,9626624)
        model = cls(config)
        checkpoint = torch.load(folder/'best_model.pt',map_location='cpu',weights_only=True)
        state = checkpoint.get('model_state_dict',checkpoint.get('state_dict',checkpoint))
        model.load_state_dict(state,strict=True)
    assert sum(p.numel() for p in model.parameters())==expected
    model.eval()
    CHAT_MODELS[name] = (model,generator)
    return model

def reply(name, history, language, use_rag=True):
    ensure_model(name)
    with torch.inference_mode():
        return generate_hybrid_rag_reply(name,history,language,use_rag=use_rag)

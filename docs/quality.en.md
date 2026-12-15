# Model performance and recommended default

The custom Transformer is the default because it achieved the highest overall test BLEU (12.2082), chrF (28.2979) and ROUGE-L (0.3136) among the three models. Its Arabic test BLEU was 14.3161, compared with mT5 at 8.8009 and LSTM at 8.2258. mT5 achieved the highest English test BLEU (10.9887). LSTM had the fastest measured batched inference, 7.28 ms per response. These scores use 400 held-out generation examples per model, not every possible conversation.

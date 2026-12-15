# Select or change a chatbot model and understand its architecture

PolyChat provides three models: LSTM with Bahdanau attention (13,324,992 parameters), a custom encoder-decoder Transformer (9,626,624 parameters), and fine-tuned mT5-small (300,176,768 parameters). The LSTM uses recurrent states; the Transformer uses manually implemented multi-head self-attention and cross-attention; mT5 uses multilingual pretraining. To change the chatbot model, open the Model dropdown and select its name.

import torch
import torch.nn as nn
from torchcrf import CRF
import numpy as np


class BiLSTM_CRF(nn.Module):
    """BiLSTM-CRF model for POS tagging"""
    def __init__(self, vocab_size, tagset_size, embedding_dim, char_vocab_size,
                 char_embedding_dim, char_hidden_dim, hidden_dim,
                 num_layers=2, dropout=0.5, pretrained_embeddings=None,
                 freeze_embeddings=False, pad_idx=0, char_pad_idx=0):
        super(BiLSTM_CRF, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.char_embedding_dim = char_embedding_dim
        self.char_hidden_dim = char_hidden_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tagset_size = tagset_size
        self.num_layers = num_layers
        self.pad_idx = pad_idx
        self.char_pad_idx = char_pad_idx
        
        # Word embeddings
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=freeze_embeddings, padding_idx=pad_idx)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        # Character encoder
        class CharEncoder(nn.Module):
            def __init__(self, char_vocab_size, char_embedding_dim, char_hidden_dim, char_pad_idx):
                super(CharEncoder, self).__init__()
                self.embedding = nn.Embedding(char_vocab_size, char_embedding_dim, padding_idx=char_pad_idx)
                self.lstm = nn.LSTM(char_embedding_dim, char_hidden_dim // 2,
                                   num_layers=1, bidirectional=True, batch_first=True)
            
            def forward(self, char_ids):
                batch_size, seq_len, max_word_len = char_ids.size()
                char_embeds = self.embedding(char_ids)
                char_embeds = char_embeds.view(batch_size * seq_len, max_word_len, -1)
                _, (char_hidden, _) = self.lstm(char_embeds)
                char_features = torch.cat([char_hidden[-2], char_hidden[-1]], dim=1)
                return char_features.view(batch_size, seq_len, -1)
        
        self.char_encoder = CharEncoder(char_vocab_size, char_embedding_dim, char_hidden_dim, char_pad_idx)
        
        # Combined input size
        combined_embedding_dim = embedding_dim + char_hidden_dim
        
        # BiLSTM - only 1 layer for the main LSTM
        self.lstm = nn.LSTM(combined_embedding_dim, hidden_dim // 2,
                           num_layers=1,
                           bidirectional=True, batch_first=True)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)
    
    def forward(self, sentences, char_ids, tags=None, mask=None):
        # Word embeddings
        word_embeds = self.embedding(sentences)
        word_embeds = self.dropout(word_embeds)
        
        # Character features
        char_features = self.char_encoder(char_ids)
        char_features = self.dropout(char_features)
        
        # Concatenate word and character features
        combined_embeds = torch.cat([word_embeds, char_features], dim=2)
        
        # BiLSTM
        lstm_out, _ = self.lstm(combined_embeds)
        lstm_out = self.dropout(lstm_out)
        
        # Linear projection
        emissions = self.fc(lstm_out)
        
        if tags is not None:
            if mask is None:
                mask = torch.ones_like(sentences, dtype=torch.bool)
            log_likelihood = self.crf(emissions, tags, mask=mask, reduction='mean')
            return -log_likelihood
        else:
            if mask is None:
                mask = torch.ones_like(sentences, dtype=torch.bool)
            decoded = self.crf.decode(emissions, mask=mask)
            return decoded


class BiLSTM_CRF_NER(nn.Module):
    """BiLSTM-CRF model for NER without POS tags"""
    def __init__(self, vocab_size, tagset_size, embedding_dim, hidden_dim,
                 num_layers=2, dropout=0.5, pretrained_embeddings=None,
                 freeze_embeddings=False, pad_idx=0):
        super(BiLSTM_CRF_NER, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tagset_size = tagset_size
        self.num_layers = num_layers
        self.pad_idx = pad_idx
        
        # Word embeddings
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=freeze_embeddings, padding_idx=pad_idx)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        # BiLSTM
        self.lstm = nn.LSTM(embedding_dim, hidden_dim // 2,
                           num_layers=num_layers,
                           bidirectional=True, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0)
        
        self.dropout = nn.Dropout(dropout)
        self.hidden2tag = nn.Linear(hidden_dim, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)
    
    def forward(self, sentences, tags=None, mask=None):
        # Word embeddings
        word_embeds = self.embedding(sentences)
        word_embeds = self.dropout(word_embeds)
        
        # BiLSTM
        lstm_out, _ = self.lstm(word_embeds)
        lstm_out = self.dropout(lstm_out)
        
        # Linear projection
        emissions = self.hidden2tag(lstm_out)
        
        if tags is not None:
            if mask is None:
                mask = torch.ones_like(sentences, dtype=torch.bool)
            log_likelihood = self.crf(emissions, tags, mask=mask, reduction='mean')
            return -log_likelihood
        else:
            if mask is None:
                mask = torch.ones_like(sentences, dtype=torch.bool)
            decoded = self.crf.decode(emissions, mask=mask)
            return decoded


class BiLSTM_CRF_POS(nn.Module):
    """BiLSTM-CRF model for NER with POS tags"""
    def __init__(self, vocab_size, pos_vocab_size, tagset_size,
                 embedding_dim, pos_embedding_dim, hidden_dim,
                 num_layers=2, dropout=0.5, pretrained_embeddings=None,
                 freeze_embeddings=False, pad_idx=0, pos_pad_idx=0):
        super(BiLSTM_CRF_POS, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.pos_embedding_dim = pos_embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.pos_vocab_size = pos_vocab_size
        self.tagset_size = tagset_size
        self.num_layers = num_layers
        self.pad_idx = pad_idx
        self.pos_pad_idx = pos_pad_idx
        
        # Word embeddings
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=freeze_embeddings, padding_idx=pad_idx)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        # POS embeddings
        self.pos_embedding = nn.Embedding(pos_vocab_size, pos_embedding_dim,
                                         padding_idx=pos_pad_idx)
        
        # Combined input size
        combined_embedding_dim = embedding_dim + pos_embedding_dim
        
        # BiLSTM
        self.lstm = nn.LSTM(combined_embedding_dim, hidden_dim // 2,
                           num_layers=num_layers,
                           bidirectional=True, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0)
        
        self.dropout = nn.Dropout(dropout)
        self.hidden2tag = nn.Linear(hidden_dim, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)
    
    def forward(self, sentences, pos_tags, tags=None, mask=None):
        # Get word embeddings
        word_embeds = self.embedding(sentences)
        word_embeds = self.dropout(word_embeds)
        
        # Get POS embeddings
        pos_embeds = self.pos_embedding(pos_tags)
        pos_embeds = self.dropout(pos_embeds)
        
        # Concatenate word and POS embeddings
        combined_embeds = torch.cat([word_embeds, pos_embeds], dim=2)
        
        # BiLSTM
        lstm_out, _ = self.lstm(combined_embeds)
        lstm_out = self.dropout(lstm_out)
        
        # Linear projection
        emissions = self.hidden2tag(lstm_out)
        
        if tags is not None:
            if mask is None:
                mask = torch.ones_like(sentences, dtype=torch.bool)
            log_likelihood = self.crf(emissions, tags, mask=mask, reduction='mean')
            return -log_likelihood
        else:
            if mask is None:
                mask = torch.ones_like(sentences, dtype=torch.bool)
            decoded = self.crf.decode(emissions, mask=mask)
            return decoded


class ModelLoader:
    """Load and manage all models"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.pos_model = None
        self.ner_model = None
        self.ner_pos_model = None
        
        # Vocabularies
        self.word2idx = None
        self.idx2word = None
        self.char2idx = None
        self.idx2char = None
        self.pos2idx = None
        self.idx2pos = None
        self.ner2idx = None
        self.idx2ner = None
        
    def load_pos_model(self, model_path, vocab_path='pos_vocab.pkl'):
        """Load POS tagging model"""
        print(f"Loading POS model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract model parameters
        model_state = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        
        # Load vocabularies - try checkpoint first, then separate file
        if 'vocab_data' in checkpoint and checkpoint['vocab_data'] is not None:
            vocab_data = checkpoint['vocab_data']
            self.word2idx = vocab_data['word2idx']
            self.idx2word = vocab_data['idx2word']
            self.char2idx = vocab_data['char2idx']
            self.idx2char = vocab_data['idx2char']
            self.pos2idx = vocab_data['tag2idx']
            self.idx2pos = vocab_data['idx2tag']
        else:
            # Load from separate vocabulary file
            import pickle
            print(f"Loading vocabularies from {vocab_path}...")
            with open(vocab_path, 'rb') as f:
                vocab_data = pickle.load(f)
            
            self.word2idx = vocab_data['word2idx']
            self.idx2word = vocab_data['idx2word']
            self.char2idx = vocab_data['char2idx']
            self.idx2char = vocab_data['idx2char']
            self.pos2idx = vocab_data['tag2idx']
            self.idx2pos = vocab_data['idx2tag']
        
        # Recreate model with CORRECT dimensions from checkpoint analysis
        # char_encoder.embedding: [84, 30] -> char_embedding_dim=30
        # char_encoder.lstm hidden: [100, 25] -> char_hidden=25 each direction, total 50
        # Combined input: 300 (word) + 50 (char) = 350
        # fc.weight: [49, 256] -> hidden_dim=256
        char_pad_token = '<CPAD>' if '<CPAD>' in self.char2idx else '<PAD>'
        
        self.pos_model = BiLSTM_CRF(
            vocab_size=len(self.word2idx),
            tagset_size=len(self.pos2idx),
            embedding_dim=300,
            char_vocab_size=len(self.char2idx),
            char_embedding_dim=30,   # Confirmed!
            char_hidden_dim=50,      # Bidirectional: 25 each way
            hidden_dim=256,          # Confirmed!
            num_layers=1,
            dropout=0.5,
            pad_idx=self.word2idx['<PAD>'],
            char_pad_idx=self.char2idx[char_pad_token]
        )
        
        self.pos_model.load_state_dict(model_state)
        self.pos_model.to(self.device)
        self.pos_model.eval()
        
        print("POS model loaded successfully!")
        return True
    
    def load_ner_model(self, model_path):
        """Load NER model without POS"""
        print(f"Loading NER model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract vocabularies
        vocab_data = checkpoint['vocab_data']
        ner_word2idx = vocab_data['word2idx']
        ner_idx2word = vocab_data['idx2word']
        self.ner2idx = vocab_data['tag2idx']
        self.idx2ner = vocab_data['idx2tag']
        
        # Recreate model
        self.ner_model = BiLSTM_CRF_NER(
            vocab_size=len(ner_word2idx),
            tagset_size=len(self.ner2idx),
            embedding_dim=300,
            hidden_dim=512,
            num_layers=2,
            dropout=0.5,
            pad_idx=ner_word2idx['<PAD>']
        )
        
        self.ner_model.load_state_dict(checkpoint['model_state_dict'])
        self.ner_model.to(self.device)
        self.ner_model.eval()
        
        # Store NER-specific vocabularies
        self.ner_word2idx = ner_word2idx
        self.ner_idx2word = ner_idx2word
        
        print("NER model loaded successfully!")
        return True
    
    def load_ner_pos_model(self, model_path):
        """Load NER model with POS"""
        print(f"Loading NER+POS model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract vocabularies
        vocab_data = checkpoint['vocab_data']
        ner_pos_word2idx = vocab_data['word2idx']
        ner_pos_idx2word = vocab_data['idx2word']
        ner_pos_pos2idx = vocab_data['pos2idx']
        ner_pos_idx2pos = vocab_data['idx2pos']
        ner_pos_tag2idx = vocab_data['tag2idx']
        ner_pos_idx2tag = vocab_data['idx2tag']
        
        # Recreate model
        self.ner_pos_model = BiLSTM_CRF_POS(
            vocab_size=len(ner_pos_word2idx),
            pos_vocab_size=len(ner_pos_pos2idx),
            tagset_size=len(ner_pos_tag2idx),
            embedding_dim=300,
            pos_embedding_dim=50,
            hidden_dim=512,
            num_layers=2,
            dropout=0.5,
            pad_idx=ner_pos_word2idx['<PAD>'],
            pos_pad_idx=ner_pos_pos2idx['<PAD>']
        )
        
        self.ner_pos_model.load_state_dict(checkpoint['model_state_dict'])
        self.ner_pos_model.to(self.device)
        self.ner_pos_model.eval()
        
        # Store NER+POS-specific vocabularies
        self.ner_pos_word2idx = ner_pos_word2idx
        self.ner_pos_idx2word = ner_pos_idx2word
        self.ner_pos_pos2idx = ner_pos_pos2idx
        self.ner_pos_idx2pos = ner_pos_idx2pos
        self.ner_pos_tag2idx = ner_pos_tag2idx
        self.ner_pos_idx2tag = ner_pos_idx2tag
        
        print("NER+POS model loaded successfully!")
        return True
    
    def tokenize(self, text):
        """Simple tokenization"""
        return text.split()
    
    def words_to_char_ids(self, words):
        """Convert words to character IDs"""
        max_word_len = max(len(word) for word in words)
        char_ids = []
        
        # Handle character UNK token (might be <CUNK> or <UNK>)
        char_unk_token = '<CUNK>' if '<CUNK>' in self.char2idx else '<UNK>'
        char_pad_token = '<CPAD>' if '<CPAD>' in self.char2idx else '<PAD>'
        
        for word in words:
            word_char_ids = [self.char2idx.get(c, self.char2idx[char_unk_token]) for c in word]
            # Pad to max_word_len
            word_char_ids += [self.char2idx[char_pad_token]] * (max_word_len - len(word))
            char_ids.append(word_char_ids)
        
        return char_ids
    
    def predict_pos(self, text):
        """Predict POS tags for text"""
        if not self.pos_model:
            raise ValueError("POS model not loaded!")
        
        tokens = self.tokenize(text)
        
        # Convert to indices
        token_ids = [self.word2idx.get(token.lower(), self.word2idx['<UNK>']) for token in tokens]
        char_ids = self.words_to_char_ids(tokens)
        
        # Create tensors
        input_tensor = torch.LongTensor([token_ids]).to(self.device)
        char_tensor = torch.LongTensor([char_ids]).to(self.device)
        mask = torch.ones_like(input_tensor, dtype=torch.bool)
        
        # Predict
        with torch.no_grad():
            predictions = self.pos_model(input_tensor, char_tensor, mask=mask)[0]
        
        # Convert predictions to tags
        predicted_tags = [self.idx2pos[p] for p in predictions]
        
        return {
            'tokens': tokens,
            'pos_tags': predicted_tags
        }
    
    def predict_ner(self, text):
        """Predict NER tags without POS"""
        if not self.ner_model:
            raise ValueError("NER model not loaded!")
        
        tokens = self.tokenize(text)
        
        # Convert to indices
        token_ids = [self.ner_word2idx.get(token.lower(), self.ner_word2idx['<UNK>']) for token in tokens]
        
        # Create tensors
        input_tensor = torch.LongTensor([token_ids]).to(self.device)
        mask = torch.ones_like(input_tensor, dtype=torch.bool)
        
        # Predict
        with torch.no_grad():
            predictions = self.ner_model(input_tensor, mask=mask)[0]
        
        # Convert predictions to tags
        predicted_tags = [self.idx2ner[p] for p in predictions]
        
        return {
            'tokens': tokens,
            'ner_tags': predicted_tags
        }
    
    def predict_ner_with_pos(self, text, pos_tags=None):
        """Predict NER tags with POS"""
        if not self.ner_pos_model:
            raise ValueError("NER+POS model not loaded!")
        
        tokens = self.tokenize(text)
        
        # If POS tags not provided, use POS model to predict them
        if pos_tags is None:
            if self.pos_model:
                pos_result = self.predict_pos(text)
                pos_tags = pos_result['pos_tags']
            else:
                raise ValueError("POS tags not provided and POS model not loaded!")
        
        # Convert to indices
        token_ids = [self.ner_pos_word2idx.get(token.lower(), self.ner_pos_word2idx['<UNK>']) for token in tokens]
        pos_ids = [self.ner_pos_pos2idx.get(pos, self.ner_pos_pos2idx['<UNK>']) for pos in pos_tags]
        
        # Create tensors
        input_tensor = torch.LongTensor([token_ids]).to(self.device)
        pos_tensor = torch.LongTensor([pos_ids]).to(self.device)
        mask = torch.ones_like(input_tensor, dtype=torch.bool)
        
        # Predict
        with torch.no_grad():
            predictions = self.ner_pos_model(input_tensor, pos_tensor, mask=mask)[0]
        
        # Convert predictions to tags
        predicted_tags = [self.ner_pos_idx2tag[p] for p in predictions]
        
        return {
            'tokens': tokens,
            'pos_tags': pos_tags,
            'ner_tags': predicted_tags
        }

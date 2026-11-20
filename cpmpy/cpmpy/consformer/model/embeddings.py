import torch
import torch.nn as nn


class EmbeddingLayer(nn.Module):
    def __init__(self, embedding_size, vocab_size=None):
        super().__init__()
        self.embedding_layer = nn.Embedding(vocab_size, embedding_size)

    def forward(self, x):
        batch_size, seq_len, input_size = x.size()
        if input_size != 1:  # if input is represented as one-hot, retrieve the index
            # HETDOM COMPATIBLE? maybe almost-ok for idea #1, but need to mask/clamp illegal values for each var!!
            # and would have to be reviewed for #2 (though i wonder if ok to keep meta-domain? 
            # cuz "idx" here is actually idx in meta-domain dictionary no? and not mathematical semantics, right?)
            x_index = torch.argmax(x, dim=-1)
        else:
            x_index = x.squeeze(-1)  # change (batch_size, seq_len, 1) to just (batch_size, seq_len)
        x = self.embedding_layer(x_index)  # outputs (batch_size, seq_len, input_size
        return x


class DomainEncodingLayer(nn.Module):
    def __init__(self, embedding_size, features_size):
        super().__init__()
        self.encoding_layer = nn.Linear(features_size, embedding_size)

    def forward(self, domain_features):
        batch_size, seq_len, feats_size = domain_features.size()
        assert feats_size == self.encoding_layer.in_features # TODO: useful?
        x = self.encoding_layer(domain_features)
        return x


# class DomainEncoder(nn.Module):
#     def __init__(self, domain_size, embedding_size):
#         super().__init__()
#         # Bias-free layers keep an all-zero padded signature mapped to zero.
#         self.metadata_size = 4
#         self.domain_size = domain_size
#         self.embedding_size = embedding_size

#         # Note: assumes we do not intentionally want to compress the representation into a smaller embedding size
#         assert self.embedding_size >= (self.domain_size + self.metadata_size), "Embedding not large enough for extra domain encoding"

#         # TODO: to be enabled as a seperate toggle to test, for now unused
#         # self.signature_projection = nn.Linear(domain_size, embedding_size, bias=False)
#         # self.metadata_projection = nn.Sequential(
#         #     nn.Linear(self.metadata_size, embedding_size, bias=False),
#         #     nn.GELU(),
#         #     nn.Linear(embedding_size, embedding_size, bias=False),
#         # )

#     def forward(self, x, domain_features):
#         # expected_size = self.domain_size + self.metadata_size
#         # if domain_features.shape[-1] != expected_size:
#         #     raise ValueError(
#         #         f"Domain feature width must be {expected_size}, got {domain_features.shape[-1]}."
#         #     )
#         assert ((x.shape[0] == domain_features.shape[0]) and (x.shape[1] == domain_features.shape[1]))
#         batch_size, seq_len, domain_size = x.shape
#         _, _, metadata_size = domain_features.shape

#         # if concat with no projection:
#         return torch.cat((x, domain_features), dim=-1)

#         # value_signature = domain_features[..., :self.signature_projection.in_features]
#         # metadata = domain_features[..., self.signature_projection.in_features:]
#         # return self.signature_projection(value_signature) + self.metadata_projection(metadata)


class FixedAbsolutePositionalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(16384).type_as(inv_freq)
        sinusoid_inp = torch.einsum("i , j -> i j", t, inv_freq)
        emb = torch.cat((sinusoid_inp.sin(), sinusoid_inp.cos()), dim=-1)
        self.embed = nn.Embedding.from_pretrained(emb, freeze=True)

    def forward(self, position_ids: torch.Tensor):
        return self.embed(position_ids.long())


# import math
# class FixedAbsolutePositionalEmbedding(nn.Module):
#     def __init__(self, dim: int, dropout: float = 0.1, max_len: int = 16384):
#         super().__init__()
#         # self.dropout = nn.Dropout(p=dropout)
#         position = torch.arange(max_len).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
#         pe = torch.zeros(max_len, 1, dim)
#         pe[:, 0, 0::2] = torch.sin(position * div_term)
#         pe[:, 0, 1::2] = torch.cos(position * div_term)
#         # self.register_buffer('pe', pe)
#         self.embed = nn.Embedding.from_pretrained(pe.view(max_len, -1), freeze=True)

#     def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
#         # x = x + self.pe[:x.size(0)]
#         # return self.dropout(x)
#         return self.embed(position_ids.long())
#         # return self.pe[:position_ids.size(-1)]


class EmbeddingMixer(nn.Module):
    def __init__(self, embed_dim=None, mix_strategy=None):
        super(EmbeddingMixer, self).__init__()
        self.embed_dim = embed_dim
        self.mix_strategy = mix_strategy

        self.token_weight = nn.Parameter(torch.ones(1))
        self.mask_weight = nn.Parameter(torch.ones(1))
        self.position_weight = nn.Parameter(torch.ones(1))
        self.domain_features_weight = nn.Parameter(torch.ones(1))

    def forward(self, token_embeds, mask_embeds, position_embeds, mask_inds=None, domain_embeds=None):
        """
        token_embeds: (batch_size, seq_len, embed_dim)
        mask_embeds: (embed_dim)
        position_embeds: (batch_size, seq_len, embed_dim)
        ... TODO: add doc for new additions
        """

        if mask_inds is None:
            mask_inds = torch.ones(token_embeds.shape[0], token_embeds.shape[1], dtype=torch.bool)

        if position_embeds is None:
            position_embeds = torch.tensor(0)

        if domain_embeds is None:
            domain_embeds = torch.tensor(0)

        if self.mix_strategy == "no":
            output_embeds = token_embeds + position_embeds + domain_embeds
            output_embeds[mask_inds] = output_embeds[mask_inds] + mask_embeds
        else:
            output_embeds = (
                (self.token_weight * token_embeds) + (self.position_weight * position_embeds) +
                (self.domain_features_weight * domain_embeds)
            )
            output_embeds[mask_inds] = output_embeds[mask_inds] + (self.mask_weight * mask_embeds)

        return output_embeds

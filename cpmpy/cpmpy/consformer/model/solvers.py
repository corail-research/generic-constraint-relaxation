from .modules import *
from .embeddings import *
from ..instance import DOMAIN_FEATURE_COUNT
from .. import constants


def random_assignment(like, domain_mask, hard_random_init=False):
    """
    Random initial assignments shaped like `like` (..., D), domain_mask: 0 inside each variable's domain, -inf outside.
    hard_random_init (hyperparameter, see get_hyperparameters): one-hot, a uniformly random value of the domain, so that the
    variables left unchanged by the subset improvement hold, for the loss, the value the network sees (its embedding takes the
    argmax); else the near-uniform softmax(rand) distributions of the original ConsFormer.
    """
    noise = torch.rand_like(like) + domain_mask
    if hard_random_init:
        return F.one_hot(torch.argmax(noise, dim=-1), like.shape[-1]).to(like.dtype)
    return torch.softmax(noise, dim=-1)


class ConsFormer(nn.Module):

    def __init__(self,
                 input_size: int,
                 embedding_size: int,
                 hidden_size: int,
                 num_heads: int,
                 expand_size: int,
                 output_size: int = 1,
                 attention: nn.Module = MultiHeadAttention,
                 act: nn.Module = nn.GELU,
                 drop_out: float = 0,
                 bias: bool = True,
                 num_layers=1,
                 vocab_size=None,
                 subset_threshold=0,
                 ape_dim=1,
                 mixing_strategy="add",
                 tau=0.1,
                 rpe="mask",
                 no_gumbel=False,
                 domain_encoding="no",
                 task="sudoku",
                 ):

        super().__init__()

        self.hidden_size = hidden_size
        domain_features_size = DOMAIN_FEATURE_COUNT

        self.mask_embedding = nn.Parameter(torch.empty(embedding_size).uniform_(-1, 1))
        if constants.SEP_TOKENS:  # one learned embedding per separator kind, see constants.SEP_MARKERS
            self.sep_embeddings = nn.Parameter(torch.empty(len(constants.SEP_MARKERS), embedding_size).uniform_(-1, 1))
        self.embedding_layer = EmbeddingLayer(embedding_size, vocab_size=vocab_size)

        # todo hetdom check APE and other embedding stuff later on!
        if ape_dim > 0:
            self.positional_encoding = FixedAbsolutePositionalEmbedding(embedding_size // ape_dim)
        elif ape_dim == 0:
            self.positional_encoding = None

        self.domain_encoding = domain_encoding
        if self.domain_encoding == "basic":
            # domain_embed = self.domain_encoder(domain_features)
            self.domain_encoder = DomainEncodingLayer(embedding_size, domain_features_size)
        else:
            # self.domain_encoder = DomainEncodingLayer(embedding_size, domain_features_size)
            self.domain_encoder = None
        self.embedding_mixer = EmbeddingMixer(embedding_size, mixing_strategy)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(embedding_size=embedding_size,
                                                                  hidden_size=hidden_size, num_heads=num_heads,
                                                                  expand_size=expand_size,
                                                                  attention=attention, act=act, bias=bias,
                                                                  attn_drop=drop_out, ffn_drop=drop_out, rpe=rpe) for _
                                                 in range(num_layers)])
        self.classifier = nn.Linear(hidden_size, 1)
        self.head = nn.Linear(hidden_size, output_size)

        self.subset_improvement = True if subset_threshold > 0 else False
        self.subset_threshold = subset_threshold
        self.ape_dim = ape_dim
        self.tau = tau
        self.no_gumbel = no_gumbel

        self.task = task

    # def _get_mask_indices(self, x: Tensor):
    #     """
    #     x has size (batch_size, seq_len, embedding_size)
    #     we want a mask of size (batch_size, seq_len) representing the items need to be masked (ie the variables not yet assigned)
    #     in the tensor, they are represented by a embedding consisting only of zeros
    #     """
    #     mask = torch.sum(x, dim=-1) == 0  # check if none of the elements is 1 (i.e., sum is 0)
    #     return mask

    def _sample_subset(self, var_inds):
        """
        var_inds is a boolean tensor with size (batch_size, seq_len)
        We want to randomly turn "off" some of the variables to be updated
        ie, among the True indices, sample a subset to update to False randomly based on gausian noise
        return the updated var_inds
        """

        # Generate Uniform noise with the same shape as var_inds
        noise = torch.rand(var_inds.shape, device=var_inds.device)
        mask = (noise > self.subset_threshold)  # Noise greater than threshold will remain "True" in mask

        # Update the var_inds by applying the mask
        updated_var_inds = var_inds & mask

        return updated_var_inds

    def _get_pos_embedding(self, x):
        """
        get the absolute positional embedding. Currently hard-coded for the implemented tasks
        (dim 1 for graph coloring and max cut, dim 2 for sudoku, dim 3 for nurse rostering).
        """

        # NOT HET-DOM FRIENDLY at all!
        # 1st draft maybe just don't support more than 1D pos-encoding, but even that has to be checked.
        # then think of how to implement once we get there

        batch_size = x.size(0)

        if self.ape_dim == 1:
            seq_len = x.size(1)
            position_ids = torch.arange(seq_len, device=x.device)
            position_ids = position_ids.repeat(batch_size, 1)
            pos = self.positional_encoding(position_ids)

        elif self.ape_dim == 2:
            # currently hard coded for sudoku
            #TODO: might be worth adding an extra mechanism eventually,
            # to permit 2D ape AND 3D ape, where dims are specified and not assumed to be square(/cube)
            _, seq_len, dim = x.size()
            seq_width = math.floor(math.sqrt(seq_len))
            if seq_width**2 != seq_len:
                raise Exception("2-dimensional APE not applicable to sequence, which is not a perfect square.")

            position_ids_x = torch.arange(seq_width, device=x.device).repeat(seq_width)
            position_ids_y = torch.arange(seq_width, device=x.device).repeat_interleave(seq_width)

            position_ids_x = position_ids_x.repeat(batch_size, 1)
            position_ids_y = position_ids_y.repeat(batch_size, 1)

            position_embeds_x = self.positional_encoding(position_ids_x)
            position_embeds_y = self.positional_encoding(position_ids_y)

            pos = torch.cat((position_embeds_x, position_embeds_y), dim=-1)

        elif self.ape_dim == 3:
            # TODO: currently hard coded for nurse rostering
            batch_size, var_count, num_nurses = x.size()
            shifts_per_day, nurses_per_shift = 3, 3
            num_days = var_count // (shifts_per_day * nurses_per_shift)

            position_ids_x = torch.arange(num_days, device=x.device).repeat(shifts_per_day * nurses_per_shift)
            position_ids_y = torch.arange(shifts_per_day, device=x.device).repeat_interleave(num_days).repeat(
                nurses_per_shift)
            position_ids_z = torch.arange(nurses_per_shift, device=x.device).repeat_interleave(
                num_days * shifts_per_day)

            position_ids_x = position_ids_x.repeat(batch_size, 1)
            position_ids_y = position_ids_y.repeat(batch_size, 1)
            position_ids_z = position_ids_z.repeat(batch_size, 1)

            position_embeds_x = self.positional_encoding(position_ids_x)
            position_embeds_y = self.positional_encoding(position_ids_y)
            position_embeds_z = self.positional_encoding(position_ids_z)

            pos = torch.cat((position_embeds_x, position_embeds_y, position_embeds_z), dim=-1)

        elif self.ape_dim == 0:
            pos = None

        return pos


    def forward(self, x: Tensor, binary_constraint_graph=None, variable_ind=None, log_attn=False, padding_mask=None, domain_mask=None, domain_features=None):
        """
        x has size (batch_size, embedding_size, seq_len)
        variable_ind is a boolean tensor with size (batch_size, seq_len)
          indicating which indices in seq_len are variables allowed to be updated
          for example, it will be False for the given numbers in a sudoku board.
        """

        # TODO: hetdom whole model forward pipeline not checked, but probably some changes (mb not for idea #1, but def. idea #2)

        batch_size, seq_len, embedding_size = x.size()
        input_raw = x.clone()

        if variable_ind is None:
            variable_ind = torch.ones((batch_size, seq_len), dtype=torch.bool, device=x.device)  # var ind is of size (bs, var_seq_len)
        if domain_mask is None:
            domain_mask = torch.zeros((batch_size, seq_len, embedding_size), dtype=torch.float, device=x.device)

        x = self.embedding_layer(x)
        if constants.SEP_TOKENS:  # separators (kind > 0, last domain feature) get their own embedding instead of their value's
            sep_kind = domain_features[..., -1].long()
            x = torch.where((sep_kind > 0).unsqueeze(-1), self.sep_embeddings[(sep_kind - 1).clamp(min=0)], x)
        pos = self._get_pos_embedding(x)
        if self.domain_encoding == "basic":
            domain_embed = self.domain_encoder(domain_features)
        else:
            domain_embed = None
        if self.subset_improvement:
            variable_ind = self._sample_subset(variable_ind)
        x = self.embedding_mixer(x, self.mask_embedding, pos, variable_ind, domain_embed)

        rpe = ~binary_constraint_graph.bool()

        attn_logs = []
        for block in self.transformer_blocks:
            if log_attn:
                x, attn = block(x, rpe, log_attn=True, padding_mask=padding_mask)
                attn_logs.append(attn)
            else:
                x = block(x, rpe, padding_mask=padding_mask)

        # todo: confirm hetdom #1 and #2 that right place to mask?
        out_logits = self.head(x)
        out_logits = out_logits + domain_mask

        if self.no_gumbel:
            scaled_logits = out_logits / self.tau
            predictions = F.softmax(scaled_logits, dim=-1)
        else:
            predictions = F.gumbel_softmax(out_logits, tau=self.tau, hard=False, dim=-1)

        variable_ind_expanded = variable_ind.unsqueeze(-1).expand_as(input_raw)
        final_pred_onehot = torch.where(variable_ind_expanded == 1, predictions, input_raw)

        if log_attn:
            return final_pred_onehot, out_logits, attn_logs
        else:
            return final_pred_onehot, out_logits

        # one_hot_vals = torch.nn.functional.one_hot(values, num_classes=(ub-lb+1))

        # # x_in = torch.tensor()
        # x, y, constraint_graphs, is_input = sudoku_task.process_inputs(x_in.to(torch.float), y_in.to(torch.float))
        # x, y, constraint_graphs, is_input = x.to(device), y.to(device), constraint_graphs.to(device), is_input.to(
        #     device)

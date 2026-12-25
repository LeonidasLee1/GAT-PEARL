import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha, inplace=False)

    def forward(self, h, adj):
        B, N, _ = h.size()
        Wh = torch.matmul(h, self.W)

        e = self._prepare_attentional_mechanism_input(Wh, adj)
        attention = F.softmax(e, dim=-1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.bmm(attention, Wh)

        if self.concat:
            return F.elu(h_prime, inplace=False)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh, adj):
        B, N, F = Wh.size()
        Wh1 = torch.matmul(Wh, self.a[:F, :])
        Wh2 = torch.matmul(Wh, self.a[F:, :])

        e = Wh1 + Wh2.transpose(1, 2)
        e = e * adj
        return self.leakyrelu(e)


class GAT(nn.Module):
    def __init__(self, in_feature, hidden_feature, out_feature, dropout, alpha, attention_layers):
        super(GAT, self).__init__()
        self.dropout = dropout

        self.attentions = nn.ModuleList([
            GraphAttentionLayer(in_feature, hidden_feature, dropout=dropout, alpha=alpha, concat=True)
            for _ in range(attention_layers)
        ])
        self.out_att = GraphAttentionLayer(hidden_feature * attention_layers, out_feature, dropout=dropout, alpha=alpha, concat=False)

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=-1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_att(x, adj), inplace=False)
        return x




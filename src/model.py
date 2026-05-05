import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class TemporalAttn(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, gru_outputs):
        # gru_outputs: (B, 21, 128)
        scores = self.attn(gru_outputs).squeeze(-1)   # (B, 21)
        weights = F.softmax(scores, dim=1).unsqueeze(1)  # (B, 1, 21)
        context = torch.bmm(weights, gru_outputs).squeeze(1)  # (B, 128)
        return context

class TransformerTrajDecoder(nn.Module):
    """
    60 learned queries attend over the fused context via cross-attention.
    Outputs delta trajectory; cumsum is applied in DrivingPlanner.forward.
    """
    def __init__(self, hidden_dim=512, d_model=256, nhead=4, num_layers=3,
                 output_steps=60, output_dim=3, dropout=0.1):
        super().__init__()
        self.output_steps = output_steps
        self.query_embed  = nn.Embedding(output_steps, d_model)
        self.memory_proj  = nn.Linear(hidden_dim, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
        )
        self.transformer  = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_head  = nn.Linear(d_model, output_dim)

    def forward(self, hidden):
        B = hidden.size(0)
        memory  = self.memory_proj(hidden).unsqueeze(1)              # (B, 1, d_model)
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)  # (B, 60, d_model)
        out     = self.transformer(queries, memory)                  # (B, 60, d_model)
        return self.output_head(out)                                 # (B, 60, output_dim)


class DrivingPlanner(nn.Module):
    """
    ResNet-34 (image) + Command Embedding + History GRU → Fusion MLP → Decoder → Trajectory (60, 3)
    decoder_type: 'mlp' (direct MLP) | 'transformer' (cross-attention over learned queries)
    """
    def __init__(
        self,
        num_commands=3,
        command_embed_dim=64,
        history_input_dim=4,
        history_hidden=128,
        fusion_dim=512,
        gru_hidden=512,
        output_steps=60,
        output_dim=3,
        decoder_type='mlp',
    ):
        super().__init__()
        self.output_steps = output_steps
        self.output_dim   = output_dim
        self.decoder_type = decoder_type

        # ── 1. Image encoder : ResNet-34 pretrained ──────────────────
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.image_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.image_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # ── 2. Driving command embedding ──────────────────────────────
        self.command_embed = nn.Embedding(num_commands, command_embed_dim)

        # ── 3. History encoder : GRU ──────────────────────────────────
        self.history_gru = nn.GRU(
            input_size=history_input_dim,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
        )

        # ── 4. Fusion MLP ─────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(256 + command_embed_dim + 256, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, gru_hidden),
            nn.ReLU(),
        )

        # ── 5. Temporal Attention ─────────────────────────────────────
        self.history_attn = TemporalAttn(256)

        # ── 6. Trajectory decoder ─────────────────────────────────────
        if decoder_type == 'transformer':
            self.decoder = TransformerTrajDecoder(
                hidden_dim=gru_hidden, d_model=256, nhead=4,
                num_layers=3, output_steps=output_steps, output_dim=output_dim,
            )
        else:  # 'mlp'
            self.decoder = nn.Sequential(
                nn.Linear(gru_hidden, gru_hidden),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(gru_hidden, output_steps * output_dim),
            )

    def forward(self, image, command, history):
        B = image.size(0)

        feat     = self.image_encoder(image)
        feat     = self.image_pool(feat).flatten(1)
        img_feat = self.image_proj(feat)                             # (B, 256)

        cmd_feat = self.command_embed(command)                       # (B, 64)

        gru_out, _ = self.history_gru(history)
        hist_feat  = self.history_attn(gru_out)                     # (B, 256)

        combined = torch.cat([img_feat, cmd_feat, hist_feat], dim=1)
        hidden   = self.fusion(combined)                             # (B, 512)

        start = history[:, -1, :self.output_dim].unsqueeze(1)       # (B, 1, 3)
        if self.decoder_type == 'transformer':
            deltas = self.decoder(hidden)                            # (B, 60, 3)
        else:
            deltas = self.decoder(hidden).view(B, self.output_steps, self.output_dim)
        return start + torch.cumsum(deltas, dim=1)                   # (B, 60, 3)

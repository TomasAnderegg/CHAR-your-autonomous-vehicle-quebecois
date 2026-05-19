import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class TemporalAttn(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, gru_outputs):
        scores  = self.attn(gru_outputs).squeeze(-1)
        weights = F.softmax(scores, dim=1).unsqueeze(1)
        return torch.bmm(weights, gru_outputs).squeeze(1)


class GRUTrajDecoder(nn.Module):
    def __init__(self, context_dim, hidden_dim, output_dim, output_steps, dropout=0.3):
        super().__init__()
        self.output_steps = output_steps
        self.output_dim   = output_dim
        self.hidden_proj  = nn.Linear(context_dim, hidden_dim)
        self.gru          = nn.GRU(output_dim, hidden_dim, batch_first=True)
        self.output_head  = nn.Linear(hidden_dim, output_dim)
        self.drop         = nn.Dropout(dropout)

    def forward(self, context):
        B   = context.size(0)
        h   = self.hidden_proj(context).unsqueeze(0)
        inp = torch.zeros(B, 1, self.output_dim, device=context.device)
        deltas = []
        for _ in range(self.output_steps):
            out, h = self.gru(inp, h)
            delta  = self.output_head(self.drop(out))
            deltas.append(delta)
            inp = delta
        return torch.cat(deltas, dim=1)


class DrivingPlannerV3(nn.Module):
    """
    V3: EfficientNet-B0 + Command Embedding + Bidirectional GRU + TemporalAttn
    → Fusion MLP → MLP/GRU Decoder → Trajectory (60, output_dim)

    Identical to V2 but without auxiliary decoders (no depth/semantic labels
    available in Milestone 3 real-world data).
    num_commands=3 to allow direct weight loading from V2 checkpoint.
    """
    def __init__(
        self,
        num_commands=3,
        command_embed_dim=64,
        history_input_dim=6,
        fusion_dim=512,
        gru_hidden=512,
        output_steps=60,
        output_dim=3,
        decoder_type='mlp',
        dropout=0.3,
    ):
        super().__init__()
        self.output_steps = output_steps
        self.output_dim   = output_dim
        self.decoder_type = decoder_type
        IMG_FEAT = 256

        # ── 1. EfficientNet-B0 backbone ──────────────────────────────────
        efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.image_backbone = nn.Sequential(*list(efficientnet.children())[:-2])
        self.image_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.image_proj = nn.Sequential(
            nn.Linear(1280, IMG_FEAT),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ── 2. Driving command embedding ─────────────────────────────────
        self.command_embed = nn.Embedding(num_commands, command_embed_dim)

        # ── 3. History GRU (bidirectional) + temporal attention ──────────
        self.history_gru = nn.GRU(
            input_size=history_input_dim,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.history_attn = TemporalAttn(512)

        # ── 4. Fusion MLP: 256 + 64 + 512 = 832 → gru_hidden ────────────
        self.fusion = nn.Sequential(
            nn.Linear(IMG_FEAT + command_embed_dim + 512, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, gru_hidden),
            nn.ReLU(),
        )

        # ── 5. Trajectory decoder ────────────────────────────────────────
        if decoder_type == 'gru':
            self.decoder = GRUTrajDecoder(
                context_dim=gru_hidden, hidden_dim=gru_hidden,
                output_dim=output_dim, output_steps=output_steps,
                dropout=dropout,
            )
        else:
            self.decoder = nn.Sequential(
                nn.Linear(gru_hidden, gru_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(gru_hidden, output_steps * output_dim),
            )

    def forward(self, image, command, history):
        B = image.size(0)

        feat_map = self.image_backbone(image)
        feat     = self.image_pool(feat_map).flatten(1)
        img_feat = self.image_proj(feat)

        cmd_feat = self.command_embed(command)

        gru_out, _ = self.history_gru(history)
        hist_feat  = self.history_attn(gru_out)

        combined = torch.cat([img_feat, cmd_feat, hist_feat], dim=1)
        hidden   = self.fusion(combined)

        start = history[:, -1, :self.output_dim].unsqueeze(1)
        if self.decoder_type == 'gru':
            deltas = self.decoder(hidden)
        else:
            deltas = self.decoder(hidden).view(B, self.output_steps, self.output_dim)
        return start + torch.cumsum(deltas, dim=1)

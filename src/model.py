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

class GRUTrajDecoder(nn.Module):
    """Autoregressive GRU decoder — each step uses the previous delta as input."""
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
        h   = self.hidden_proj(context).unsqueeze(0)                 # (1, B, hidden)
        inp = torch.zeros(B, 1, self.output_dim, device=context.device)
        deltas = []
        for _ in range(self.output_steps):
            out, h = self.gru(inp, h)                                # (B, 1, hidden)
            delta  = self.output_head(self.drop(out))                # (B, 1, output_dim)
            deltas.append(delta)
            inp = delta
        return torch.cat(deltas, dim=1)                              # (B, 60, output_dim)


class DrivingPlanner(nn.Module):
    """
    ResNet-34 (image) + Command Embedding + History GRU → Fusion MLP → MLP Decoder → Trajectory (60, 3)
    use_depth_aux: adds a depth reconstruction head branched from the CNN feature map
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
        use_depth_aux=False,
        decoder_type='mlp',
        dropout=0.3,
    ):
        super().__init__()
        self.output_steps    = output_steps
        self.output_dim      = output_dim
        self.use_depth_aux   = use_depth_aux
        self.decoder_type    = decoder_type

        # ── 1. Image encoder : ResNet-34 pretrained ──────────────────
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.image_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.image_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ── 2. Depth auxiliary decoder (optional) ────────────────────
        if use_depth_aux:
            self.depth_decoder = nn.Sequential(
                nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose2d(128,  64, kernel_size=4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose2d(64,   32, kernel_size=4, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 1, kernel_size=3, padding=1),
                nn.Sigmoid(),
                nn.Upsample(size=(200, 300), mode='bilinear', align_corners=False),
            )

        # ── 3. Driving command embedding ──────────────────────────────
        self.command_embed = nn.Embedding(num_commands, command_embed_dim)

        # ── 4. History encoder : GRU ──────────────────────────────────
        self.history_gru = nn.GRU(
            input_size=history_input_dim,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        # ── 5. Fusion MLP : 256(img) + 64(cmd) + 256(hist) = 576 ─────
        self.fusion = nn.Sequential(
            nn.Linear(256 + command_embed_dim + 256, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, gru_hidden),
            nn.ReLU(),
        )

        # ── 5. Trajectory decoder : MLP or GRU ───────────────────────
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

        # --6. Temporal Attention---------------------------------------
        self.history_attn = TemporalAttn(256)#history_hidden)

    def forward(self, image, command, history):
        B = image.size(0)

        # Image
        feat_map = self.image_encoder(image)           # (B, 512, h, w)
        feat     = self.image_pool(feat_map).flatten(1) # (B, 512)
        img_feat = self.image_proj(feat)               # (B, 256)

        # Command
        cmd_feat = self.command_embed(command)    # (B, 64)

        # History
        gru_out, _ = self.history_gru(history)   # (B, 21, 128)
        hist_feat = self.history_attn(gru_out)   # (B, 128)

        # Fusion
        combined = torch.cat([img_feat, cmd_feat, hist_feat], dim=1)  # (B, 448)
        hidden = self.fusion(combined)            # (B, 512)

        start = history[:, -1, :self.output_dim].unsqueeze(1)
        if self.decoder_type == 'gru':
            deltas = self.decoder(hidden)                               # (B, 60, 3)
        else:
            deltas = self.decoder(hidden).view(B, self.output_steps, self.output_dim)
        traj = start + torch.cumsum(deltas, dim=1)                      # (B, 60, 3)

        depth_pred = None
        if self.use_depth_aux:
            depth_pred = self.depth_decoder(feat_map)                   # (B, 1, 200, 300)
        return traj, depth_pred

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiScalePointEncoder(nn.Module):
    def __init__(self, feature_dim=128, neighbors=(8, 16, 32)):
        super().__init__()
        self.neighbors = neighbors
        base_dim, remainder = divmod(feature_dim, len(neighbors))
        self.branch_dims = tuple(
            base_dim + (index < remainder)
            for index in range(len(neighbors))
        )
        self.local_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3, branch_dim, 1),
                nn.GroupNorm(1, branch_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_dim, branch_dim, 1),
                nn.GroupNorm(1, branch_dim),
                nn.ReLU(inplace=True),
            )
            for branch_dim in self.branch_dims
        ])
        self.fuse = nn.Sequential(
            nn.Conv1d(feature_dim * 2, feature_dim, 1),
            nn.GroupNorm(1, feature_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(feature_dim, feature_dim, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, points):
        xyz = points.transpose(1, 2).contiguous()
        distances = torch.cdist(xyz, xyz)
        local_features = []
        candidate_neighbors = None

        for neighbor_count, local_mlp in zip(self.neighbors, self.local_mlps):
            count = min(neighbor_count + 1, xyz.shape[1])
            indices = distances.topk(count, dim=-1, largest=False).indices[:, :, 1:]
            batch_indices = torch.arange(xyz.shape[0], device=xyz.device).view(-1, 1, 1)
            neighbor_xyz = xyz[batch_indices, indices]
            relative_xyz = neighbor_xyz - xyz.unsqueeze(2)
            encoded = local_mlp(relative_xyz.permute(0, 3, 1, 2).contiguous())
            local_features.append(encoded.max(dim=-1).values)
            if neighbor_count == self.neighbors[-1]:
                candidate_neighbors = (relative_xyz, encoded)

        local = torch.cat(local_features, dim=1)
        global_feature = local.max(dim=-1, keepdim=True).values.expand_as(local)
        return self.fuse(torch.cat([local, global_feature], dim=1)), candidate_neighbors


class FuzzyMatchPU(nn.Module):
    def __init__(self, up_rate=4, feature_dim=128, candidate_count=8,
                 local_contrastive_weight=0.02, global_contrastive_weight=0.02,
                 contrastive_temperature=0.1, contrastive_gt_points=512,
                 local_positive_radius=0.05, match_diversity_weight=0.01,
                 child_repulsion_weight=0.01,
                 temperature_calibration_weight=0.01,
                 global_negative_similarity=0.98):
        super().__init__()
        self.up_rate = up_rate
        self.feature_dim = feature_dim
        self.candidate_count = candidate_count
        self.local_contrastive_weight = local_contrastive_weight
        self.global_contrastive_weight = global_contrastive_weight
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_gt_points = contrastive_gt_points
        self.local_positive_radius = local_positive_radius
        self.match_diversity_weight = match_diversity_weight
        self.child_repulsion_weight = child_repulsion_weight
        self.temperature_calibration_weight = temperature_calibration_weight
        self.global_negative_similarity = global_negative_similarity
        self.encoder = MultiScalePointEncoder(feature_dim=feature_dim)

        self.candidate_offset = nn.Conv1d(feature_dim, candidate_count * 3, 1)
        self.candidate_mlp = nn.Sequential(
            nn.Conv2d(self.encoder.branch_dims[-1] + 3, feature_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim, feature_dim, 1),
            nn.ReLU(inplace=True),
        )
        self.child_embedding = nn.Parameter(torch.randn(1, feature_dim, 1, up_rate) * 0.02)
        self.child_seed = nn.Parameter(self._seed_grid(up_rate).view(1, 3, 1, up_rate))
        self.child_query = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim, feature_dim, 1),
        )
        self.temperature = nn.Conv2d(feature_dim, 1, 1)
        self.match_gate = nn.Parameter(torch.tensor(-2.0))
        self.initial_offset = nn.Sequential(
            nn.Conv2d(feature_dim * 2 + 6, feature_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim, feature_dim // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 2, 3, 1),
        )
        self.local_refinement = self._refinement(feature_dim)
        self.context_refinement = self._refinement(feature_dim)
        for refinement in (self.local_refinement, self.context_refinement):
            nn.init.zeros_(refinement[-1].weight)
            nn.init.zeros_(refinement[-1].bias)
        self.last_membership = None
        self.last_temperature = None
        self.last_gate = None
        self.last_coarse_points = None
        self.last_stage_one_points = None
        self.last_local_contrastive = None
        self.last_global_contrastive = None
        self.last_match_diversity = None
        self.last_child_repulsion = None
        self.last_temperature_calibration = None

    @staticmethod
    def _seed_grid(count):
        angles = torch.arange(count, dtype=torch.float32) * (2.0 * math.pi / count)
        return torch.stack([
            0.04 * torch.cos(angles),
            0.04 * torch.sin(angles),
            torch.zeros_like(angles),
        ], dim=0)

    @staticmethod
    def _refinement(feature_dim):
        return nn.Sequential(
            nn.Conv2d(feature_dim * 2 + 6, feature_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim, feature_dim // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 2, 3, 1),
        )

    def _contrastive_losses(self, child_features, predicted_points, gt_points, gt_features):
        batch_size, feature_dim, point_count, child_count = child_features.shape
        predicted_points = predicted_points.detach().transpose(1, 2).contiguous()
        gt_xyz = gt_points.transpose(1, 2).contiguous()
        distances = torch.cdist(predicted_points, gt_xyz)
        positive_indices = distances.topk(
            min(3, gt_xyz.shape[1]), dim=-1, largest=False
        ).indices
        positive_mask = distances <= self.local_positive_radius
        positive_mask.scatter_(-1, positive_indices, True)

        child_features = F.normalize(
            child_features.reshape(batch_size, feature_dim, point_count * child_count)
                .transpose(1, 2), dim=-1
        )
        all_gt_features = F.normalize(gt_features.transpose(1, 2), dim=-1)
        local_logits = torch.einsum('bpd,bmd->bpm', child_features, all_gt_features)
        local_logits = local_logits / self.contrastive_temperature
        positive_logits = local_logits.masked_fill(~positive_mask, float('-inf'))
        local_loss = (
            torch.logsumexp(local_logits, dim=-1)
            - torch.logsumexp(positive_logits, dim=-1)
        ).mean()

        predicted_global = F.normalize(child_features.mean(dim=1), dim=-1)
        target_global = F.normalize(gt_features.mean(dim=-1), dim=-1)
        if batch_size > 1:
            global_logits = predicted_global @ target_global.transpose(0, 1)
            global_logits = global_logits / self.contrastive_temperature
            labels = torch.arange(batch_size, device=gt_points.device)
            similarity = target_global.detach() @ target_global.detach().transpose(0, 1)
            allowed_negatives = similarity < self.global_negative_similarity
            allowed_negatives.fill_diagonal_(True)
            row_has_negative = allowed_negatives.sum(dim=1) > 1
            col_has_negative = allowed_negatives.sum(dim=0) > 1
            logits_forward = global_logits.masked_fill(~allowed_negatives, float('-inf'))
            logits_reverse = global_logits.transpose(0, 1).masked_fill(
                ~allowed_negatives.transpose(0, 1), float('-inf')
            )
            forward_loss = F.cross_entropy(
                logits_forward[row_has_negative], labels[row_has_negative]
            ) if row_has_negative.any() else local_loss.new_zeros(())
            reverse_loss = F.cross_entropy(
                logits_reverse[col_has_negative], labels[col_has_negative]
            ) if col_has_negative.any() else local_loss.new_zeros(())
            global_loss = 0.5 * (forward_loss + reverse_loss)
        else:
            global_loss = local_loss.new_zeros(())

        self.last_local_contrastive = local_loss.detach()
        self.last_global_contrastive = global_loss.detach()
        return (
            self.local_contrastive_weight * local_loss
            + self.global_contrastive_weight * global_loss
        )

    def forward(self, points, gt_points=None):
        batch_size, _, point_count = points.shape
        gt_sample = None
        if gt_points is not None:
            gt_count = min(gt_points.shape[-1], self.contrastive_gt_points)
            sample_scores = torch.rand(
                batch_size, gt_points.shape[-1], device=gt_points.device
            )
            sample_indices = sample_scores.topk(gt_count, dim=-1).indices
            gt_sample = torch.gather(
                gt_points, 2, sample_indices.unsqueeze(1).expand(-1, 3, -1)
            )
        point_features, (neighbor_offsets, neighbor_features) = self.encoder(points)
        if gt_sample is not None:
            gt_features, _ = self.encoder(gt_sample)
        neighbor_count = min(self.candidate_count, neighbor_offsets.shape[2])
        local_spacing = neighbor_offsets[:, :, 0].norm(dim=-1)
        candidate_offsets = neighbor_offsets[:, :, :neighbor_count]
        candidate_features = neighbor_features[:, :, :, :neighbor_count]

        learned_offsets = self.candidate_offset(point_features).view(
            batch_size, 3, self.candidate_count, point_count
        ).permute(0, 1, 3, 2)
        learned_offsets = torch.tanh(learned_offsets) * 0.05
        candidate_offsets = candidate_offsets.permute(0, 3, 1, 2)
        candidate_offsets = candidate_offsets[:, :, :, :neighbor_count]
        candidate_offsets = candidate_offsets + learned_offsets[:, :, :, :neighbor_count]
        candidate_features = candidate_features[:, :, :, :neighbor_count]
        candidate_features = self.candidate_mlp(torch.cat([
            candidate_features,
            candidate_offsets,
        ], dim=1))

        child_features = point_features.unsqueeze(-1) + self.child_embedding
        child_features = self.child_query(torch.cat([
            child_features,
            self.child_embedding.expand(batch_size, -1, point_count, -1),
        ], dim=1))
        query_features = F.normalize(child_features, dim=1)
        candidate_features = F.normalize(candidate_features, dim=1)
        feature_cost = 1.0 - torch.einsum('bdnr,bdnk->bnrk', query_features, candidate_features)

        child_positions = self.child_seed.expand(batch_size, -1, point_count, -1)
        candidate_positions = candidate_offsets
        geometry_delta = child_positions.unsqueeze(-1) - candidate_positions.unsqueeze(-2)
        geometry_cost = geometry_delta.square().sum(dim=1) / (0.15 ** 2)
        energy = geometry_cost + feature_cost
        temperature = 0.05 + 0.45 * torch.sigmoid(self.temperature(child_features))
        temperature = temperature.permute(0, 2, 3, 1)
        log_membership = F.log_softmax(-energy / temperature, dim=-1)
        membership = log_membership.exp()
        self.last_membership = membership.detach()
        self.last_temperature = temperature.detach()
        self.last_gate = torch.sigmoid(self.match_gate).detach()

        child_overlap = torch.matmul(membership, membership.transpose(-1, -2))
        off_diagonal = 1.0 - torch.eye(
            self.up_rate, device=points.device, dtype=points.dtype
        )
        match_diversity = (
            child_overlap * off_diagonal.view(1, 1, self.up_rate, self.up_rate)
        ).sum() / max(batch_size * point_count * self.up_rate * (self.up_rate - 1), 1)
        self.last_match_diversity = match_diversity.detach()

        best_two_costs = energy.topk(2, dim=-1, largest=False).values
        ambiguity = torch.sigmoid(1.0 - (best_two_costs[..., 1] - best_two_costs[..., 0]))
        target_temperature = 0.05 + 0.45 * ambiguity.detach()
        temperature_values = temperature.squeeze(-1)
        temperature_calibration = F.smooth_l1_loss(
            temperature_values, target_temperature
        )
        self.last_temperature_calibration = temperature_calibration.detach()

        weighted_features = torch.einsum('bnrk,bdnk->bdnr', membership, candidate_features)
        hard_membership = F.one_hot(
            membership.argmax(dim=-1), num_classes=neighbor_count
        ).to(dtype=membership.dtype)
        straight_through_membership = hard_membership - membership.detach() + membership
        weighted_offsets = torch.einsum(
            'bnrk,bcnk->bcnr', straight_through_membership, candidate_positions
        )
        gate = torch.sigmoid(self.match_gate)
        child_features = child_features + gate * weighted_features
        initial_input = torch.cat([
            child_features,
            weighted_features,
            child_positions,
            weighted_offsets,
        ], dim=1)
        base_points = points.unsqueeze(-1) + child_positions
        coarse_points = base_points + torch.tanh(self.initial_offset(initial_input)) * 0.15

        parent_context = point_features.unsqueeze(-1).expand(-1, -1, -1, self.up_rate)
        local_input = torch.cat([
            child_features, weighted_features, weighted_offsets,
            coarse_points - points.unsqueeze(-1),
        ], dim=1)
        stage_one = coarse_points + torch.tanh(self.local_refinement(local_input)) * 0.1

        context_input = torch.cat([
            child_features, parent_context, weighted_offsets,
            stage_one - points.unsqueeze(-1),
        ], dim=1)
        refined = stage_one + torch.tanh(self.context_refinement(context_input)) * 0.1
        self.last_coarse_points = coarse_points.detach()
        self.last_stage_one_points = stage_one.detach()
        refined_points = refined.reshape(batch_size, 3, point_count * self.up_rate)
        child_xyz = refined.permute(0, 2, 3, 1)
        sibling_distances = torch.cdist(child_xyz, child_xyz)
        sibling_pairs = torch.triu(
            torch.ones(self.up_rate, self.up_rate, device=points.device, dtype=torch.bool),
            diagonal=1,
        )
        min_sibling_distance = local_spacing.unsqueeze(-1).unsqueeze(-1) * 0.25
        child_repulsion = F.relu(min_sibling_distance - sibling_distances)
        child_repulsion = child_repulsion[..., sibling_pairs].mean()
        self.last_child_repulsion = child_repulsion.detach()

        if gt_points is None:
            self.last_local_contrastive = None
            self.last_global_contrastive = None
            self.last_match_diversity = None
            self.last_temperature_calibration = None
            return refined_points, None

        contrastive_loss = self._contrastive_losses(
            child_features, refined_points, gt_sample, gt_features
        )
        auxiliary_loss = contrastive_loss
        auxiliary_loss = auxiliary_loss + self.match_diversity_weight * match_diversity
        auxiliary_loss = auxiliary_loss + self.child_repulsion_weight * child_repulsion
        auxiliary_loss = auxiliary_loss + self.temperature_calibration_weight * temperature_calibration
        return refined_points, auxiliary_loss

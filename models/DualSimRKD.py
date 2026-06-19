import torch
import torch.nn.functional as F

class DualSimRKD:
    def __init__(self, key_samples=None, features_pred=None, key_class_index=None):
        self.key_samples = key_samples
        self.features_pred = features_pred
        self.key_class_index = key_class_index

    def update_parameters(self, key_samples, features_pred):
        self.key_class_index = torch.cat(key_samples).cuda()
        self.features_pred = features_pred
        self.key_samples = key_samples

    def distance_rda(self, z_tilde, z):
        norm_tilde = z_tilde.norm(p=2, dim=1)  # [N]
        norm_z = z.norm(p=2, dim=1)  # [M]
        diff_all = (norm_tilde.unsqueeze(1) - norm_z.unsqueeze(0)).abs()  # [N, M]

        return diff_all

    def compute_distance_rda(self, features_teacher, outputs_all, features_student, samples_index, key_class_index, cur_core_idx, other_core_idx):
        with torch.no_grad():
            t_d = self.distance_rda(features_teacher[samples_index], features_teacher[key_class_index])
        s_d = self.distance_rda(features_student, outputs_all[key_class_index])

        cur_loss_list, other_loss_list = [], []
        for i, (cur_idx, other_idx) in enumerate(zip(cur_core_idx, other_core_idx)):
            with torch.no_grad():
                cur_t_d, other_t_d = t_d[:, cur_idx], t_d[:, other_idx]
                cur_t_d, other_t_d = cur_t_d / (cur_t_d.mean(dim=1).unsqueeze(1) + 1e-10), other_t_d / (other_t_d.mean(dim=1).unsqueeze(1) + 1e-10)

            cur_s_d, other_s_d = s_d[:, cur_idx], s_d[:, other_idx]
            cur_s_d, other_s_d = cur_s_d / (cur_s_d.mean(dim=1).unsqueeze(1) + 1e-10), other_s_d / (other_s_d.mean(dim=1).unsqueeze(1) + 1e-10)

            cur_loss = F.smooth_l1_loss(cur_s_d, cur_t_d, reduction='elementwise_mean')
            cur_loss_list.append(cur_loss)
        cur_loss = torch.stack(cur_loss_list).mean()

        return cur_loss

    def angle_rda(self, z_tilde, z):
        d = (z_tilde.unsqueeze(0) - z.unsqueeze(1))
        norm_d = F.normalize(d, p=2, dim=2)
        angle = torch.bmm(norm_d, norm_d.transpose(1, 2))

        return angle

    def compute_angle_rda(self, features_teacher, outputs_all, features_student, samples_index, key_class_index, cur_core_idx, other_core_idx):
        with torch.no_grad():
            t_d = self.angle_rda(features_teacher[samples_index], features_teacher[key_class_index])
        s_d = self.angle_rda(features_student, outputs_all[key_class_index])

        cur_loss_sum, cur_loss_num = 0, 0
        for i, (cur_idx, other_idx) in enumerate(zip(cur_core_idx, other_core_idx)):
            with torch.no_grad():
                cur_t_d, other_t_d = t_d[cur_idx, :, :], t_d[other_idx, :, :]
            cur_s_d, other_s_d = s_d[cur_idx, :, :], s_d[other_idx, :, :]

            cur_loss = F.smooth_l1_loss(cur_s_d, cur_t_d, reduction='elementwise_mean')
            cur_loss_sum += cur_loss * len(cur_idx)
            cur_loss_num += len(cur_idx)

        cur_loss = cur_loss_sum / cur_loss_num

        return cur_loss

    def compute_rda(self, features_teacher, outputs_all, features_student, samples_index):
        cur_core_idx = [
            torch.nonzero(torch.isin(self.key_class_index, self.key_samples[self.features_pred[i]]), as_tuple=True)[0]
            for i in samples_index
        ]
        other_core_idx = [
            torch.nonzero(~torch.isin(self.key_class_index, self.key_samples[self.features_pred[i]]), as_tuple=True)[0]
            for i in samples_index
        ]

        dist_cur_loss = self.compute_distance_rda(features_teacher, outputs_all, features_student, samples_index, self.key_class_index, cur_core_idx, other_core_idx)
        angle_cur_loss = self.compute_angle_rda(features_teacher, outputs_all, features_student, samples_index, self.key_class_index, cur_core_idx, other_core_idx)
        cur_loss = (dist_cur_loss + angle_cur_loss) / 2

        return cur_loss, 0

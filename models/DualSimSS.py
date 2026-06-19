import torch
from sklearn.mixture import GaussianMixture


class DualSimSS:
    def __init__(self, args):
        self.alpha = args.alpha
        self.beta = args.beta

        self.clas_use_index = []
        self.best_sim_scores = float('-inf')
        self.worse_off_sim_scores = float('inf')

    def row_normalize(self, x):
        x_min, _ = x.min(dim=1, keepdim=True)  # 每行最小值
        x_max, _ = x.max(dim=1, keepdim=True)  # 每行最大值

        denom = x_max - x_min
        denom = torch.where(denom == 0, torch.ones_like(denom), denom)  # 避免除以 0
        x_normalized = (x - x_min) / denom

        return x_normalized

    def cosine_similarities(self, pre_activations, class_i_index, class_j_index=None):
        vec = pre_activations[class_i_index, :]
        vec_norm = torch.norm(vec, p=2)

        if class_j_index is None:
            dot_products = torch.matmul(vec, pre_activations.T)
            all_norms = torch.norm(pre_activations, p=2, dim=1)
            cos_similarities = dot_products / (vec_norm * all_norms + 1e-10)
        else:
            other_vecs = pre_activations[class_j_index, :]
            dot_products = torch.matmul(vec, other_vecs.T)
            all_norms = torch.norm(other_vecs, p=2, dim=1)
            cos_similarities = dot_products / (vec_norm * all_norms + 1e-10)

        return cos_similarities

    def is_update_key_sample(self, pre_activations, num_classes):
        if len(self.clas_use_index) == 0:
            return True

        key_class_scores = torch.zeros((num_classes, num_classes)).cuda()
        noise_scores = torch.zeros((len(pre_activations), num_classes)).cuda()
        for i in range(num_classes):
            class_i_index = self.clas_use_index[i]

            pre_distances = self.cosine_similarities(pre_activations, class_i_index, class_j_index=None)
            for j in range(num_classes):
                class_j_index = self.clas_use_index[j]
                mean_class_j_distance = pre_distances[:, class_j_index].mean(dim=1)
                noise_scores[class_i_index, j] = mean_class_j_distance

            noise_scores[class_i_index, :] = self.row_normalize(noise_scores[class_i_index, :])
            key_class_scores[i, :] = noise_scores[class_i_index, :].mean(dim=0)

        sim_scores = torch.diag(key_class_scores).sum()
        off_diag_mask = ~torch.eye(key_class_scores.size(0), dtype=torch.bool, device=key_class_scores.device)
        off_diag_scores = key_class_scores[off_diag_mask].sum()

        if sim_scores > self.best_sim_scores and off_diag_scores < self.worse_off_sim_scores:
            self.best_sim_scores = sim_scores
            self.worse_off_sim_scores = off_diag_scores
            return True
        else:
            return False


    def init_key_sample(self, pre_activations, train_targets, num_classes):
        noise_scores = torch.zeros((len(pre_activations), num_classes)).cuda()
        key_class_scores = torch.zeros((num_classes, num_classes)).cuda()

        self.clas_use_index = [torch.nonzero(train_targets == i, as_tuple=True)[0] for i in range(num_classes)]
        copy_class_indices = [len(indices) for indices in self.clas_use_index]
        while True:
            key_samples_num = len(torch.cat(self.clas_use_index))
            for i in range(num_classes):
                class_i_index = self.clas_use_index[i]

                if len(class_i_index) <= int(copy_class_indices[i] * self.beta) or len(class_i_index) <= 2:
                    key_class_scores[i, :] = noise_scores[class_i_index, :].mean(dim=0)
                    continue

                step = max(int(len(class_i_index) * self.alpha), 1)
                pre_distances = self.cosine_similarities(pre_activations, class_i_index, class_j_index=None)

                for j in range(num_classes):
                    class_j_index = self.clas_use_index[j]
                    mean_class_j_distance = pre_distances[:, class_j_index].mean(dim=1)
                    noise_scores[class_i_index, j] = mean_class_j_distance

                noise_scores[class_i_index, :] = self.row_normalize(noise_scores[class_i_index, :])

                scores = noise_scores[class_i_index, i]
                indices_to_remove = torch.argsort(scores)[:step]
                mask = torch.ones(len(class_i_index), dtype=torch.bool, device=class_i_index.device).cuda()
                mask[indices_to_remove] = False
                self.clas_use_index[i] = class_i_index[mask]

                key_class_scores[i, :] = noise_scores[class_i_index, :].mean(dim=0)

            if len(torch.cat(self.clas_use_index)) == key_samples_num:
                break

    def attain_second_max(self, x):
        b, c = x.shape

        mask = torch.eye(c, dtype=torch.bool, device=x.device)  # [c, c]
        mask = mask.unsqueeze(0).expand(b, c, c)  # [b, c, c]

        x_expanded = x.unsqueeze(1).expand(b, c, c)  # [b, c, c]
        x_masked = x_expanded.masked_fill(mask, float('-inf'))

        second_max_values = x_masked.max(dim=2).values  # [b, c]

        return second_max_values

    def compute_doubble_similarity(self, args, pre_activations, train_targets):
        key_class_index = torch.cat(self.clas_use_index).cuda()
        noise_scores = torch.zeros((len(pre_activations), args.num_classes)).cuda()
        final_cos_noise_scores = torch.zeros(len(pre_activations)).cuda()

        for i in range(args.num_classes):
            class_i_index = torch.nonzero(train_targets == i, as_tuple=True)[0]

            pre_distances = self.cosine_similarities(pre_activations, class_i_index, class_j_index=key_class_index)
            for j in range(args.num_classes):
                key_class_j_index = self.clas_use_index[j]
                class_j_index = (key_class_index.unsqueeze(0) == key_class_j_index.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

                mean_class_j_distance = pre_distances[:, class_j_index].mean(dim=1)
                noise_scores[class_i_index, j] = mean_class_j_distance

            second_max_values = self.attain_second_max(noise_scores[class_i_index, :])
            noise_scores[class_i_index, :] = noise_scores[class_i_index, :] - second_max_values
            final_cos_noise_scores[class_i_index] = noise_scores[class_i_index, i]
            final_cos_noise_scores[class_i_index] = self.row_normalize(final_cos_noise_scores[class_i_index].reshape(1, -1)).reshape(-1)
            noise_scores[class_i_index, :] = self.row_normalize(noise_scores[class_i_index, :])

        featrues_pred = torch.argmax(noise_scores, dim=1)

        return final_cos_noise_scores, noise_scores, featrues_pred

    def gmm_divide(self, similarity):
        # fit a two-component GMM to the loss
        similarity = -similarity.detach().cpu().numpy().reshape(-1, 1)
        gmm = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)
        gmm.fit(similarity)
        prob = gmm.predict_proba(similarity)

        prob = prob[:, gmm.means_.argmin()]
        clean_mask = (prob > 0.5).astype(int)

        return torch.from_numpy(clean_mask).cuda()



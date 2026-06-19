import argparse
import os
import numpy as np

from models.CNN import CNN
from models.DualSimRKD import DualSimRKD
from models.DualSimSS import DualSimSS
from utils.data_utils import build_dataset

import torch
import torch.nn.functional as F
from utils.utils import set_seed, CustomMultiStepLR, create_dir, f1_scores


import warnings
warnings.filterwarnings("ignore")

def pretrain_model(args, trainloader, model_path, dualsimss):
    # Build model and Optimizer
    model = CNN(input_channel=args.input_channel, num_classes=args.num_classes, series_length=args.seq_len, features=args.features).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8)

    # Training
    model.train()
    best_loss = float('inf')
    if not os.path.exists(model_path + '/' + args.res_model_name):
        for epoch in range(args.reconstruct_epochs):

            total_loss = 0
            for i, (inputs, targets, index) in enumerate(trainloader):
                inputs = inputs.cuda()

                # Model-specific forward
                restruction_input, _ = model(inputs, task_type='restruction')
                mse_loss = F.mse_loss(restruction_input, inputs, reduction='mean')

                optimizer.zero_grad()
                mse_loss.backward()
                optimizer.step()

                total_loss = mse_loss.item() * inputs.shape[0]

            total_loss /= len(trainloader.dataset)
            print('epoch: %d, total_loss: %.4f' % (epoch, total_loss))

            if total_loss < best_loss:
                best_loss = total_loss
                torch.save(model.state_dict(), model_path + args.res_model_name)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8)
    model.load_state_dict(torch.load(model_path + args.res_model_name))
    model.train_freeze()

    features_all = torch.zeros((len(trainloader.dataset), args.features_num)).cuda()
    train_labels_all = torch.zeros(len(trainloader.dataset)).type(torch.LongTensor).cuda()
    correct, total, test_loss = 0, 0, 0
    for epoch in range(args.pretrain_epochs):
        for i, (inputs, targets, index) in enumerate(trainloader):
            inputs, targets = inputs.cuda(), targets.cuda()

            optimizer.zero_grad()
            logits, features = model(inputs, task_type='classification')
            ce_loss = F.cross_entropy(logits, targets, reduction='mean')
            ce_loss.backward()
            optimizer.step()

            test_loss += ce_loss.item() * targets.size(0)
            total += targets.size(0)
            _, predicted = torch.max(logits, 1)
            correct += predicted.eq(targets).cpu().sum().item()

            train_labels_all[index] = targets
            features_all[index] = features

        test_acc = 100. * correct / total
        test_loss /= total
        print('epoch: %d, total_loss: %.4f, train_acc: %.4f%%' % (epoch, test_loss, test_acc))

        if dualsimss.is_update_key_sample(features_all, args.num_classes):
            torch.save(model.state_dict(), model_path + args.cls_model_name)
            dualsimss.init_key_sample(features_all, train_labels_all, args.num_classes)

def warmup_train(args, stu_model, teacher_model, dataloader, optimizer, dualsimss=None):
    stu_model.train()
    teacher_model.train_freeze()

    train_loss = 0
    features_all = torch.zeros((len(dataloader.dataset), args.features_num)).cuda()
    train_labels_all = torch.zeros(len(dataloader.dataset)).type(torch.LongTensor).cuda()
    for i, (inputs, labels, index) in enumerate(dataloader):
        inputs, labels = inputs.cuda(), labels.cuda()

        optimizer.zero_grad()
        outputs, _ = stu_model(inputs, task_type='classification')
        loss = F.cross_entropy(outputs, labels, reduction='mean')
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

        with torch.no_grad():
            logits, features = teacher_model(inputs, task_type='classification')

        train_labels_all[index] = labels
        features_all[index] = features

    train_loss /= len(dataloader.dataset)
    if dualsimss.is_update_key_sample(features_all, args.num_classes):
        dualsimss.init_key_sample(features_all, train_labels_all, args.num_classes)

    return train_loss, dualsimss

def eval_train(args, eval_loader, stu_model, teacher_model):
    stu_model.eval()
    teacher_model.eval()

    outputs_all = torch.zeros((len(eval_loader.dataset), args.num_classes)).cuda()
    features_all = torch.zeros((len(eval_loader.dataset), args.features_num)).cuda()
    target_pred_all = torch.zeros((len(eval_loader.dataset))).type(torch.LongTensor).cuda()
    train_labels_all = torch.zeros(len(eval_loader.dataset)).type(torch.LongTensor).cuda()

    total_ce_loss = 0
    for batch_idx, (inputs, targets, index) in enumerate(eval_loader):
        inputs, targets = inputs.cuda(), targets.cuda()

        with torch.no_grad():
            outputs, _ = stu_model(inputs, task_type='classification')
            loss = F.cross_entropy(outputs, targets, reduction='none')

            train_labels_all[index] = targets
            outputs_all[index] = outputs
            total_ce_loss += loss.mean().item() * inputs.shape[0]

            logits, features = teacher_model(inputs, task_type='classification')

        train_labels_all[index] = targets

        features_all[index] = features
        target_pred = torch.argmax(logits, axis=1)
        target_pred_all[index] = target_pred

    return features_all, train_labels_all, outputs_all

def train(args, net, dataloader, optimizer, dualsimrkd, noise_scores, outputs_all, mask=None):
    net.train()

    train_loss = 0
    for i, (inputs, labels, index) in enumerate(dataloader):
        inputs, labels, index = inputs.cuda(), labels.cuda(), index.cuda()
        mask_tensor = mask[index].cuda()
        original_unselected_index = (1 - mask[index]).nonzero().reshape(-1)
        unselected_index = index[original_unselected_index]

        outputs, _ = net(inputs, task_type='classification')
        loss = F.cross_entropy(outputs, labels, reduction='none')
        loss = torch.mean(mask_tensor * loss)

        if len(unselected_index) == 0:
            cur_loss, other_loss = 0, 0
        else:
            cur_loss, other_loss = dualsimrkd.compute_rda(noise_scores, outputs_all, outputs[original_unselected_index], unselected_index)
        loss = loss + args.dualsimrkd_param * cur_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

    train_loss /= len(dataloader.dataset)

    return train_loss

def test(test_loader, model):
    model.eval()

    correct, total, test_loss = 0, 0, 0
    f1_macro, f1_weighted, f1_micro, test_num = 0, 0, 0, 0
    for batch_idx, (inputs, targets, index) in enumerate(test_loader):
        with torch.no_grad():
            test_num += 1
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs, _ = model(inputs, task_type='classification')

            _, predicted = torch.max(outputs, 1)
            loss = F.cross_entropy(outputs, targets)
            test_loss += loss.item()*targets.size(0)

            total += targets.size(0)
            correct += predicted.eq(targets).cpu().sum().item()

            f1_mac, f1_w, f1_mic = f1_scores(outputs, targets)
            f1_macro += f1_mac
            f1_weighted += f1_w
            f1_micro += f1_mic

    test_acc = 100.*correct/total
    test_loss /= total
    f1_macro, f1_weighted, f1_micro = f1_macro / test_num, f1_weighted / test_num, f1_micro / test_num

    return test_acc, test_loss, f1_macro, f1_weighted, f1_micro

def main():
    parser = argparse.ArgumentParser()

    # Dataset setting
    parser.add_argument('--archive', type=str, default='UEA', help='Archive name for dataset (e.g., UEA, UCR)')
    parser.add_argument('--dataset', type=str, default='ArticularyWordRecognition', help='Name of the dataset to use')
    parser.add_argument('--data_dir', type=str, default='./dataset_dir', help='Directory path of the dataset')

    # Noise label setting
    parser.add_argument('--noise_type', type=str, default='symmetric', help='Type of label noise (e.g., symmetric, asymmetric)')
    parser.add_argument('--label_noise_rate', type=float, default=0.2, help='Ratio of noisy labels injected into the dataset')

    # Model setting
    parser.add_argument('--features', type=int, default=64, help='Number of hidden features in the first layer')
    parser.add_argument('--features_num', type=int, default=128, help='Number of hidden features in the second layer')

    # Training setting
    parser.add_argument('--random_seed', type=int, default=1024, help='Random seed for reproducibility')
    parser.add_argument('--gpu_id', type=int, default=0, help='ID of the GPU device to use')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate for the model optimizer')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--reconstruct_epochs', type=int, default=200, help='Number of epochs for reconstruction phase')
    parser.add_argument('--pretrain_epochs', type=int, default=30, help='Number of epochs for pretraining phase')
    parser.add_argument('--warmup_epochs', type=int, default=30, help='Number of epochs for warmup phase')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs for main training phase')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of subprocesses for data loading')

    # Hyparams setting
    parser.add_argument('--alpha', type=float, default=0.1, help='Weight coefficient for loss component A')
    parser.add_argument('--beta', type=float, default=0.2, help='Weight coefficient for loss component B')
    parser.add_argument('--dualsimrkd_param', type=float, default=1.0, help='Weight coefficient for dual similarity regularization')

    # Save path setting
    parser.add_argument('--model_save_path', type=str, default='./outputs', help='Directory path to save model checkpoints and outputs')

    args = parser.parse_args()

    torch.cuda.set_device(args.gpu_id)
    set_seed(args)

    # Dataset
    train_loader, test_loader, input_channel, seq_len, num_classes = build_dataset(args)
    args.input_channel, args.seq_len, args.out_dims, args.num_classes = input_channel, seq_len, num_classes, num_classes
    dualsimss = DualSimSS(args)
    dualsimrkd = DualSimRKD()

    # pretrain model if model parameters do not exist
    model_path = '%s/%s/' % (args.model_save_path, str(args.dataset))
    create_dir(model_path)
    args.res_model_name = 'res_model_%s_%s%.2f.pth' % (args.dataset, args.noise_type, args.label_noise_rate)
    args.cls_model_name = 'cls_model_%s_%s%.2f.pth' % (args.dataset, args.noise_type, args.label_noise_rate)
    if not os.path.exists(model_path + '/' + args.cls_model_name):
        pretrain_model(args, train_loader, model_path, dualsimss)

    # load pretrain model
    teacher_model = CNN(input_channel=args.input_channel, num_classes=args.num_classes, series_length=args.seq_len, features=args.features).cuda()
    teacher_model.load_state_dict(torch.load(model_path + args.cls_model_name))
    stu_model = CNN(input_channel=args.input_channel, num_classes=args.num_classes, series_length=args.seq_len, features=args.features).cuda()

    # optimizer
    optimizer = torch.optim.AdamW(stu_model.parameters(), lr=args.lr)
    scheduler = CustomMultiStepLR(optimizer, milestones=[100, 150], gammas=[0.1, 0.1])

    last_five_accs, last_five_f1_macro, last_five_f1_weighted, last_five_f1_micro = [], [], [], []
    for epoch in range(args.epochs):
        scheduler.step()

        if epoch < args.warmup_epochs:
            # warmup train
            train_loss, dualsimss = warmup_train(args, stu_model, teacher_model, train_loader, optimizer, dualsimss=dualsimss)
        else:
            features, train_labels_all, outputs_all = eval_train(args, train_loader, stu_model, teacher_model)

            scores, noise_scores, featrues_pred = dualsimss.compute_doubble_similarity(args, features, train_labels_all)
            dualsimrkd.update_parameters(dualsimss.clas_use_index, featrues_pred)
            mask = dualsimss.gmm_divide(scores)

            train_loss = train(args, stu_model, train_loader, optimizer, dualsimrkd, noise_scores, outputs_all, mask=mask)  # train net1

        test_acc, test_loss, f1_macro, f1_weighted, f1_micro = test(test_loader, stu_model)
        print('Epoch:[%d/%d], train_loss:%.4f, test_loss:%.4f, test_acc:%.4f, f1_macro:%.4f, f1_weighted:%.4f, f1_micro:%.4f' % (epoch + 1, args.epochs, train_loss, test_loss, test_acc, f1_macro, f1_weighted, f1_micro))
        if (epoch + 5) >= args.epochs:
            last_five_accs.append(test_acc)
            last_five_f1_macro.append(f1_macro)
            last_five_f1_weighted.append(f1_weighted)
            last_five_f1_micro.append(f1_micro)

    # compute average result
    test_accuracy = round(np.mean(last_five_accs), 4)
    f1_macro = round(np.mean(last_five_f1_macro), 4)
    f1_weighted = round(np.mean(last_five_f1_weighted), 4)
    f1_micro = round(np.mean(last_five_f1_micro), 4)
    print('Test Accuracy:', test_accuracy, 'F1_macro:', f1_macro, 'F1_weighted:', f1_weighted, 'F1_micro:', f1_micro)


if __name__=='__main__':
    main()



"""Archived distributed training workflow, selected from train2.py.

This partial source release documents the method. The original Action Genome loader,
detector stack, pretrained assets, and compiled extensions are required externally.
"""

import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
np.set_printoptions(precision=3)
import time
import os
import pandas as pd
import copy
import cv2


from dataloader.action_genome import AG, cuda_collate_fn
from lib.object_detector import detector
from lib.config import Config
from lib.evaluation_filter import FilterSceneGraphEvaluator
from lib.evaluation_recall_add_mr import BasicSceneGraphEvaluator
from lib.AdamW import AdamW
from lib.sttran_20 import STTran
from tqdm import tqdm
import gc
import torch.nn.functional as F
#torch.autograd.set_detect_anomaly(True)


"""------------------------------------gpus settings----------------------------------------"""
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# Add these imports to your existing imports
import argparse
import torch.multiprocessing as mp


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=4.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # 클래스 불균형을 조정하는 파라미터
        self.gamma = gamma  # 어려운 샘플에 집중하는 정도

    def forward(self, inputs, targets):
        # inputs: 예측된 확률 (0과 1 사이)
        # targets: 실제 라벨 (0 또는 1)

        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')

        # p는 예측 확률
        p_t = torch.exp(-BCE_loss)

        # Focal Loss 계산
        loss = self.alpha * (1 - p_t)**self.gamma * BCE_loss

        return loss.mean()  # 평균값으로 반환

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, probs, targets):

        # cross entropy 직접 계산
        eps = 1e-7  # 수치 안정성을 위한 작은 값
        probs = torch.clamp(probs, eps, 1 - eps)  # 확률이 0이나 1이 되지 않도록 함

        bce_loss = -targets * torch.log(probs) - (1 - targets) * torch.log(1 - probs)

        # pt 계산 (올바르게 예측할 확률)
        pt = torch.where(targets == 1, probs, 1 - probs)

        # 클래스별 가중치 적용
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        # focal 가중치 계산
        focal_weight = alpha_t * (1 - pt) ** self.gamma

        # 최종 손실 계산
        loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

def setup(rank, world_size):
    """
    Setup distributed training
    """
    if 'MASTER_ADDR' not in os.environ:
        os.environ['MASTER_ADDR'] = 'localhost'
    if 'MASTER_PORT' not in os.environ:
        os.environ['MASTER_PORT'] = '29500'

    # Initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    """
    Clean up distributed training
    """
    dist.destroy_process_group()

"""-----------------------------------------------------------------------------------------"""

def calculate_model_size(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # 학습 가능한 파라미터 개수
    param_size = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)  # 바이트 단위 크기
    param_size_mb = param_size / (1024 * 1024)  # MB 단위 변환

    print(f"\n🔥 Model Trainable Parameters 🔥")
    print(f"📌 총 파라미터 개수: {total_params:,} 개")
    print(f"📌 총 파라미터 크기: {param_size:,} Bytes ({param_size_mb:.2f} MB)")

    return param_size_mb


def check_tensor(tensor, name):
    if torch.isnan(tensor).any():
        print(f"{name} contains NaNs!")
    if torch.isinf(tensor).any():
        print(f"{name} contains Infs!")

def train_and_eval(rank, world_size, conf, loss_log_path, recall_log_path):

    """
    Training and evaluation function for each GPU
    """


    # Setup distributed training
    setup(rank, world_size)
    # Set the device for this process
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")


    AG_dataset_train = AG(mode="train", datasize=conf.datasize, data_path=conf.data_path, filter_nonperson_box_frame=True,
                          filter_small_box=False if conf.mode == 'predcls' else True)

    AG_dataset_test = AG(mode="test", datasize=conf.datasize, data_path=conf.data_path, filter_nonperson_box_frame=True,
                         filter_small_box=False if conf.mode == 'predcls' else True)


    train_sampler = DistributedSampler(AG_dataset_train, num_replicas=world_size, rank=rank, drop_last=True)

    dataloader_train = torch.utils.data.DataLoader(
        AG_dataset_train,
        batch_size=1,  # Keep batch size at 1 since each item is a full video
        shuffle=False,  # Disable shuffle as it's handled by the sampler
        num_workers=8,
        collate_fn=cuda_collate_fn,
        pin_memory=True,
        sampler=train_sampler
    )

    # Test dataloader (no need for distributed sampler during evaluation)
    dataloader_test = torch.utils.data.DataLoader(
        AG_dataset_test,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        collate_fn=cuda_collate_fn,
        pin_memory=True
    )


    # freeze the detection backbone
    object_detector = detector(
        train=True,
        object_classes=AG_dataset_train.object_classes,
        use_SUPPLY=True,
        mode=conf.mode,
        device=device
    ).to(device=device)
    object_detector.eval()


    model = STTran(mode=conf.mode,
                   device=device,
                   attention_class_num=len(AG_dataset_train.attention_relationships),
                   spatial_class_num=len(AG_dataset_train.spatial_relationships),
                   contact_class_num=len(AG_dataset_train.contacting_relationships),
                   obj_classes=AG_dataset_train.object_classes,
                   enc_layer_num=conf.enc_layer,
                   dec_layer_num=conf.dec_layer).to(device=device)

    if conf.ckpt:
        ckpt = torch.load(conf.ckpt, map_location=device)
        model.load_state_dict(ckpt['state_dict'], strict=False)
        last_epoch = int(conf.ckpt.split('_')[-1].split('.')[0])
        start_epoch = last_epoch + 1

        model_dict = model.state_dict()  # 현재 모델의 모든 파라미터 가져오기
        pretrained_dict = ckpt["state_dict"]  # 기존 모델의 가중치 가져오기

        pretrained_keys = set(pretrained_dict.keys())
        for name, param in model.named_parameters():
            if "glocal" in name:  # 레이어 이름에 'glocal'이 포함된 경우
                param.requires_grad = False
                if rank == 0:
                    print(f"🧊 동결된 레이어: {name}")
            else:
                param.requires_grad = True
                if rank == 0:
                    print(f"🔥 학습될 새로운 레이어: {name}")


    else:
        start_epoch = 0

    if conf.fine_ckpt:  # Fine-tuning할 체크포인트가 존재하면
        fine_ckpt = torch.load(conf.fine_ckpt, map_location=device)  # 기존 학습된 모델 불러오기
        model_dict = model.state_dict()  # 현재 모델의 모든 파라미터 가져오기
        pretrained_dict = fine_ckpt["state_dict"]  # 기존 모델의 가중치 가져오기

        # 새로운 모델에 존재하는 레이어만 기존 가중치로 업데이트
        #compatible_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        compatible_dict = {k: v for k, v in pretrained_dict.items()
                      if k in model_dict and "compress" not in k}
        model_dict.update(compatible_dict)

        # 모델에 가중치 로드
        model.load_state_dict(model_dict)
        print("\n✅ 기존 학습된 가중치 로드 완료!")


        # 지정한 레이어만 동결
        # pretrained_keys = set(pretrained_dict.keys())
        # for name, param in model.named_parameters():
        #     if name not in pretrained_keys:
        #         param.requires_grad = True
        #         if rank == 0:
        #             print(f"🔥 학습될 새로운 레이어: {name}")
        #     else:
        #         if rank == 0:
        #             print(f"🧊 동결된 기존 레이어: {name}")

        pretrained_keys = set(pretrained_dict.keys())
        for name, param in model.named_parameters():
            #if "glocal" in name or "object" in name:  # 레이어 이름에 'glocal'이 포함된 경우
            if "glocal" in name:
                param.requires_grad = False
                if rank == 0:
                    print(f"🧊 동결된 레이어: {name}")
            else:
                param.requires_grad = True
                if rank == 0:
                    print(f"🔥 학습될 새로운 레이어: {name}")


    # Wrap model with DDP
    model = DDP(model, device_ids=[rank], output_device=rank)


    evaluator1 =BasicSceneGraphEvaluator(mode=conf.mode,
                                    AG_object_classes=AG_dataset_train.object_classes,
                                    AG_all_predicates=AG_dataset_train.relationship_classes,
                                    AG_attention_predicates=AG_dataset_train.attention_relationships,
                                    AG_spatial_predicates=AG_dataset_train.spatial_relationships,
                                    AG_contacting_predicates=AG_dataset_train.contacting_relationships,
                                    iou_threshold=0.5,
                                    constraint='with')

    evaluator2 = FilterSceneGraphEvaluator(mode=conf.mode,
                                    AG_object_classes=AG_dataset_train.object_classes,
                                    AG_all_predicates=AG_dataset_train.relationship_classes,
                                    AG_attention_predicates=AG_dataset_train.attention_relationships,
                                    AG_spatial_predicates=AG_dataset_train.spatial_relationships,
                                    AG_contacting_predicates=AG_dataset_train.contacting_relationships,
                                    iou_threshold=0.5,
                                    constraint='with')


    # loss function, default Multi-label margin loss
    if conf.bce_loss:
        ce_loss = nn.CrossEntropyLoss()
        bce_loss = nn.BCELoss()
    else:
        ce_loss = nn.CrossEntropyLoss()
        mlm_loss = nn.MultiLabelMarginLoss()

    # optimizer
    if conf.optimizer == 'adamw':
        optimizer = AdamW(model.parameters(), lr=conf.lr)
    elif conf.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=conf.lr)
    elif conf.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=conf.lr, momentum=0.9, weight_decay=0.01)

    scheduler = ReduceLROnPlateau(optimizer, "max", patience=1, factor=0.5, verbose=True, threshold=1e-4, threshold_mode="abs", min_lr=1e-7)

    # some parameters
    tr = []


    for epoch in range(start_epoch, conf.nepoch):
        print(f"[RANK {rank}] Start epoch {epoch}")

        train_sampler.set_epoch(epoch)

        model.train()
        object_detector.is_train = True
        start = time.time()

        train_iter = iter(dataloader_train)
        test_iter = iter(dataloader_test)

        if rank == 0:
            pbar = tqdm(range(len(dataloader_train)), desc=f"Training Epoch {epoch}")
        else:
            pbar = range(len(dataloader_train))

        for b in pbar:


            data = next(train_iter)


            im_data = data[0].to(device).clone()
            im_info = data[1].to(device).clone()
            gt_boxes = data[2].to(device).clone()
            num_boxes = data[3].to(device).clone()
            gt_annotation = AG_dataset_train.gt_annotations[data[4]]


            # prevent gradients to FasterRCNN
            with torch.no_grad():
                entry, none_entry = object_detector(im_data, im_info, gt_boxes, num_boxes, gt_annotation ,im_all=None)

            pred = model(entry, none_entry)

            # for name, param in model.named_parameters():
            #     if param.grad is None:
            #         print(f"Parameter not used in loss calculation: {name}")


            attention_distribution = pred["attention_distribution"]
            spatial_distribution = pred["spatial_distribution"]
            contact_distribution = pred["contacting_distribution"]

            attention_label = torch.tensor(pred["attention_gt"], dtype=torch.long).to(device=attention_distribution.device).squeeze()


            if not conf.bce_loss:
                # multi-label margin loss or adaptive loss
                spatial_label = -torch.ones([len(pred["spatial_gt"]), 6], dtype=torch.long).to(device=attention_distribution.device)
                contact_label = -torch.ones([len(pred["contacting_gt"]), 17], dtype=torch.long).to(device=attention_distribution.device)
                for i in range(len(pred["spatial_gt"])):
                    spatial_label[i, : len(pred["spatial_gt"][i])] = torch.tensor(pred["spatial_gt"][i])
                    contact_label[i, : len(pred["contacting_gt"][i])] = torch.tensor(pred["contacting_gt"][i])

            else:
                # bce loss
                spatial_label = torch.zeros([len(pred["spatial_gt"]), 6], dtype=torch.float32).to(device=attention_distribution.device)
                contact_label = torch.zeros([len(pred["contacting_gt"]), 17], dtype=torch.float32).to(device=attention_distribution.device)
                for i in range(len(pred["spatial_gt"])):
                    spatial_label[i, pred["spatial_gt"][i]] = 1
                    contact_label[i, pred["contacting_gt"][i]] = 1

            losses = {}
            if conf.mode == 'sgcls' or conf.mode == 'sgdet':
                losses['object_loss'] = ce_loss(pred['distribution'], pred['labels'])


            losses["attention_relation_loss"] = ce_loss(attention_distribution, attention_label)

            if not conf.bce_loss:
                losses["spatial_relation_loss"] = mlm_loss(spatial_distribution, spatial_label)
                losses["contact_relation_loss"] = mlm_loss(contact_distribution, contact_label)

            else:
                losses["spatial_relation_loss"] = bce_loss(spatial_distribution, spatial_label)
                losses["contact_relation_loss"] = bce_loss(contact_distribution, contact_label)


            classification_probs = pred["classification_probs"].to(device=attention_distribution.device)
            target_labels = pred["target_labels"].to(device=attention_distribution.device)
            focal_loss_fn = BinaryFocalLoss(alpha=0.75, gamma=2.0)

            losses["none_loss"] = focal_loss_fn(classification_probs, target_labels)

            optimizer.zero_grad()
            loss = sum(losses.values())
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, norm_type=2)
            optimizer.step()

            if rank == 0:
                tr.append(pd.Series({x: y.item() for x, y in losses.items()}))


                if isinstance(pbar, tqdm):
                    pbar.set_postfix({
                        "Loss": loss.item(),
                        "Obj": losses.get("object_loss", torch.tensor(0)).item(),
                        "Att": losses["attention_relation_loss"].item(),
                        "Spa": losses["spatial_relation_loss"].item(),
                        "Con": losses["contact_relation_loss"].item(),
                        "none_loss": losses["none_loss"].item(),
                    })

                if b % 1000 == 0 and b >= 1000:
                    time_per_batch = (time.time() - start) / 1000
                    print("\ne{:2d}  b{:5d}/{:5d}  {:.3f}s/batch, {:.1f}m/epoch".format(
                        epoch, b, len(dataloader_train),
                        time_per_batch, len(dataloader_train) * time_per_batch / 60))

                    mn = pd.concat(tr[-1000:], axis=1).mean(1)
                    print(mn)

                    # Log loss every 1000 batches
                    with open(loss_log_path, "a") as f:
                        f.write(f"Epoch {epoch}, Batch {b}, " +
                                f"Total Loss: {sum(mn):.4f}, " +
                                f"Object: {mn.get('object_loss', 0):.4f}, " +
                                f"Attention: {mn['attention_relation_loss']:.4f}, " +
                                f"Spatial: {mn['spatial_relation_loss']:.4f}, " +
                                f"Contact: {mn['contact_relation_loss']:.4f}, "
                                f"none_loss: {mn['none_loss']:.4f}\n"
                                )

                    start = time.time()


        if rank == 0:
            # Save model state dict without DDP wrapper
            torch.save({"state_dict": model.module.state_dict()},
                      os.path.join(conf.save_path, f"model_{epoch}.tar"))
            print("*" * 40)
            print(f"save the checkpoint after {epoch} epochs")

        # Synchronize before evaluation
        torch.cuda.synchronize()
        dist.barrier()

        model.eval()
        object_detector.is_train = False

        with torch.no_grad():
            test_iter = iter(dataloader_test)
            test_pbar = tqdm(range(len(dataloader_test)), desc=f"Testing Epoch {epoch}") if rank == 0 else range(len(dataloader_test))


            for b in test_pbar:
                data = next(test_iter)

                im_data = copy.deepcopy(data[0].to(device))
                im_info = copy.deepcopy(data[1].to(device))
                gt_boxes = copy.deepcopy(data[2].to(device))
                num_boxes = copy.deepcopy(data[3].to(device))
                gt_annotation = AG_dataset_test.gt_annotations[data[4]]

                entry, none_entry = object_detector(im_data, im_info, gt_boxes, num_boxes, gt_annotation, im_all=None)
                # Need to use model.module to access the base model from DDP
                pred = model.module(entry, none_entry)

                if rank == 0:
                    evaluator1.evaluate_scene_graph(gt_annotation, pred)
                    evaluator2.evaluate_scene_graph(gt_annotation, pred)

        # ✅ evaluation 후 동기화
        torch.cuda.synchronize()
        dist.barrier()

        if rank == 0:


            print('-----------', flush=True)

            recall_10 = np.mean(evaluator1.result_dict[conf.mode + "_recall"][10])
            recall_20 = np.mean(evaluator1.result_dict[conf.mode + "_recall"][20])
            recall_50 = np.mean(evaluator1.result_dict[conf.mode + "_recall"][50])

            meanrecall_10 = np.mean(evaluator1.result_dict[conf.mode + "_meanRecall"][10])
            meanrecall_20 = np.mean(evaluator1.result_dict[conf.mode + "_meanRecall"][20])
            meanrecall_50 = np.mean(evaluator1.result_dict[conf.mode + "_meanRecall"][50])

            # score = np.mean(evaluator.result_dict[conf.mode + "_recall"][20])

            precision_10 = np.mean(evaluator1.result_dict[conf.mode + "_precision"][10])
            precision_20 = np.mean(evaluator1.result_dict[conf.mode + "_precision"][20])
            precision_50 = np.mean(evaluator1.result_dict[conf.mode + "_precision"][50])


            with open(recall_log_path, "a") as f:
                        f.write(f"Epoch {epoch}, Batch {b}, " +
                                f"recall_10: {recall_10}, " +
                                f"recall_50: {recall_50}, " +
                                f"meanrecall_10: {meanrecall_10}, " +
                                f"meanrecall_20: {meanrecall_20}, " +
                                f"meanrecall_50: {meanrecall_50}, " +
                                f"precision_10: {precision_10}, " +
                                f"precision_20: {precision_20}, " +
                                f"precision_50: {precision_50}\n"
                                )


            score = np.mean(evaluator1.result_dict[conf.mode + "_recall"][20])

            evaluator1.print_stats()
            #evaluator1.save_stats(save_path= conf.save_path)
            evaluator1.reset_result()

            print("========================Filtering Evaluation========================")
            evaluator2.print_stats()
            #evaluator2.save_stats(save_path= conf.save_path)
            evaluator2.reset_result()

            # Update scheduler based on validation score
            scheduler.step(score)

            # Broadcast new lr to other ranks
            lr_tensor = torch.tensor(optimizer.param_groups[0]['lr'], device=device)
        else:
            lr_tensor = torch.tensor(0.0, device=device)  # dummy for receiving

        # 모든 rank에 lr 전파
        dist.broadcast(lr_tensor, src=0)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_tensor.item()

        # Synchronize after evaluation
        dist.barrier()

    # Cleanup distributed environment
    cleanup()

def main():
    # 설정 로드
    conf = Config()

    # 로컬 랭크 설정
    rank = conf.local_rank

    print('The CKPT saved here:', conf.save_path)
    if rank == 0 and not os.path.exists(conf.save_path):
        os.makedirs(conf.save_path, exist_ok=True)

    if rank == 0:
        print('spatial encoder layer num: {} / temporal decoder layer num: {}'.format(conf.enc_layer, conf.dec_layer))
        for i in conf.args:
            print(i,':', conf.args[i])

    # 로그 파일 경로 설정
    loss_log_path = os.path.join(conf.save_path, "loss_log.txt")
    recall_log_path = os.path.join(conf.save_path, "recall_log.txt")

    # 분산 학습 초기화
    world_size = conf.world_size

    # 멀티 GPU 학습 시작
    train_and_eval(rank, world_size, conf, loss_log_path, recall_log_path)


if __name__ == "__main__":


    main()

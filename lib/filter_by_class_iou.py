import torch
import torch.nn as nn
import copy
import math
import numpy as np
import torch.nn.functional as F

def filter_by_class_iou(entry, none_entry, iou_threshold=0.5):
    # 필터링을 위한 마스크 초기화
    mask = torch.ones(len(none_entry['pair_idx']), dtype=torch.bool, device=none_entry['pair_idx'].device)

    # 프레임(im_idx)별로 entry의 쌍들을 그룹화
    entry_frame_pairs = {}
    for i, im_id in enumerate(entry['im_idx']):
        frame_id = im_id.item()
        if frame_id not in entry_frame_pairs:
            entry_frame_pairs[frame_id] = []
        entry_frame_pairs[frame_id].append(i)

    # 각 none_entry pair 검사
    removed_count = 0
    for j, im_id in enumerate(none_entry['im_idx']):
        frame_id = im_id.item()

        # 해당 프레임에 entry 쌍이 없으면 건너뛰기
        if frame_id not in entry_frame_pairs:
            continue

        none_pair = none_entry['pair_idx'][j]
        none_subj_class = none_entry['pred_labels'][none_pair[0]].item()
        none_obj_class = none_entry['pred_labels'][none_pair[1]].item()
        none_subj_box = none_entry['boxes'][none_pair[0], 1:5]
        none_obj_box = none_entry['boxes'][none_pair[1], 1:5]

        # 같은 프레임의 entry 쌍들만 비교
        for idx in entry_frame_pairs[frame_id]:
            pair = entry['pair_idx'][idx]
            entry_subj_class = entry['pred_labels'][pair[0]].item()
            entry_obj_class = entry['pred_labels'][pair[1]].item()

            # 클래스 쌍이 일치하는지 확인
            if none_subj_class == entry_subj_class and none_obj_class == entry_obj_class:
                entry_subj_box = entry['boxes'][pair[0], 1:5]
                entry_obj_box = entry['boxes'][pair[1], 1:5]

                # 바운딩 박스의 IoU 계산
                subj_iou = compute_iou(none_subj_box, entry_subj_box)
                obj_iou = compute_iou(none_obj_box, entry_obj_box)

                # 주체와 객체 모두 일정 IoU 이상이면 중복으로 판단
                if subj_iou > iou_threshold and obj_iou > iou_threshold:
                    mask[j] = False
                    removed_count += 1
                    break

                if subj_iou < iou_threshold and obj_iou < iou_threshold:
                    mask[j] = True   # ✅ 멀리 떨어진 애만 남김
                else:
                    mask[j] = False  # ❌ entry랑 겹치면 제거


    # 필터링된 결과 생성
    filtered_none_entry = {}
    remaining_count = mask.sum().item()
    if remaining_count <=  2:
        print("❌필터링을 건너뜁니다.❌")
        print("count : ", len(none_entry['pair_idx']))
        filtered_none_entry = none_entry  # 원본 데이터 그대로 반환
        removed_count = 0  # 제거 개수 초기화
    else:
        filtered_none_entry = {}
        for key in none_entry:
            if isinstance(none_entry[key], torch.Tensor):
                if none_entry[key].dim() > 0 and none_entry[key].size(0) == len(none_entry['pair_idx']):
                    filtered_none_entry[key] = none_entry[key][mask]
                else:
                    filtered_none_entry[key] = none_entry[key]
            else:
                filtered_none_entry[key] = none_entry[key]

    total_count = len(none_entry['pair_idx'])
    print("\n")
    #print(f"총 {total_count}개 중 {removed_count}개 제거됨 ({removed_count/total_count:.2%})")
    #print(f"남은 쌍: {remaining_count}개 ({remaining_count/total_count:.2%})")

    return filtered_none_entry
    #return mask

def filter_by_class_iou_balanced_fallback(entry, none_entry, iou_threshold=0.5, max_ratio=1.2):
    device = none_entry['pair_idx'].device

    entry_frame_map = {}
    for i, im_id in enumerate(entry['im_idx']):
        fid = im_id.item()
        entry_frame_map.setdefault(fid, []).append(i)

    none_frame_map = {}
    for j, im_id in enumerate(none_entry['im_idx']):
        fid = im_id.item()
        none_frame_map.setdefault(fid, []).append(j)

    final_mask = torch.zeros(len(none_entry['pair_idx']), dtype=torch.bool, device=device)

    for frame_id, none_indices in none_frame_map.items():
        entry_indices = entry_frame_map.get(frame_id, [])
        entry_count = len(entry_indices)
        if entry_count == 0:
            continue  # entry가 없는 프레임은 건너뜀

        keep_indices = []

        for j in none_indices:
            none_pair = none_entry['pair_idx'][j]
            none_subj_class = none_entry['pred_labels'][none_pair[0]].item()
            none_obj_class = none_entry['pred_labels'][none_pair[1]].item()
            none_subj_box = none_entry['boxes'][none_pair[0], 1:5]
            none_obj_box = none_entry['boxes'][none_pair[1], 1:5]

            is_similar = False

            for i in entry_indices:
                entry_pair = entry['pair_idx'][i]
                entry_subj_class = entry['pred_labels'][entry_pair[0]].item()
                entry_obj_class = entry['pred_labels'][entry_pair[1]].item()

                if none_subj_class == entry_subj_class and none_obj_class == entry_obj_class:
                    entry_subj_box = entry['boxes'][entry_pair[0], 1:5]
                    entry_obj_box = entry['boxes'][entry_pair[1], 1:5]
                    subj_iou = compute_iou(none_subj_box, entry_subj_box)
                    obj_iou = compute_iou(none_obj_box, entry_obj_box)

                    if subj_iou >= iou_threshold and obj_iou >= iou_threshold:
                        is_similar = True
                        break

            if not is_similar:
                keep_indices.append(j)

        # 🔸 fallback: 전부 제거되었으면 랜덤 하나라도 남김
        if len(keep_indices) == 0:
            fallback = torch.tensor(none_indices, device=device)[
                torch.randint(0, len(none_indices), (1,), device=device)
            ]
            final_mask[fallback] = True
        else:
            # 🔸 비율 조정
            max_keep = int(entry_count * max_ratio)
            if len(keep_indices) > max_keep:
                sampled = torch.tensor(keep_indices, device=device)[
                    torch.randperm(len(keep_indices), device=device)[:max_keep]
                ]
                final_mask[sampled] = True
            else:
                final_mask[keep_indices] = True

    # 최종 결과 생성
    filtered_none_entry = {}
    for key in none_entry:
        val = none_entry[key]
        if isinstance(val, torch.Tensor) and val.dim() > 0 and val.size(0) == len(none_entry['pair_idx']):
            filtered_none_entry[key] = val[final_mask]
        else:
            filtered_none_entry[key] = val

    #print(f"📦 최종 none_entry 샘플 수: {final_mask.sum().item()} / {len(none_entry['pair_idx'])}")
    return filtered_none_entry

def filter_by_class_iou_balanced(entry, none_entry, iou_threshold=0.5):
    device = none_entry['pair_idx'].device

    # 프레임별 entry, none_entry 인덱스 모음
    entry_frame_map = {}
    for i, im_id in enumerate(entry['im_idx']):
        fid = im_id.item()
        entry_frame_map.setdefault(fid, []).append(i)

    none_frame_map = {}
    for j, im_id in enumerate(none_entry['im_idx']):
        fid = im_id.item()
        none_frame_map.setdefault(fid, []).append(j)

    # 최종 마스크 초기화
    final_mask = torch.zeros(len(none_entry['pair_idx']), dtype=torch.bool, device=device)

    for frame_id, none_indices in none_frame_map.items():
        entry_indices = entry_frame_map.get(frame_id, [])
        entry_count = len(entry_indices)

        if entry_count == 0:
            continue

        selected_none_indices = []

        for j in none_indices:
            none_pair = none_entry['pair_idx'][j]
            none_subj_class = none_entry['pred_labels'][none_pair[0]].item()
            none_obj_class = none_entry['pred_labels'][none_pair[1]].item()
            none_subj_box = none_entry['boxes'][none_pair[0], 1:5]
            none_obj_box = none_entry['boxes'][none_pair[1], 1:5]

            for i in entry_indices:
                entry_pair = entry['pair_idx'][i]
                entry_subj_class = entry['pred_labels'][entry_pair[0]].item()
                entry_obj_class = entry['pred_labels'][entry_pair[1]].item()

                if none_subj_class == entry_subj_class and none_obj_class == entry_obj_class:
                    entry_subj_box = entry['boxes'][entry_pair[0], 1:5]
                    entry_obj_box = entry['boxes'][entry_pair[1], 1:5]
                    subj_iou = compute_iou(none_subj_box, entry_subj_box)
                    obj_iou = compute_iou(none_obj_box, entry_obj_box)

                    # 너무 유사하면 제거 (제외)
                    if subj_iou < iou_threshold and obj_iou < iou_threshold:
                        selected_none_indices.append(j)
                    break

        # 최소한 하나는 남기되, entry 수보다 많은 경우 랜덤 샘플링
        selected_none_indices = torch.tensor(selected_none_indices, device=device)
        if len(selected_none_indices) > (entry_count * 2):
            chosen = selected_none_indices[torch.randperm(len(selected_none_indices), device=device)[:entry_count]]
        elif len(selected_none_indices) > 0:
            chosen = selected_none_indices
        else:
            # 조건 만족하는 게 없으면 프레임 내 아무거나 1개 선택
            fallback = torch.tensor(none_indices, device=device)[
                torch.randint(0, len(none_indices), (1,), device=device)
            ]
            chosen = fallback

        final_mask[chosen] = True

    # 최종 결과 생성
    filtered_none_entry = {}
    for key in none_entry:
        val = none_entry[key]
        if isinstance(val, torch.Tensor) and val.dim() > 0 and val.size(0) == len(none_entry['pair_idx']):
            filtered_none_entry[key] = val[final_mask]
        else:
            filtered_none_entry[key] = val

    #print(f"\n📊 최종 none_entry 쌍 개수: {final_mask.sum().item()}개 (프레임별 entry 개수 기준 균형 맞춤)")
    return filtered_none_entry

def framewise_balance_by_iou(entry, none_entry, iou_threshold=0.5):
    device = none_entry['pair_idx'].device

    final_mask = torch.zeros(len(none_entry['pair_idx']), dtype=torch.bool, device=device)
    entry_frame_map = {}
    for i, im_id in enumerate(entry['im_idx']):
        frame_id = im_id.item()
        entry_frame_map.setdefault(frame_id, []).append(i)

    none_frame_map = {}
    for j, im_id in enumerate(none_entry['im_idx']):
        frame_id = im_id.item()
        none_frame_map.setdefault(frame_id, []).append(j)

    for frame_id in entry_frame_map:
        entry_indices = entry_frame_map[frame_id]
        none_indices = none_frame_map.get(frame_id, [])
        if not none_indices:
            continue

        # IoU 기반 필터링된 none_entry 인덱스들
        valid_none_indices = []
        for j in none_indices:
            none_pair = none_entry['pair_idx'][j]
            none_subj_class = none_entry['pred_labels'][none_pair[0]].item()
            none_obj_class = none_entry['pred_labels'][none_pair[1]].item()
            none_subj_box = none_entry['boxes'][none_pair[0], 1:5]
            none_obj_box = none_entry['boxes'][none_pair[1], 1:5]

            for i in entry_indices:
                entry_pair = entry['pair_idx'][i]
                entry_subj_class = entry['pred_labels'][entry_pair[0]].item()
                entry_obj_class = entry['pred_labels'][entry_pair[1]].item()

                if none_subj_class == entry_subj_class and none_obj_class == entry_obj_class:
                    entry_subj_box = entry['boxes'][entry_pair[0], 1:5]
                    entry_obj_box = entry['boxes'][entry_pair[1], 1:5]
                    subj_iou = compute_iou(none_subj_box, entry_subj_box)
                    obj_iou = compute_iou(none_obj_box, entry_obj_box)

                    if subj_iou < iou_threshold and obj_iou < iou_threshold:
                        valid_none_indices.append(j)
                    break  # 클래스 일치한 entry 하나만 비교해도 됨

        if len(valid_none_indices) > 0:
            if len(valid_none_indices) > len(entry_indices):
                selected = torch.tensor(valid_none_indices, device=device)[
                    torch.randperm(len(valid_none_indices), device=device)[:len(entry_indices)]
                ]
                final_mask[selected] = True
            else:
                final_mask[valid_none_indices] = True
        else:
            # none_entry가 아예 없다면 frame 내 아무거나 하나 남기기 (랜덤)
            fallback = torch.tensor(none_indices, device=device)[
                torch.randint(0, len(none_indices), (1,), device=device)
            ]
            final_mask[fallback] = True

    # 최종 필터링
    filtered_none_entry = {}
    for key in none_entry:
        val = none_entry[key]
        if isinstance(val, torch.Tensor) and val.dim() > 0 and val.size(0) == len(none_entry['pair_idx']):
            filtered_none_entry[key] = val[final_mask]
        else:
            filtered_none_entry[key] = val

    #print(f"✅ 프레임별로 entry 수에 맞춰 none_entry 균형 조정 완료: {final_mask.sum().item()}개 남김")
    return filtered_none_entry

def compute_iou(box1, box2):
    """
    두 바운딩 박스 간의 IoU(Intersection over Union)를 계산합니다.
    box 형식: [x1, y1, x2, y2]
    """
    # 교차 영역 계산
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)

    # 각 박스의 면적 계산
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # IoU 계산
    iou = intersection_area / float(box1_area + box2_area - intersection_area)
    return iou

def filter_similar_features(original_features, none_features, none_entry, similarity_threshold=0.6):
    """
    원본 특징들과 유사한 특징들을 none_features에서 제거하고 관련 인덱스도 함께 제거합니다.

    Args:
        original_features (torch.Tensor): 원본 특징 텐서
        none_features (torch.Tensor): 필터링할 특징 텐서
        none_entry (dict): 필터링할 인덱스 정보를 포함한 딕셔너리 ('im_idx', 'pair_idx' 포함)
        similarity_threshold (float): 유사도 임계값 (기본값: 0.9)

    Returns:
        tuple: (필터링된 특징 텐서, 갱신된 none_entry 딕셔너리, 제거된 특징 수)
    """


    # 필터링을 위한 마스크 생성
    mask = torch.ones(len(none_features), dtype=torch.bool, device=none_features.device)
    removed_count = 0

    # 각 원본 특징에 대해
    for i, feat1 in enumerate(original_features):
        feat1_np = feat1.detach().cpu().numpy()

        # 각 none 특징과 비교
        for j, feat2 in enumerate(none_features):
            if not mask[j]:  # 이미 제거 대상이면 스킵
                continue

            feat2_np = feat2.detach().cpu().numpy()

            # 코사인 유사도 계산
            similarity = np.dot(feat1_np, feat2_np) / (np.linalg.norm(feat1_np) * np.linalg.norm(feat2_np))

            # 임계값보다 높으면 제거 대상으로 표시
            if similarity > similarity_threshold:
                mask[j] = False
                removed_count += 1
                break  # 하나만 찾으면 다음 원본 특징으로 이동

    if removed_count == len(none_features):
        mask = torch.ones(len(none_features), dtype=torch.bool, device=none_features.device)
        removed_count = 0

    # 필터링된 결과 생성
    filtered_features = none_features[mask]

    # none_entry 딕셔너리 갱신
    filtered_entry = none_entry.copy()  # 원본 보존을 위한 복사
    filtered_entry['im_idx'] = none_entry['im_idx'][mask]
    filtered_entry['pair_idx'] = none_entry['pair_idx'][mask]

    total_count = len(none_features)
    remaining_count = len(filtered_features)
    #print(f"총 {total_count}개 중 {removed_count}개 제거됨 ({removed_count/total_count:.2%})")
    #print(f"남은 특징: {remaining_count}개 ({remaining_count/total_count:.2%})")


    return filtered_features, filtered_entry, removed_count

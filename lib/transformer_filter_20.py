import torch
import torch.nn as nn
import copy
import math


class TransformerEncoderLayer_local(nn.Module):

    def __init__(self, embed_dim=1024, nhead=4, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout)

        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, input_key_padding_mask):
        # local attention
        src2, local_attention_weights = self.self_attn(src, src, src, key_padding_mask=input_key_padding_mask)

        if torch.isnan(src2).any():
            print("11 NaN detected in src before LayerNorm")
            print(f"src2: {src2}")

        src = src + self.dropout1(src2)

        src = self.norm1(src)
        src2 = self.linear2(self.dropout(nn.functional.relu(self.linear1(src))))


        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src, local_attention_weights


class TransformerEncoder_local(nn.Module):

    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.cls_token = nn.Parameter(torch.randn(1, 1, 1024))

    def forward(self, input, input_key_padding_mask):

        batch_size = input.shape[1]
        cls_tokens = self.cls_token.expand(1, batch_size, -1)

        input = torch.cat([cls_tokens, input], dim=0)

        if input_key_padding_mask is not None:
            cls_padding = torch.zeros(batch_size, 1, dtype=torch.bool, device=input_key_padding_mask.device)
            extended_padding_mask = torch.cat([cls_padding, input_key_padding_mask], dim=1)
        else:
            extended_padding_mask = None


        output = input
        weights = torch.zeros([self.num_layers, output.shape[1], output.shape[0], output.shape[0]]).to(output.device)

        for i, layer in enumerate(self.layers):
            output, local_attention_weights = layer(output, extended_padding_mask)
            weights[i] = local_attention_weights

        cls_output = output[0]
        seq_output = output[1:]


        if self.num_layers > 0:
            return seq_output, cls_output, weights
        else:
            return seq_output, cls_output, None

class TemporalTransformerEncoder(nn.Module):
    def __init__(self, hidden_dim, num_layers, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cls_token = nn.Parameter(torch.randn(1, 1, 1024))

        # 트랜스포머 인코더 레이어
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True  # [batch_size, seq_len, hidden_dim] 형태 사용
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        """
        입력:
            x: 각 프레임에서 추출된 CLS 토큰들
               [batch_size, num_frames, hidden_dim]
        """

        batch_size = x.shape[1]
        cls_tokens = self.cls_token.expand(1, batch_size, -1)
        x = torch.cat([cls_tokens, x], dim=0)

        # 위치 임베딩과 토큰 임베딩을 결합한 후 드롭아웃을 적용하면 입력 표현의 변동성이 증가합니다.
        # 이는 모델이 위치와 토큰 정보 모두에 과도하게 의존하지 않도록 합니다.
        x = self.dropout(x)

        # 트랜스포머 인코더 적용
        x = self.transformer(x)

        # 최종 정규화
        x = self.norm(x)

        # 전체 시퀀스 표현을 얻기 위한 방법 선택:
        # 1. 첫 번째 토큰 사용 (유사 CLS 토큰)
        # x_cls = x[:, 0]

        # 2. 전역 평균 풀링 사용
        filter_transformer_cls = x[0]
        x_sequence = x[1:]
        x_pooled = torch.mean(x_sequence, dim=0)


        return x_sequence, x_pooled, filter_transformer_cls


class CrossAttention(nn.Module):
    def __init__(self, d_model=1024, nhead=4, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout
        )

    def forward(self, query, key, value, masks=None):


        # 크로스 어텐션 계산
        attn_output, attn_weights = self.multihead_attn(
            query=query,
            key=key,
            value=value,
        )


        return attn_output, attn_weights

class transformer_filter(nn.Module):
    ''' Spatial Temporal Transformer
        local_attention: spatial encoder
        global_attention: temporal decoder
        position_embedding: frame encoding (window_size*dim)
        mode: both--use the features from both frames in the window
              latter--use the features from the latter frame in the window
    '''
    def __init__(self, enc_layer_num=2, embed_dim=1024, nhead=8, dim_feedforward=2048,
                 dropout=0.1, mode=None):
        super(transformer_filter, self).__init__()
        self.mode = mode

        encoder_layer = TransformerEncoderLayer_local(embed_dim=embed_dim, nhead=nhead, dim_feedforward=dim_feedforward,
                                                dropout=dropout)
        self.local_attention = TransformerEncoder_local(encoder_layer, 2)

        self.temporal_transformer = TemporalTransformerEncoder(
                                hidden_dim=embed_dim,
                                num_layers=4,
                                num_heads=8,
                                mlp_dim=2048,
                                dropout=0.1
                            )

        self.pos_embedding = nn.Parameter(torch.zeros(200, 1, embed_dim))
        nn.init.normal_(self.pos_embedding, std=0.02)  # BERT와 같은 초기화

        self.filter_embed = nn.Linear(1936, 1024)
        #self.cross_attention = CrossAttention(d_model = embed_dim, nhead=4)

    def forward(self, features, im_idx, none_features, none_im_idx, mode = None):

        features = self.filter_embed(features)


        if mode == 'train' :

            none_features = self.filter_embed(none_features)

            #none_features = none_features[:0]  # 처음 3개만 남김
            #none_im_idx = none_im_idx[:0]  # 처음 3개만 남김

            # 모든 feature를 병합하되, 나중에 다시 분리할 수 있도록 순서를 기억
            combined_features = torch.cat([features, none_features], dim=0)
            combined_im_idx = torch.cat([im_idx, none_im_idx], dim=0)

            # 원래 features의 길이와 none_features의 길이를 저장 (나중에 분리할 때 사용)
            features_len = features.shape[0]
            none_features_len = none_features.shape[0]

            # print(f"긍정 샘플 개수 : {features_len}")
            # print(f"부정 샘플 개수 : {none_features_len}")


            # 이미지(프레임) 인덱스로 정렬하여 같은 프레임의 특성들이 함께 처리되도록 함
            sorted_indices = torch.argsort(combined_im_idx)
            sorted_features = combined_features[sorted_indices]
            sorted_im_idx = combined_im_idx[sorted_indices]

            # 원래 위치를 추적하기 위한 역매핑 인덱스 생성
            inverse_indices = torch.zeros_like(sorted_indices)
            inverse_indices[sorted_indices] = torch.arange(len(sorted_indices), device=sorted_indices.device)


            rel_idx = torch.arange(sorted_im_idx.shape[0])
            max_features_per_frame = torch.sum(sorted_im_idx == torch.mode(sorted_im_idx)[0]) # 프레임당 최대 feature 개수
            frame_count = int(sorted_im_idx[-1] + 1)  # 총 프레임 수

            original_positions = torch.zeros(combined_features.shape[0], dtype=torch.long, device=combined_features.device)
            original_positions[:features_len] = 1  # 원본 features 부분은 1로 설정
            # sorted_indices를 사용하여 정렬된 단일 클래스 레이블 생성
            sorted_labels_idx = original_positions[sorted_indices]

            # 원-핫 인코딩 방식으로 변환 (2개 클래스)
            sorted_labels = torch.zeros(sorted_features.shape[0], 2, dtype=torch.float, device=sorted_features.device)

            # 클래스 0에 대한 확률 설정 (none_features)
            sorted_labels[sorted_labels_idx == 0, 0] = 1.0

            # 클래스 1에 대한 확률 설정 (original features)
            sorted_labels[sorted_labels_idx == 1, 1] = 1.0

            im_idx = sorted_im_idx
            features = sorted_features

        else :
            max_features_per_frame = torch.sum(im_idx == torch.mode(im_idx)[0])
            frame_count = int(im_idx[-1] + 1)


        rel_input = torch.zeros([max_features_per_frame, frame_count, features.shape[1]]).to(features.device)
        masks = torch.zeros([frame_count, max_features_per_frame], dtype=torch.uint8).to(features.device)

        # 각 프레임별로 feature 및 마스크 설정
        for i in range(frame_count):
            frame_features = features[im_idx == i]
            rel_input[:torch.sum(im_idx == i), i, :] = frame_features
            masks[i, torch.sum(im_idx == i):] = 1

        local_output, cls_output, weights = self.local_attention(rel_input, masks) # rel_input : [l, b, 1024]
        cls_output = cls_output.unsqueeze(1)
        cls_length = cls_output.shape[0]

        pos_emb = self.pos_embedding[:cls_length, :, :]

        temporal_input = cls_output + pos_emb

        cls_output, video_r, temporal_cls  = self.temporal_transformer(temporal_input)
        cls_output_t = cls_output.permute(1, 0, 2)
        #cls_output_t = transformed_output.expand(max_features_per_frame, -1, -1)

        #cross_output, weights = self.cross_attention(local_output, cls_output_t, cls_output_t, masks=masks)

        output = (local_output.permute(1, 0, 2)).contiguous().view(-1, features.shape[1])[masks.view(-1) == 0] # local_output : [relation 개수, 1024] 다시 맞춰줌

        expand_temporal_cls = temporal_cls.expand(output.size(0), -1)
        final_output = torch.cat([output, expand_temporal_cls], dim=-1)


        if mode == 'train' :


            # print(f"output_features shape: {output_features.shape}")
            # print(f"output_none_features shape: {output_none_features.shape}")


            # 정렬된 순서에서 원래 순서로 복원
            restored_outputs = torch.zeros_like(final_output)
            restored_outputs[inverse_indices] = final_output

            # features와 none_features로 다시 분리
            output_features = restored_outputs[:features_len]
            output_none_features = restored_outputs[features_len:]

            return final_output, sorted_labels, output_features, temporal_cls

        else :
            return final_output, temporal_cls


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

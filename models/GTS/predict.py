"""Nhóm thêm: dự đoán bộ ba cho câu tự nhập bằng checkpoint GTS đã huấn luyện.

    python models/GTS/predict.py gts-bilstm 14res "The food was great but the service was slow ."
    python models/GTS/predict.py gts-bilstm 14lap          # không đưa câu: nhập từng câu, Enter để thoát

Checkpoint lấy ở {--ckpt_dir}/{tập}-seed{n}.pt, mặc định checkpoints/{mô hình}/ của repo.
"""

import argparse
import os
import re
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CODE = {'gts-bert': 'BertModel', 'gts-bilstm': 'NNModel'}
SENTIMENT = {3: 'NEG', 4: 'NEU', 5: 'POS'}


def tokenize(sentence):
    """Tách dấu câu khỏi từ, giống cách dữ liệu huấn luyện được tách (it 's, do n't giữ nguyên nếu đã tách)."""
    return re.findall(r"\w+(?:[-'’]\w+)*|[^\w\s]", sentence)


class Predictor(object):
    def __init__(self, model_name, tap, seed, ckpt_dir, device):
        self.model_name = model_name
        self.code_dir = os.path.join(ROOT, 'models', 'GTS', 'code', CODE[model_name])
        # checkpoint lưu cả đối tượng mô hình, nên phải import được các module của repo
        sys.path.insert(0, self.code_dir)
        import data
        import utils
        self.data, self.utils = data, utils

        path = os.path.join(ckpt_dir, '{}-seed{}.pt'.format(tap, seed))
        self.model = torch.load(path, map_location=device, weights_only=False)
        self.model.eval()
        self.args = self.model.args
        self.args.device = device
        self.args.batch_size = 1

        if model_name == 'gts-bilstm':
            import json
            emb_dir = os.path.join(ROOT, 'models', 'GTS', 'data', 'doubleembedding')
            self.word2index = json.load(open(os.path.join(emb_dir, 'word_idx.json')))
        else:
            from transformers import BertTokenizer
            self.tokenizer = BertTokenizer.from_pretrained(self.args.bert_tokenizer_path)

    def predict(self, tokens):
        """Trả về danh sách (khía cạnh, ý kiến, cảm xúc) và các từ không có trong từ điển embedding."""
        pack = {'id': '0', 'sentence': ' '.join(tokens), 'triples': []}
        unknown = []
        with torch.no_grad():
            if self.model_name == 'gts-bilstm':
                unknown = [w for w in tokens if w not in self.word2index]
                instance = self.data.Instance(pack, self.word2index, self.args)
                batch = self.data.DataIterator([instance], self.args).get_batch(0)
                _, sentence_tokens, lengths, masks, _, _, _ = batch
                grid = torch.argmax(self.model(sentence_tokens, lengths, masks)[-1], dim=3)
                padded = torch.zeros(1, self.args.max_sequence_len, self.args.max_sequence_len)
                padded[:, :grid.shape[1], :grid.shape[1]] = grid
                triplets = self.utils.predicted_tuples(self.args, padded.tolist(), lengths.tolist())[0]
            else:
                instance = self.data.Instance(self.tokenizer, pack, self.args)
                batch = self.data.DataIterator([instance], self.args).get_batch(0)
                _, bert_tokens, lengths, masks, sens_lens, token_ranges, _, tags = batch
                grid = torch.argmax(self.model(bert_tokens, masks), dim=3)
                metric = self.utils.Metric(self.args, grid.tolist(), tags.tolist(), lengths.tolist(),
                                           sens_lens, token_ranges, ignore_index=-1)
                triplets = metric.predicted_tuples()[0]
        result = [(' '.join(tokens[al:ar + 1]), ' '.join(tokens[pl:pr + 1]), SENTIMENT[s])
                  for al, ar, pl, pr, s in triplets]
        return result, unknown


def show(predictor, sentence):
    tokens = tokenize(sentence)
    if not tokens:
        return
    if len(tokens) > predictor.args.max_sequence_len - 2:
        print('  câu quá dài (tối đa khoảng {} từ)'.format(predictor.args.max_sequence_len - 2))
        return
    triplets, unknown = predictor.predict(tokens)
    print('  câu đã tách: ' + ' '.join(tokens))
    if unknown:
        print('  từ không có trong từ điển embedding: ' + ', '.join(unknown))
    if not triplets:
        print('  không tìm thấy bộ ba nào')
    for aspect, opinion, sentiment in triplets:
        print('  ({}, {}, {})'.format(aspect, opinion, sentiment))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dự đoán bộ ba (khía cạnh, ý kiến, cảm xúc) bằng GTS.')
    parser.add_argument('model', choices=sorted(CODE))
    parser.add_argument('tap', choices=['14lap', '14res', '15res', '16res'],
                        help='checkpoint huấn luyện trên tập nào')
    parser.add_argument('sentences', nargs='*', help='câu tiếng Anh; bỏ trống để nhập từng câu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ckpt_dir', default=None)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    ckpt_dir = args.ckpt_dir or os.path.join(ROOT, 'checkpoints', args.model)
    predictor = Predictor(args.model, args.tap, args.seed, ckpt_dir, args.device)

    if args.sentences:
        for sentence in args.sentences:
            print(sentence)
            show(predictor, sentence)
    else:
        print('Nhập một câu tiếng Anh rồi Enter (Enter trống để thoát).')
        while True:
            try:
                sentence = input('> ').strip()
            except EOFError:
                break
            if not sentence:
                break
            show(predictor, sentence)

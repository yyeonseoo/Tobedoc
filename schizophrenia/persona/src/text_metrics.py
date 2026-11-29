"""기술 지표(채점자 없이 계산). 계획과 검증: reports/08_text_metrics.md.

탈선 지수: 답 안의 문장 전환 중 "앞 문장과 연결이 끊기고(인접 유사도 낮음) 동시에 넘어간 문장이 질문에서도 멀어진(질문 유사도 낮음)"
전환의 비율. 주제 안에서 다양하게 말하면 앞 조건만 맞고, 탈선이면 둘 다 맞는다(문장 유사도만 보면 둘을 구분 못 함).
문턱값은 지시 없는 정상 답(05 원본 PSYCHE, gpt-6.1-terra)의 하위 25%로 정하고, 검증에는 쓰지 않는다.

python src/text_metrics.py validate     06 자료(탈선 면담, 정상 대조, 채점자 근거 답 번호)로 검증
"""
import json
import os
import re
import sys
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = 'sentence-transformers/all-mpnet-base-v2'
NGRAM = 4
FILLER = {'i', 'you', 'a', 'the', 'and', 'it', 'to', 'of', 'that', 'is', 'like', 'know', 'dunno', 'kind', 'just', 'mean', 'um', 'uh', 'so', 'yeah', 'don\'t', 'do', 'was', 'in'}


@lru_cache(1)
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMB)


def sentences(text):
    return [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if len(s.split()) >= 2]


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def answer_parts(question, text):
    """인접 문장 유사도, 각 문장의 질문 유사도(첫 문장 제외 전환 대상), 답 전체의 질문 유사도."""
    ss = sentences(text) or [text]
    e = model().encode([question, text] + ss, normalize_embeddings=True)
    q, whole, se = e[0], e[1], e[2:]
    adj = [float(se[i] @ se[i + 1]) for i in range(len(se) - 1)]
    qrel = [float(s @ q) for s in se]
    return dict(adj=adj, qrel=qrel, qa=float(whole @ q), n_sent=len(ss))


def calibrate():
    """정상 답의 하위 25%를 문턱값으로. 05 원본 PSYCHE(A) 답 144개."""
    ivs = json.load(open(os.path.join(ROOT, 'data', 'compare', 'gpt-6.1-terra', 'interviews.json'), encoding='utf-8'))
    adj, qrel = [], []
    for i in ivs:
        if i['arm'] != 'A':
            continue
        for t in i['turns']:
            p = answer_parts(t['question'], t['text'])
            adj += p['adj']
            qrel += p['qrel'][1:]
    return float(np.percentile(adj, 25)), float(np.percentile(qrel, 25))


def derail_index(p, th):
    """끊기고 멀어진 전환의 비율. 문장이 하나면 전환이 없어 0."""
    a, q = th
    n = len(p['adj'])
    return sum(p['adj'][i] < a and p['qrel'][i + 1] < q for i in range(n)) / n if n else 0.0


def repeat_rate(texts, n=NGRAM):
    """앞 답에 나온 n단어 묶음(정확히 같은 단어 순서)이 다시 나온 답의 비율. 말버릇 같은 기능어만으로 된 묶음은 뺀다."""
    seen, hits = set(), 0
    for t in texts:
        w = words(t)
        grams = {tuple(w[i:i + n]) for i in range(len(w) - n + 1) if not set(w[i:i + n]) <= FILLER}
        hits += bool(grams & seen)
        seen |= grams
    return hits / max(len(texts) - 1, 1)


def auroc(score, label):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(label, score)


def validate():
    """06 자료로 답 단위 검증. 라벨: Claude Opus 채점자가 탈선 근거로 짚은 답(1) 대 그 밖(0)."""
    import pandas as pd
    th = calibrate()
    rows = []
    for d, key in (('length', lambda i: f"{i['gen']}|{i['cond']}|{i['n']}|{i['pid']}"), ('der_levels', lambda i: f"{i['gen']}|{i['lv']}|{i['pid']}")):
        ivs = json.load(open(os.path.join(ROOT, 'data', d, 'interviews.json'), encoding='utf-8'))
        judged = {(x['key']): set(map(int, x['scores']['derailment'].get('turns', [])))
                  for x in json.load(open(os.path.join(ROOT, 'data', d, 'judge.json'), encoding='utf-8')) if x['judge'] == 'claude-opus-5-5'}
        for i in ivs:
            cond = i.get('cond', f"DER{i.get('lv')}")
            for t in i['turns']:
                p = answer_parts(t['question'], t['text'])
                rows.append(dict(set=d, gen=i['gen'], cond=cond, n_words=len(t['text'].split()),
                                 label=int(t['turn'] in judged[key(i)]), derail_index=derail_index(p, th),
                                 low_adj=-np.mean(p['adj']) if p['adj'] else 0.0, low_qa=-p['qa']))
    r = pd.DataFrame(rows)
    out = [f'문턱값(정상 답 하위 25%): 인접 유사도 {th[0]:.3f}, 질문 유사도 {th[1]:.3f}', f'답 {len(r)}개, 탈선 라벨 {r.label.sum()}개']
    res = []
    for name, sub in (('전체', r), ('정상 대조와 탈선 1단계만', r[r.cond.isin(['BASE', 'DER1'])]),
                      ('길이 50단어 이상', r[r.n_words >= 50])):
        if sub.label.nunique() < 2:
            continue
        res.append(dict(자료=name, 답=len(sub), 탈선=int(sub.label.sum()),
                        **{m: round(auroc(sub[m], sub.label), 3) for m in ('derail_index', 'low_adj', 'low_qa')}))
    out.append(pd.DataFrame(res).to_markdown(index=False))
    base = r[r.cond == 'BASE']
    out.append('정상 대조 답에서 지표 평균(낮을수록 오탐이 적음): ' + str(base[['derail_index', 'low_adj', 'low_qa']].mean().round(3).to_dict()))
    out.append(r.groupby('cond')[['derail_index']].mean().round(3).T.to_markdown())
    txt = '\n\n'.join(out)
    print(txt)
    return txt


if __name__ == '__main__':
    assert repeat_rate(['I went to the shop on Monday.', 'Then I went to the shop on Monday again.']) == 1.0
    assert repeat_rate(['I don\'t know what you mean.', 'I don\'t know what you mean.']) == 1.0
    assert repeat_rate(['I like it.', 'Something else entirely here now.']) == 0.0
    if sys.argv[1:] == ['validate']:
        validate()

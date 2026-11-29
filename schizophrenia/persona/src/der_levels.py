"""탈선 단계 문구를 원본 TLC 빈도(면담 중 횟수)에 맞춘 확인 실험. 계획과 결과: reports/06_length_cutoff.md 2단계.

python src/der_levels.py gen [POV]    탈선 1, 2, 3단계 x P4~P6 x 생성 모델 2개 = 면담 18개  -> data/der_levels/interviews.json
python src/der_levels.py judge   원본 TLC(면담 단위), Claude Opus와 GPT Sol                -> data/der_levels/judge.json
python src/der_levels.py eval
"""
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import length_cutoff as lc
from patient_model import DER_LENGTH, DER_LEVELS, POV_LEVELS, system_prompt
from tlc import ORIG_RANGE, ORIG_RUBRIC, interview_text

SYM = sys.argv[2] if len(sys.argv) > 2 else 'DER'  # DER(06 2단계), POV(06 3단계), POVR(3단계 수정 확인, 2단계만)
ITEM = {'DER': 'derailment', 'POV': 'poverty_of_speech', 'POVR': 'poverty_of_speech'}[SYM]
OUT = os.path.join(lc.ROOT, 'data', {'DER': 'der_levels', 'POV': 'pov_levels', 'POVR': 'pov_levels_rev'}[SYM])
LEVELS = (2,) if SYM == 'POVR' else (1, 2, 3)
# 3단계 수정 확인: 원문 2점의 두 조건(많은 답이 한 단어나 아주 짧음, 일부 답은 덧붙이지 않음)을 그대로 넣은 문구
POV2_REV = ('- poverty of speech: many of your replies are a single word or only a few words ("Yeah." "Not really." "Last week."), '
            'and in some of your other replies you leave out details you would normally add, so the reply says less than the '
            'question invites. You do not add detail unless you are asked again.')
lc.OUT = OUT  # 비용 기록도 이 폴더에
lc.CLAUDE_CAP, lc.GPT_CAP = {'DER': (7.5 - 4.15, 4.0 - 1.22), 'POV': (2.0, 1.0), 'POVR': (1.0, 0.5)}[SYM]  # 실험별 상한


def prompt(mfc, lv):
    """여기서 확인한 단계 문구와 길이 줄(DER_LEVELS, DER_LENGTH)은 이제 최종 모델 기본값이다."""
    if SYM == 'POVR':
        s = system_prompt(mfc, {'POV': lv})
        assert s.count(POV_LEVELS[2]) == 1
        return s.replace(POV_LEVELS[2], POV2_REV)
    return system_prompt(mfc, {SYM: lv})


def gen():
    os.makedirs(OUT, exist_ok=True)
    mfcs = json.load(open(os.path.join(lc.ROOT, 'data', 'archive', 'patients', 'mfc.json'), encoding='utf-8'))
    ip = os.path.join(OUT, 'interviews.json')
    ivs, m = lc.load(ip, []), lc.Models()
    done = {(i['gen'], i['lv'], i['pid']) for i in ivs}
    jobs = [(g, lv, p) for g in lc.GENS for lv in LEVELS for p in lc.PATIENTS if (g, lv, p) not in done]

    def one(job):
        g, lv, p = job
        system, msgs, turns = prompt(mfcs[p], lv), [], []
        for k, q in enumerate(lc.QUESTIONS):
            msgs.append({'role': 'user', 'content': q})
            a = m(g, system, msgs)
            msgs.append({'role': 'assistant', 'content': a})
            turns.append({'turn': k + 1, 'question': q, 'text': a})
        with lc.LOCK:
            ivs.append(dict(gen=g, lv=lv, pid=p, turns=turns))
            json.dump(ivs, open(ip, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print(g, lv, p, [len(t['text'].split()) for t in turns], f'gpt ${m.gb.spent:.2f} claude ${m.cb.spent:.2f}', flush=True)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, jobs))


def judge():
    ivs = lc.load(os.path.join(OUT, 'interviews.json'), [])
    random.Random(71).shuffle(ivs)
    jp = os.path.join(OUT, 'judge.json')
    res, m = lc.load(jp, []), lc.Models()
    key = lambda i: f"{i['gen']}|{i['lv']}|{i['pid']}"
    done = {(r['judge'], r['key']) for r in res}

    def one(job):
        j, i = job
        out = m(j, ORIG_RUBRIC, [{'role': 'user', 'content': interview_text(i['turns'])}], 3000)
        d = json.loads(re.search(r'\{.*\}', out, re.S).group(0))
        sc = {k: d[k] for k in ORIG_RANGE}
        assert all(0 <= int(v['score']) <= ORIG_RANGE[k] for k, v in sc.items()), sc
        with lc.LOCK:
            res.append(dict(judge=j, key=key(i), scores=sc))
            json.dump(res, open(jp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    jobs = [(j, i) for j in lc.JUDGES for i in ivs if (j, key(i)) not in done]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))
    print('judged', len(jobs), f'gpt ${m.gb.spent:.2f} claude ${m.cb.spent:.2f}')


def evaluate():
    import pandas as pd
    r = pd.DataFrame([dict(judge=x['judge'], key=x['key'], der=int(x['scores'][ITEM]['score']),
                           n_turns=len(x['scores'][ITEM].get('turns', [])),
                           other=max(int(v['score']) for k, v in x['scores'].items() if k != ITEM))
                      for x in lc.load(os.path.join(OUT, 'judge.json'), [])])
    r[['gen', 'lv', 'pid']] = r.key.str.split('|', expand=True)
    p = r.groupby(['gen', 'lv', 'pid']).der.mean().rename('der').reset_index()
    out = []
    for g, x in p.groupby('gen'):
        two = x[x.lv == '2']
        hit = int(((two.der >= 1.5) & (two.der < 2.5)).sum())
        means = x.groupby('lv').der.mean()
        order = bool(means['1'] < means['2'] < means['3']) if len(means) == 3 else None
        out.append(f'### 생성 {g}\n\n' + x.pivot(index='pid', columns='lv', values='der').to_markdown()
                   + f'\n\n단계별 평균: {means.round(2).to_dict()}\n\n2단계 도달(1.5 이상 2.5 미만) 환자 {hit}/3 -> {"통과" if hit >= 2 else "미달"}, '
                   + f'단계 순서 1 < 2 < 3: {"해당 없음" if order is None else "맞음" if order else "틀림"}')
    out.append(f'### 채점자별 {ITEM} 점수 평균\n\n' + r.pivot_table(index=['gen', 'lv'], columns='judge', values='der', aggfunc='mean').round(2).to_markdown())
    out.append(f'### 채점자가 {ITEM} 근거로 짚은 답 수 평균\n\n' + r.pivot_table(index=['gen', 'lv'], columns='judge', values='n_turns', aggfunc='mean').round(1).to_markdown())
    out.append('### 목표 외 항목 최고점 평균\n\n' + r.pivot_table(index=['gen', 'lv'], columns='judge', values='other', aggfunc='mean').round(2).to_markdown())
    txt = '\n\n'.join(out)
    print(txt)
    return txt


if __name__ == '__main__':
    mf = json.load(open(os.path.join(lc.ROOT, 'data', 'archive', 'patients', 'mfc.json'), encoding='utf-8'))['P4']
    for lv in LEVELS:
        s = prompt(mf, lv)
        assert {'DER': DER_LEVELS[lv] in s and DER_LENGTH in s, 'POV': POV_LEVELS[lv] in s and 'derailment' not in s, 'POVR': POV2_REV in s}[SYM]
    {'gen': gen, 'judge': judge, 'eval': evaluate}[sys.argv[1]]()

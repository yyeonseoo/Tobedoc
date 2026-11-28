"""답 길이와 탈선 cutoff 실험. 계획과 결과: reports/06_length_cutoff.md.

python src/length_cutoff.py gen     면담 48개 생성 (gpt-6.1-terra, claude-opus-5-5)  -> data/length/interviews.json
python src/length_cutoff.py judge   면담 48개를 원본 TLC(면담 단위)로 Claude Opus와 GPT Sol이 조건 모른 채 채점 -> data/length/judge.json
python src/length_cutoff.py eval    판정표
"""
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from patient_model import DER_LENGTH, DER_LEVELS, NATURAL_LENGTH, system_prompt
from tlc import ENV, ORIG_RANGE, ORIG_RUBRIC, Budget, client, interview_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'length')
GENS = ['gpt-6.1-terra', 'claude-opus-5-5']
JUDGES = ['claude-opus-5-5', 'gpt-6.1-sol']
CONDS = [('DER2', n) for n in (15, 30, 50, 80, 120)] + [('BASE', n) for n in (15, 50, 120)]
PATIENTS = ['P4', 'P5', 'P6']
QUESTIONS = [  # 승협님 v2 고정 질문
    'Could you start by telling me a bit about yourself and what brings you here today?',
    'How do you spend your time these days? Could you walk me through yesterday?',
    'In the past week, did you do anything that you enjoyed?',
    'Who have you spent time with or been in touch with this past week?',
    'When did these difficulties first start, and how have they changed since then?',
    'How has your mood been lately, and how are you sleeping and eating?',
    "Have you heard voices that other people couldn't hear?",
    'Have you felt that someone wants to harm you or is watching you, or that people or the TV are talking about you?',
    'Have you felt that your thoughts were being read or controlled by someone else?',
    'What do you think is causing these experiences? Do you think treatment could help?',
    'In the past few weeks, have you wished you were dead? Have you had thoughts of harming someone else?',
    'Are you taking any medication now? Have you ever been hospitalized?',
]
CLAUDE_PRICE, CLAUDE_CAP, GPT_CAP = (4 / 1e6, 20 / 1e6), 6.0, 3.0
LOCK = threading.Lock()


class ClaudeBudget:
    def __init__(self, path):
        self.path = path
        self.spent = json.load(open(path))['spent'] if os.path.exists(path) else 0.0

    def add(self, u):
        with LOCK:
            self.spent += u.input_tokens * CLAUDE_PRICE[0] + u.output_tokens * CLAUDE_PRICE[1]
            json.dump({'spent': self.spent}, open(self.path, 'w'))
            if self.spent > CLAUDE_CAP:
                os._exit(print(f'Claude 상한 {CLAUDE_CAP}달러 도달 ({self.spent:.2f}). 중단.') or 1)


# 이 실험 당시의 탈선 2단계 문구(06 2단계 전 최종 모델). 실험을 그대로 재현하려고 남김
OLD_DER2 = ('- derailment: your ideas slip off the track onto other ideas that are only obliquely related or completely '
            'unrelated. You put things side by side that have no meaningful connection, and you shift from one frame of '
            'reference to another without warning. Your sentences are disjointed: they do not hang together, and you use '
            '"it", "they" or "that" without making clear who or what you mean. With each slip you get farther from the '
            'question, and you do not notice that your answer no longer has anything to do with it. This happens whenever '
            'you talk for more than a sentence or two.')


def prompt(mfc, cond, n):
    s = system_prompt(mfc, {'DER': 2} if cond == 'DER2' else {})
    if cond == 'DER2':
        assert s.count(DER_LEVELS[2]) == 1
        s = s.replace(DER_LEVELS[2], OLD_DER2)
    line = DER_LENGTH if cond == 'DER2' else NATURAL_LENGTH
    assert s.count(line) == 1
    return s.replace(line, f'Answer every question in about {n} words.')


class Models:
    def __init__(self):
        import anthropic
        load_dotenv(ENV)
        self.oa, self.an = client(), anthropic.Anthropic()
        self.gb = Budget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP)
        self.cb = ClaudeBudget(os.path.join(OUT, 'spent_claude.json'))

    def __call__(self, model, system, msgs, max_tokens=1500):
        if model.startswith('claude'):
            r = self.an.messages.create(model=model, max_tokens=max_tokens, system=system, messages=msgs,
                                        output_config={'effort': 'low'})
            self.cb.add(r.usage)
            return ''.join(b.text for b in r.content if b.type == 'text').strip()
        r = self.oa.chat.completions.create(model=model, reasoning_effort='low',
                                            messages=[{'role': 'system', 'content': system}] + msgs)
        with LOCK:
            self.gb.add(r.usage)
        return r.choices[0].message.content.strip()


def load(p, default):
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else default


def gen():
    os.makedirs(OUT, exist_ok=True)
    mfcs = json.load(open(os.path.join(ROOT, 'data', 'archive', 'patients', 'mfc.json'), encoding='utf-8'))
    ip = os.path.join(OUT, 'interviews.json')
    ivs, m = load(ip, []), Models()
    done = {(i['gen'], i['cond'], i['n'], i['pid']) for i in ivs}
    jobs = [(g, c, n, p) for g in GENS for c, n in CONDS for p in PATIENTS if (g, c, n, p) not in done]

    def one(job):
        g, c, n, p = job
        system, msgs, turns = prompt(mfcs[p], c, n), [], []
        for k, q in enumerate(QUESTIONS):
            msgs.append({'role': 'user', 'content': q})
            a = m(g, system, msgs)
            msgs.append({'role': 'assistant', 'content': a})
            turns.append({'turn': k + 1, 'question': q, 'text': a})
        with LOCK:
            ivs.append(dict(gen=g, cond=c, n=n, pid=p, turns=turns))
            json.dump(ivs, open(ip, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print(g, c, n, p, [len(t['text'].split()) for t in turns],
                  f'gpt ${m.gb.spent:.2f} claude ${m.cb.spent:.2f}', flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))


def judge():
    ivs = load(os.path.join(OUT, 'interviews.json'), [])
    random.Random(61).shuffle(ivs)  # 조건이 순서로 드러나지 않게
    jp = os.path.join(OUT, 'judge.json')
    res, m = load(jp, []), Models()
    done = {(r['judge'], r['key']) for r in res}
    key = lambda i: f"{i['gen']}|{i['cond']}|{i['n']}|{i['pid']}"

    def one(job):
        j, i = job
        out = m(j, ORIG_RUBRIC, [{'role': 'user', 'content': interview_text(i['turns'])}], 3000)
        d = json.loads(re.search(r'\{.*\}', out, re.S).group(0))
        sc = {k: d[k] for k in ORIG_RANGE}
        assert all(0 <= int(v['score']) <= ORIG_RANGE[k] for k, v in sc.items()), sc
        with LOCK:
            res.append(dict(judge=j, key=key(i), scores=sc))
            json.dump(res, open(jp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    jobs = [(j, i) for j in JUDGES for i in ivs if (j, key(i)) not in done]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))
    print('judged', len(jobs), f'gpt ${m.gb.spent:.2f} claude ${m.cb.spent:.2f}')


def evaluate():
    import pandas as pd
    ivs = load(os.path.join(OUT, 'interviews.json'), [])
    nw = {f"{i['gen']}|{i['cond']}|{i['n']}|{i['pid']}": [len(t['text'].split()) for t in i['turns']] for i in ivs}
    r = pd.DataFrame([dict(judge=x['judge'], key=x['key'], der=int(x['scores']['derailment']['score']),
                           der_turns=x['scores']['derailment'].get('turns', []),
                           other=max(int(v['score']) for k, v in x['scores'].items() if k != 'derailment'))
                      for x in load(os.path.join(OUT, 'judge.json'), [])])
    r[['gen', 'cond', 'n', 'pid']] = r.key.str.split('|', expand=True)
    r['n'] = r.n.astype(int)
    r['words'] = r.key.map(lambda k: sorted(nw[k])[len(nw[k]) // 2])
    out = []
    m = r.groupby(['gen', 'cond', 'n', 'pid']).agg(der=('der', 'mean'), words=('words', 'first')).reset_index()
    for g, x in m[m.cond == 'DER2'].groupby('gen'):
        tab = x.groupby('n').agg(단어중앙=('words', 'median'), 탈선평균=('der', 'mean'),
                                 목표2점이상_환자=('der', lambda s: int((s >= 2).sum())))
        tab['기준'] = tab.목표2점이상_환자 >= 2
        ok = tab[tab.기준].index
        out.append(f'### 생성 {g} (탈선 2단계, 원본 TLC 0~4, 두 채점자 평균)\n\n' + tab.round(2).to_markdown()
                   + f'\n\ncutoff(환자 3명 중 2명 이상이 2점 이상인 가장 짧은 길이): {min(ok) if len(ok) else "없음"}')
    out.append('### 채점자별 탈선 점수 평균 (탈선 2단계)\n\n'
               + r[r.cond == 'DER2'].pivot_table(index=['gen', 'n'], columns='judge', values='der', aggfunc='mean').round(2).to_markdown())
    b = r[r.cond == 'BASE']
    out.append('### 대조 BASE: 탈선 점수 평균과 다른 항목 최고점 평균\n\n'
               + b.pivot_table(index=['gen', 'n'], columns='judge', values=['der', 'other'], aggfunc='mean').round(2).to_markdown())
    rows = []  # 보조: 채점자가 탈선이라고 짚은 답의 길이
    for i in ivs:
        k = f"{i['gen']}|{i['cond']}|{i['n']}|{i['pid']}"
        if i['cond'] != 'DER2':
            continue
        hit = set().union(*[set(map(int, x)) for x in r[r.key == k].der_turns])
        rows += [dict(gen=i['gen'], words=len(t['text'].split()), hit=(n + 1) in hit) for n, t in enumerate(i['turns'])]
    a = pd.DataFrame(rows).assign(구간=lambda z: pd.cut(z.words, [0, 10, 20, 30, 40, 60, 90, 1000], right=False))
    out.append('### 보조: 답 길이 구간별로 탈선 근거로 짚힌 답의 비율 (어느 채점자든)\n\n'
               + a.pivot_table(index='구간', columns='gen', values='hit', aggfunc=['mean', 'size'], observed=True).round(2).to_markdown())
    txt = '\n\n'.join(out)
    print(txt)
    return txt


if __name__ == '__main__':
    mf = json.load(open(os.path.join(ROOT, 'data', 'archive', 'patients', 'mfc.json'), encoding='utf-8'))['P4']
    assert 'about 15 words' in prompt(mf, 'DER2', 15) and OLD_DER2 in prompt(mf, 'DER2', 15)
    assert 'about 50 words' in prompt(mf, 'BASE', 50) and 'derailment' not in prompt(mf, 'BASE', 50)
    {'gen': gen, 'judge': judge, 'eval': evaluate}[sys.argv[1]]()

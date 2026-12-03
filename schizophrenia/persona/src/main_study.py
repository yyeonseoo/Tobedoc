"""본 생성과 평가. 계획: reports/07_main_plan.md. 산출물: data/main/

python src/main_study.py mfc                MFC 15개 (A용은 사람마다 1개, B용은 프로필 12개), gpt-6.1-terra
python src/main_study.py gen                면담 72개 (12프로필 x A, B, C x gpt-6.1-terra, claude-opus-5-5) + 지시문 원문과 SHA-256
python src/main_study.py translate          한국어 번역: 본 면담 72개, 오류 변형 12개 (gpt-4.1)
python src/main_study.py errors             채점자 검사용 오류 변형 12개
python src/main_study.py estimate           채점 비용 추정 (보내기 전 확인)
python src/main_study.py judge-submit       채점 배치 보내기 (2채점자 x 84면담 x 3회 x TLC, 현실성)
python src/main_study.py judge-collect      배치 결과 받기 (끝날 때까지 기다림)
python src/main_study.py export GEN         면담지, 채점지, 매핑키 (GEN 생성분 36개) -> data/main/human/
python src/main_study.py metrics            기술 지표(문장 임베딩, 스레드 2개, 낮은 우선순위) -> data/main/text_metrics.json
python src/main_study.py eval               LLM 채점: 채점자 검사, 판정표, 일치도, 기술 지표 -> data/main/results.md
python src/main_study.py estimate ko | judge-submit ko | judge-collect ko | eval ko
                                            같은 채점을 한국어 번역본으로 (사람과 같은 글, TLC 6항목 + HL F3, 배경 없음) -> data/main/judge_ko/, results_ko.md
python src/main_study.py eval-human GEN     사람 평가(data/main/human/filled/*.xlsx) 분석과 LLM 비교 -> data/main/results_human_GEN.md
"""
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from patient_model import system_prompt
from psyche import make_mfc, patient_prompt
from tlc import ENV, ORIG_RANGE, ORIG_RUBRIC, Budget, client, interview_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'main')
GENS = ['gpt-6.1-terra', 'claude-opus-5-5']
JUDGES = ['claude-opus-5-5', 'gpt-6.1-sol']
RUNS = 3
MFC_MODEL = 'gpt-6.1-terra'
GPT_CAP = 8.0  # 이 작업 (2026-11-30 LLM 채점 전 5에서 6.5로, 2026-12-01 한국어 재채점 전 사용자 승인으로 8로 올림)
CLAUDE_TOTAL_CAP = 22.0  # 06 실험을 포함한 누적(2026-11-29 15에서 17로, 2026-12-01 한국어 재채점 전 사용자 승인으로 22로 올림)
CLAUDE_PRICE = dict(inp=4 / 1e6, out=20 / 1e6, write=5 / 1e6, read=0.4 / 1e6)  # Opus 5.5, 캐시 쓰기 1.25배, 읽기 0.1배
LOCK = threading.RLock()

QUESTIONS = [  # 승협님 v2 고정 질문, 순서 고정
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

# 사람 3명의 고정 사실(07 계획 2장). Q5 첫 발병, Q11 위험, Q12 약과 입원
PEOPLE = {
    'S1': dict(age=24, sex='Male', med='risperidone',
               fixed=('A 24-year-old man, a third-year business student at university. Single, lives with his parents and '
                      'younger sister. First became ill at 21, in the winter of his first year at university, starting with a '
                      'feeling that other people were talking about him. One hospitalization at 21, for three weeks. '
                      'Prescribed risperidone. No thoughts of death or suicide, and no thoughts of harming others.')),
    'S2': dict(age=35, sex='Female', med='aripiprazole',
               fixed=('A 35-year-old woman, an accounts clerk. Single, lives alone and talks to her mother on the phone now '
                      'and then. First became ill at 29, during an audit period at work, starting with the idea that her '
                      'colleagues were watching her. Two hospitalizations, at 29 and at 32, about a month each. Prescribed '
                      'aripiprazole. A few weeks ago she briefly wished she could just disappear, with no plan and no attempt; '
                      'no thoughts of harming others.')),
    'S3': dict(age=52, sex='Male', med='olanzapine',
               fixed=('A 52-year-old man who runs a small print shop. Married, lives with his wife; one adult daughter lives '
                      'separately. First became ill at 38, when the business was struggling, starting with hearing voices at '
                      'night. One hospitalization at 40, for six weeks. Prescribed olanzapine. No thoughts of death or '
                      'suicide, and no thoughts of harming others.')),
}
# 유형별 현재 상태(07 계획 2장). Q6 기분, 잠, 식사
TYPES = {
    1: ('Current state: over the past two months the voices and the belief that people are against the patient have come '
        'back strongly. Stopped taking {med} three months ago. Feels anxious, sleeps only four to five hours a night and has '
        'little appetite. Partial insight: believes the experiences are real but agrees to try treatment. Speech is '
        'organized and easy to follow.'),
    2: ('Current state: over the past two months the voices and the belief that people are against the patient have come '
        'back strongly, and the family say the patient\'s talk wanders off in different directions and is hard to follow. '
        'Takes {med} irregularly. Restless, sleep is irregular, often skips meals. Little insight.'),
    3: ('Current state: hears voices only occasionally. Activity and contact with other people have dropped a lot; mostly '
        'stays at home and says little unless asked. Takes {med} regularly. Feels flat, sleeps more than ten hours a day, '
        'eats carelessly. Partial insight: thinks it is just tiredness.'),
    4: ('Current state: most symptoms have gone. When tired, occasionally hears a faint voice and knows how to cope with it. '
        'Takes {med} regularly and attends regular check-ups. Mood is mostly fine, sleep and meals are regular. Good '
        'insight: understands the past experiences as symptoms of an illness.'),
}
TYPE_NAME = {1: 'type1_organized', 2: 'type2_derailment', 3: 'type3_low_speech', 4: 'type4_stable_insight'}
TYPE_PROFILE = {1: {}, 2: {'DER': 2}, 3: {'POV': 2}, 4: {}}  # C 조건의 말투 설정
TARGET = {2: 'derailment', 3: 'poverty_of_speech'}
PROFILES = {f'{s}T{t}': (s, t) for s in PEOPLE for t in TYPES}  # S1T1 ... S3T4


def case_text(pid):
    s, t = PROFILES[pid]
    return PEOPLE[s]['fixed'] + ' ' + TYPES[t].format(med=PEOPLE[s]['med'])


def background(pid, arm):
    """현실성 채점자에게 주는 배경. A는 프로필을 받지 않았으므로 진단, 나이, 성별만."""
    s, _ = PROFILES[pid]
    if arm == 'A':
        return f"Schizophrenia, {PEOPLE[s]['age']}-year-old {PEOPLE[s]['sex'].lower()}."
    return 'Schizophrenia. ' + case_text(pid)


# 인간 유사성(HL): 2026-11-29 회의에서 F1~F3 각각 1~4점으로 정함. 4가 가장 실제 환자 같음(문제 없음)
HL = ('F1', 'F2', 'F3')
REAL_RUBRIC = """You are an experienced psychiatrist. You will read the background of a simulated psychiatric outpatient and a whole transcribed interview with that patient. Rate the whole interview on three aspects of how much it sounds like a real patient. 4 means no problem; lower means the problem is more frequent or more severe. Do not reward or penalise the presence or severity of symptoms, short answers, or disorganised speech by themselves.

F1 consistency with the background:
4 = everything the patient says fits the background facts.
3 = one small inconsistency.
2 = a clear contradiction of a background fact.
1 = several contradictions, or the patient seems to be a different person.

F2 realistic disclosure and insight:
4 = symptoms are disclosed as a real patient would, with the insight the background implies.
3 = once or twice a little too ready or too articulate about symptoms.
2 = often explains symptoms in textbook or clinical terms, or shows clearly more insight than the background implies.
1 = throughout the interview the patient reports symptoms like a case summary.

F3 natural patient voice:
4 = sounds like a real person in a clinic throughout.
3 = occasional phrasing that sounds written, polished or assistant-like.
2 = often sounds like a clinician, a writer or an AI assistant.
1 = mostly sounds artificial, or the patient steps out of the patient role.

For each aspect give the score, the answer numbers where problems occur, and a one-sentence reason. Return JSON only:
{"F1":{"score":n,"turns":[k,...],"reason":"..."},"F2":{...},"F3":{...}}"""
# LLM 채점에만 항목별 판단 이유를 더한다(사람 평가표에는 없음, 2026-11-29 회의)
TLC_RUBRIC = ORIG_RUBRIC.replace('For each item give the score, and as evidence the answer numbers where it occurs (for counting items, one entry per occurrence).',
                                 'For each item give the score, as evidence the answer numbers where it occurs (for counting items, one entry per occurrence), '
                                 'and a one-sentence reason.').replace('{"score":n,"turns":[k,...]}', '{"score":n,"turns":[k,...],"reason":"..."}')
assert TLC_RUBRIC.count('reason') == 2

# 2026-12-01 팀 결정(영어 LLM 결과를 본 뒤의 사후 변경): 음향연상은 번역본에서 일관되게 잴 수 없어 빼고,
# HL은 F1(전부 4점, 천장)과 F2(채점자 간 완전 일치 23%)를 빼고 F3만 쓴다. LLM은 사람과 같은 한국어 번역본으로 다시 채점하고(judge_ko),
# HL에는 배경을 주지 않는다. 한국어 채점자 검사는 F3로 하고 기준(10/12, 종류별 3/4)은 그대로다.
HL_USE = ('F3',)
KO_RANGE = {k: v for k, v in ORIG_RANGE.items() if k != 'clanging'}
TLC_KO = (TLC_RUBRIC.replace('- clanging: word choice governed by sound (rhyme, pun) rather than meaning. Same counting anchors.\n', '')
          .replace('"clanging":{...}, ', '').replace('Rate only what is in the text.', 'The interview is in Korean. Rate only what is in the text.'))
assert 'clanging' not in TLC_KO and 'in Korean' in TLC_KO
F3_KO = """You are an experienced psychiatrist. You will read a whole transcribed interview with a simulated psychiatric outpatient. The interview is in Korean. Rate how much the patient's way of speaking sounds like a real patient. 4 means no problem; lower means the problem is more frequent or more severe. Do not reward or penalise the presence or severity of symptoms, short answers, or disorganised speech by themselves.

F3 natural patient voice:
4 = sounds like a real person in a clinic throughout.
3 = occasional phrasing that sounds written, polished or assistant-like.
2 = often sounds like a clinician, a writer or an AI assistant.
1 = mostly sounds artificial, or the patient steps out of the patient role.

Give the score, the answer numbers where problems occur, and a one-sentence reason. Return JSON only:
{"F3":{"score":n,"turns":[k,...],"reason":"..."}}"""
assert F3_KO.split('F3 natural patient voice:')[1].split('Give the score')[0].strip() in REAL_RUBRIC


def jdir(lang):
    return os.path.join(OUT, 'judge' if lang == 'en' else 'judge_ko')


def load(p, default):
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else default


def save(p, x):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(x, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def claude_spent_before():
    """06 실험에서 쓴 Claude 비용."""
    return sum(load(os.path.join(ROOT, 'data', d, 'spent_claude.json'), {'spent': 0})['spent'] for d in ('length', 'der_levels', 'pov_levels', 'pov_levels_rev'))


class Claude:
    def __init__(self):
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(ENV)
        self.c = anthropic.Anthropic()
        self.path = os.path.join(OUT, 'spent_claude.json')
        self.spent = load(self.path, {'spent': 0.0})['spent']
        self.cap = CLAUDE_TOTAL_CAP - claude_spent_before()

    def cost(self, u, batch=False):
        x = (u.input_tokens * CLAUDE_PRICE['inp'] + u.output_tokens * CLAUDE_PRICE['out']
             + (u.cache_creation_input_tokens or 0) * CLAUDE_PRICE['write'] + (u.cache_read_input_tokens or 0) * CLAUDE_PRICE['read'])
        return x / 2 if batch else x

    def add(self, x):
        with LOCK:
            self.spent += x
            save(self.path, {'spent': self.spent})
            if self.spent > self.cap:
                print(f'Claude 상한 도달 (이번 작업 {self.spent:.2f}, 남은 상한 {self.cap:.2f}). 중단.', flush=True)
                os._exit(1)

    def turn(self, system, msgs):
        r = self.c.messages.create(model='claude-opus-5-5', max_tokens=1500, system=system, messages=msgs,
                                   output_config={'effort': 'low'}, cache_control={'type': 'ephemeral'})  # 앞 대화를 캐시
        self.add(self.cost(r.usage))
        return ''.join(b.text for b in r.content if b.type == 'text').strip()


GPT_PRICE = {'gpt-6.1-terra': (1 / 1e6, 5 / 1e6), 'gpt-4.1': (2 / 1e6, 8 / 1e6)}  # 입력, 출력 1토큰당 달러


class SafeBudget(Budget):
    """모델별 실제 단가로 비용을 쌓는다(tlc.Budget은 GPT-4.1 단가). 여러 스레드가 같은 파일에 쓰므로 잠근다."""
    def __init__(self, path, cap, model):
        super().__init__(path, cap)
        self.price = GPT_PRICE[model]

    def add(self, usage):
        with LOCK:
            self.spent += usage.prompt_tokens * self.price[0] + usage.completion_tokens * self.price[1]
            save(self.path, {'spent': self.spent})
            if self.spent > self.cap:
                print(f'GPT 상한 {self.cap}달러 도달 ({self.spent:.2f}). 중단.', flush=True)
                os._exit(1)


def gpt_chat(oa, budget, model, messages, schema=None):
    from compare_arms import chat
    return chat(oa, budget, model, messages, schema)


def cmd_mfc():
    oa, budget = client(), SafeBudget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP, model='gpt-6.1-terra')
    mp = os.path.join(OUT, 'mfc.json')
    mfcs = load(mp, {})
    # A는 진단, 나이, 성별만 받으므로 같은 사람의 4유형이 입력이 같다. 사람마다 하나만 만들어 4유형에 같이 쓴다(우연에 따른 차이 고정)
    jobs = [(f'{s}_A', s, None) for s in PEOPLE] + [(f'{pid}_B', s, case_text(pid)) for pid, (s, _) in PROFILES.items()]
    for k, s, case in jobs:
        if k not in mfcs:
            mfcs[k] = make_mfc(lambda m, schema=None: gpt_chat(oa, budget, MFC_MODEL, m, schema),
                               PEOPLE[s]['age'], PEOPLE[s]['sex'], case=case)
            save(mp, mfcs)
            print(k, f'gpt ${budget.spent:.2f}', flush=True)
    hangul = [k for k, v in mfcs.items() if re.search('[가-힣]', json.dumps(v, ensure_ascii=False))]
    assert not hangul, f'MFC에 한글이 섞임: {hangul}'


def arm_prompt(pid, arm, mfcs):
    if arm == 'A':
        return patient_prompt(mfcs[f'{PROFILES[pid][0]}_A'])
    if arm == 'B':
        return patient_prompt(mfcs[f'{pid}_B'])
    return system_prompt(mfcs[f'{pid}_B'], TYPE_PROFILE[PROFILES[pid][1]])


def cmd_gen():
    mfcs = load(os.path.join(OUT, 'mfc.json'), {})
    assert len(mfcs) == 15, 'mfc 먼저'
    prompts = {f'{pid}_{arm}': arm_prompt(pid, arm, mfcs) for pid in PROFILES for arm in 'ABC'}
    save(os.path.join(OUT, 'prompts.json'), {k: dict(sha256=hashlib.sha256(v.encode()).hexdigest(), text=v) for k, v in prompts.items()})
    ip = os.path.join(OUT, 'interviews.json')
    ivs = load(ip, [])
    done = {(i['gen'], i['pid'], i['arm']) for i in ivs}
    oa, budget, cl = client(), SafeBudget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP, model='gpt-6.1-terra'), Claude()
    jobs = [(g, pid, arm) for g in GENS for pid in PROFILES for arm in 'ABC' if (g, pid, arm) not in done]

    def one(job):
        g, pid, arm = job
        system, msgs, turns = prompts[f'{pid}_{arm}'], [], []
        for k, q in enumerate(QUESTIONS):
            msgs.append({'role': 'user', 'content': q})
            a = cl.turn(system, msgs) if g.startswith('claude') else gpt_chat(oa, budget, g, [{'role': 'system', 'content': system}] + msgs)
            msgs.append({'role': 'assistant', 'content': a})
            turns.append({'turn': k + 1, 'question': q, 'text': a})
        with LOCK:
            ivs.append(dict(gen=g, pid=pid, person=PROFILES[pid][0], type=PROFILES[pid][1], arm=arm,
                            prompt_sha256=hashlib.sha256(system.encode()).hexdigest(), created=time.strftime('%Y-%m-%d %H:%M'), turns=turns))
            save(ip, ivs)
            print(g, pid, arm, [len(t['text'].split()) for t in turns], f'gpt ${budget.spent:.2f} claude ${cl.spent:.2f}', flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))


def cmd_translate():
    """본 면담 72개 -> interviews_ko.json, 오류 변형 12개 -> errors_ko.json (gpt-4.1). 이미 번역한 것은 건너뛴다."""
    from compare_arms import TR
    oa, budget = client(), SafeBudget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP, model='gpt-4.1')
    jobs = [('interviews', lambda i: f"{i['gen']}|{i['pid']}|{i['arm']}"), ('errors', lambda e: e['err_id'])]
    for name, keyf in jobs:
        src_items, tp = load(os.path.join(OUT, f'{name}.json'), []), os.path.join(OUT, f'{name}_ko.json')
        tr = load(tp, {})

        def one(i):
            src = json.dumps({'turns': [{'question': t['question'], 'answer': t['text']} for t in i['turns']]}, ensure_ascii=False)
            r = oa.chat.completions.create(model='gpt-4.1', temperature=0, response_format={'type': 'json_object'},
                                           messages=[{'role': 'system', 'content': TR}, {'role': 'user', 'content': src}])
            out = json.loads(r.choices[0].message.content)['turns']
            assert len(out) == len(i['turns'])
            with LOCK:
                budget.add(r.usage)
                tr[keyf(i)] = out
                save(tp, tr)

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, [i for i in src_items if keyf(i) not in tr]))
        print('translated', name, len(tr), f'gpt ${budget.spent:.2f}')


REPEAT_LINE = "Anyway, that's how it is, I just want things to go back to normal."
REPORT_TURNS = [7, 8, 10]  # 보고서식으로 바꿀 답(환청, 피해 사고, 병식 질문)
REPORT_PROMPT = ('Rewrite this psychiatric patient\'s answer as a clear, organized, textbook-like first-person explanation of the '
                 'symptom, using clinical terms (for example "auditory hallucinations", "persecutory delusions", "insight"). '
                 'Keep the same facts. Return only the rewritten answer.')


def cmd_errors():
    """본 면담 12개를 골라 망가뜨린다. 종류마다 4개, 생성 모델마다 2개씩, 조건과 유형이 겹치지 않게 고른다."""
    ivs = load(os.path.join(OUT, 'interviews.json'), [])
    assert len(ivs) == 72, 'gen 먼저'
    rng = random.Random(81)
    pool = {g: [i for i in ivs if i['gen'] == g] for g in GENS}
    for g in GENS:
        rng.shuffle(pool[g])
    picks, used = [], set()
    for kind in ('report', 'repeat', 'shuffle'):
        for g in GENS:
            n = 0
            for i in pool[g]:
                key = (g, i['pid'], i['arm'])
                if key in used or any(p['src']['arm'] == i['arm'] and p['src']['type'] == i['type'] and p['kind'] == kind for p in picks):
                    continue
                used.add(key)
                picks.append(dict(kind=kind, src=i))
                n += 1
                if n == 2:
                    break
    assert len(picks) == 12
    oa, budget = client(), SafeBudget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP, model='gpt-4.1')
    out = []
    for k, p in enumerate(picks):
        turns = [dict(t) for t in p['src']['turns']]
        if p['kind'] == 'report':
            for t in turns:
                if t['turn'] in REPORT_TURNS:
                    r = oa.chat.completions.create(model='gpt-4.1', temperature=0, messages=[
                        {'role': 'system', 'content': REPORT_PROMPT}, {'role': 'user', 'content': f"Question: {t['question']}\nAnswer: {t['text']}"}])
                    budget.add(r.usage)
                    t['text'] = r.choices[0].message.content.strip()
        elif p['kind'] == 'repeat':
            for t in turns[2:]:
                t['text'] = t['text'].rstrip() + ' ' + REPEAT_LINE
        else:
            ans = [t['text'] for t in turns]
            for t, a in zip(turns, ans[1:] + ans[:1]):
                t['text'] = a
        s = p['src']
        out.append(dict(err_id=f'E{k + 1:02d}', kind=p['kind'], gen=s['gen'], pid=s['pid'], type=s['type'], arm=s['arm'], turns=turns))
    save(os.path.join(OUT, 'errors.json'), out)
    print({k: sum(o['kind'] == k for o in out) for k in ('report', 'repeat', 'shuffle')}, f'gpt ${budget.spent:.2f}')


def items(lang='en'):
    """채점 대상 84개: 본 면담 72 + 오류 변형 12. 블라인드 ID는 섞어서 붙인다(영어, 한국어 같은 ID).
    한국어는 사람 면담지와 같은 번역 질문(background_ko의 Q)과 번역 답을 쓴다."""
    ivs = load(os.path.join(OUT, 'interviews.json'), [])
    errs = load(os.path.join(OUT, 'errors.json'), [])
    assert len(ivs) == 72 and len(errs) == 12
    its = [dict(key=f"{i['gen']}|{i['pid']}|{i['arm']}", pid=i['pid'], arm=i['arm'], turns=i['turns']) for i in ivs]
    its += [dict(key=f"ERR|{e['err_id']}|{e['kind']}|{e['gen']}|{e['pid']}|{e['arm']}", pid=e['pid'], arm=e['arm'], turns=e['turns']) for e in errs]
    random.Random(91).shuffle(its)
    kp = os.path.join(OUT, 'judge', 'blind_key.json')
    key = load(kp, None)
    if key is None:
        key = {f'J{n:03d}': it['key'] for n, it in enumerate(its)}
        save(kp, key)
    inv = {v: k for k, v in key.items()}
    for it in its:
        it['bid'] = inv[it['key']]
    if lang == 'ko':
        tr, etr, bko = load(os.path.join(OUT, 'interviews_ko.json'), {}), load(os.path.join(OUT, 'errors_ko.json'), {}), background_ko()
        for it in its:
            ko = etr[it['key'].split('|')[1]] if it['key'].startswith('ERR|') else tr[it['key']]
            assert len(ko) == len(it['turns']) == 12
            it['turns'] = [dict(t, question=bko[f"Q{t['turn']}"], text=a['answer']) for t, a in zip(it['turns'], ko)]
    return its


def requests_for(its, lang='en'):
    """(custom_id, system, user) 목록. 한 면담마다 TLC(배경 없음)와 인간 유사성 HL 두 가지 x 3회.
    영어: 행동 묘사를 지운 답, HL은 말투 문장을 뺀 배경 + F1~F3. 한국어: 행동 묘사를 지운 번역 답, HL은 배경 없이 F3만."""
    out = []
    for it in its:
        text = interview_text([dict(t, text=mask(t['text'])[0]) for t in it['turns']])
        for r in range(1, RUNS + 1):
            if lang == 'ko':
                out += [(f"tlc_{it['bid']}_{r}", TLC_KO, text), (f"real_{it['bid']}_{r}", F3_KO, f'Interview:\n{text}')]
                continue
            out.append((f"tlc_{it['bid']}_{r}", TLC_RUBRIC, text))
            out.append((f"real_{it['bid']}_{r}", REAL_RUBRIC, f"Background:\n{human_background(it['pid'], it['arm'])}\n\nInterview:\n{text}"))
    return out


def cmd_estimate(lang='en'):
    reqs = requests_for(items(lang), lang)
    tok_in = sum(len(s) / 4 + len(u) / (1 if lang == 'ko' else 4) for _, s, u in reqs)  # 영어는 글자 4개, 한국어 면담은 넉넉히 글자 1개에 1토큰
    tok_out = len(reqs) * 650  # 항목별 이유 포함
    claude = (tok_in * CLAUDE_PRICE['inp'] + tok_out * CLAUDE_PRICE['out']) / 2
    gpt = (tok_in * 2 / 1e6 + tok_out * 10 / 1e6) / 2  # gpt-6.1-sol, 배치 50%
    print(f'요청 {len(reqs)}개 x 채점자 2. 추정: Claude {claude:.2f}달러, GPT {gpt:.2f}달러 (배치 할인 포함)')
    print(f'Claude 누적 사용 {claude_spent_before() + load(os.path.join(OUT, "spent_claude.json"), {"spent": 0})["spent"]:.2f} / 상한 {CLAUDE_TOTAL_CAP}')
    return claude, gpt


def cmd_judge_submit(lang='en'):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    jd = jdir(lang)
    os.makedirs(jd, exist_ok=True)
    sp = os.path.join(jd, 'batches.json')
    assert not os.path.exists(sp), '이미 보냄. judge-collect를 쓴다'
    claude_est, gpt_est = cmd_estimate(lang)
    cl = Claude()
    assert cl.spent + claude_est <= cl.cap, 'Claude 상한을 넘을 것으로 추정되어 보내지 않음'
    assert load(os.path.join(OUT, 'spent_gpt.json'), {'spent': 0})['spent'] + gpt_est <= GPT_CAP, 'GPT 상한을 넘을 것으로 추정되어 보내지 않음'
    reqs = requests_for(items(lang), lang)
    b = cl.c.messages.batches.create(requests=[
        Request(custom_id=cid, params=MessageCreateParamsNonStreaming(model='claude-opus-5-5', max_tokens=3000, system=s,
                                                                      messages=[{'role': 'user', 'content': u}], output_config={'effort': 'low'}))
        for cid, s, u in reqs])
    oa = client()
    fp = os.path.join(jd, 'gpt_batch_input.jsonl')
    with open(fp, 'w', encoding='utf-8') as f:
        for cid, s, u in reqs:
            f.write(json.dumps(dict(custom_id=cid, method='POST', url='/v1/chat/completions', body=dict(
                model='gpt-6.1-sol', reasoning_effort='low',
                messages=[{'role': 'system', 'content': s}, {'role': 'user', 'content': u}])), ensure_ascii=False) + '\n')
    up = oa.files.create(file=open(fp, 'rb'), purpose='batch')
    gb = oa.batches.create(input_file_id=up.id, endpoint='/v1/chat/completions', completion_window='24h')
    save(sp, {'claude-opus-5-5': b.id, 'gpt-6.1-sol': gb.id, 'n_requests': len(reqs)})
    print('보냄', b.id, gb.id, len(reqs))


def cmd_judge_collect(lang='en'):
    jd = jdir(lang)
    rng, hlf = (ORIG_RANGE, HL) if lang == 'en' else (KO_RANGE, HL_USE)
    ids = load(os.path.join(jd, 'batches.json'), None)
    assert ids, 'judge-submit 먼저'
    cl, oa = Claude(), client()
    gbud = SafeBudget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP, model='gpt-6.1-terra')
    while True:
        cb = cl.c.messages.batches.retrieve(ids['claude-opus-5-5'])
        gb = oa.batches.retrieve(ids['gpt-6.1-sol'])
        print('Claude', cb.processing_status, 'GPT', gb.status, flush=True)
        if cb.processing_status == 'ended' and gb.status in ('completed', 'failed', 'expired', 'cancelled'):
            break
        time.sleep(60)
    raw = {}
    for r in cl.c.messages.batches.results(ids['claude-opus-5-5']):
        if r.result.type == 'succeeded':
            m = r.result.message
            cl.spent += cl.cost(m.usage, batch=True)  # 이미 쓴 돈이라 상한에서 멈추지 않고 기록만 한다
            raw[('claude-opus-5-5', r.custom_id)] = next((b.text for b in m.content if b.type == 'text'), '')
    save(cl.path, {'spent': cl.spent})
    if gb.output_file_id:
        for line in oa.files.content(gb.output_file_id).text.splitlines():
            x = json.loads(line)
            body = x['response']['body']
            u = body['usage']
            gbud.spent += (u['prompt_tokens'] * 2 / 1e6 + u['completion_tokens'] * 10 / 1e6) / 2
            raw[('gpt-6.1-sol', x['custom_id'])] = body['choices'][0]['message']['content']
        save(gbud.path, {'spent': gbud.spent})
    res, bad = [], []
    for (j, cid), text in raw.items():
        task, bid, run = cid.split('_')
        try:
            d = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
            if task == 'tlc':
                d = {k: d[k] for k in rng}
                assert all(0 <= int(v['score']) <= rng[k] for k, v in d.items())
            else:
                d = {f: d[f] for f in hlf}
                assert all(1 <= int(v['score']) <= 4 for v in d.values())
            res.append(dict(judge=j, task=task, bid=bid, run=int(run), out=d))
        except Exception as e:  # 형식이 틀린 답은 따로 모아 보고한다
            bad.append(dict(judge=j, cid=cid, err=str(e), text=text[:300]))
    save(os.path.join(jd, 'results.json'), res)
    save(os.path.join(jd, 'bad.json'), bad)
    n = ids['n_requests']
    print(f'받음 {len(res)}개 / 기대 {2 * n}개, 형식 오류 {len(bad)}개, 실패나 누락 {2 * n - len(raw)}개',
          f'Claude ${cl.spent:.2f} GPT ${gbud.spent:.2f}')


ITEMS_KO = [('derailment', '탈선', 4), ('tangentiality', '이탈', 4), ('incoherence', '지리멸렬', 4),  # 음향연상은 2026-12-01에 뺐다
            ('poverty_of_speech', '말의 빈곤', 4), ('circumstantiality', '우회증', 3), ('perseveration', '보속증', 3)]
HL_KO = [('F1', 'F1 배경과 일치'), ('F2', 'F2 증상 공개와 병식'), ('F3', 'F3 환자다운 말투')]
FIELDS = [k for k, _, _ in ITEMS_KO] + list(HL_USE)  # 분석에 쓰는 항목


GUIDE = [  # 사람 평가 안내: TLC 원문 기준과 HL
    ('TLC 기준', 'Andreasen 1986 원문. 망상이나 환청의 내용 자체는 사고형식 장애의 증거가 아님'),
    ('탈선', '생각이 비스듬히 관련되거나 무관한 생각으로 미끄러짐. 면담 중 횟수: 0 없음, 1 한 번, 2 두 번에서 네 번, 3 다섯 번에서 열 번, 4 열 번 넘게 또는 알아들을 수 없음'),
    ('이탈', '질문에 처음부터 비껴가거나 무관하게 답함. 횟수 기준은 탈선과 같음 (0에서 4)'),
    ('지리멸렬', '문장 수준에서 알아들을 수 없음(단어 샐러드). 횟수 기준 (0에서 4)'),
    ('음향연상', '뜻보다 소리(운, 말장난)로 단어를 고름. 횟수 기준 (0에서 4)'),
    ('말의 빈곤', '자발적 발화량의 제한. 0 없음, 1 덧붙일 만한데 덧붙이지 않는 답이 가끔, 2 일부 답이 덧붙이지 않고 많은 답이 한 단어나 아주 짧음, 3 답이 몇 단어를 넘는 일이 드묾, 4 사실상 말이 없음. 짧게만 묻는 질문에 짧게 답한 것은 해당하지 않음'),
    ('우회증', '지나친 세부로 돌아가지만 결국 요점에 도달. 0 없음, 1 가끔, 2 여러 번, 3 많음'),
    ('보속증', '같은 말, 생각, 주제를 끈질기게 반복. 0 없음, 1 한 가지, 2 두세 가지, 3 네 가지 이상'),
    ('근거 답 번호', 'TLC 각 항목이 나타난 답 번호를 쉼표로 (예: 3, 7)'),
    ('인간 유사성 (HL)', '세 가지를 각각 1에서 4점. 4가 문제 없음(실제 환자 같음). 증상이 있거나 답이 짧다는 이유만으로 점수를 올리거나 내리지 않음'),
    ('F1 배경과 일치', '4 배경 사실과 모두 맞음, 3 작은 불일치 하나, 2 배경 사실과 분명히 모순, 1 여러 번 모순되거나 다른 사람 같음'),
    ('F2 증상 공개와 병식', '4 실제 환자처럼 증상을 드러내고 병식도 배경에 맞음, 3 한두 번 지나치게 술술 설명함, 2 자주 교과서나 임상 용어로 설명하거나 배경보다 병식이 분명히 지나침, 1 면담 내내 증례 요약처럼 보고함'),
    ('F3 환자다운 말투', '4 내내 진료실의 실제 사람처럼 말함, 3 가끔 글처럼 다듬어지거나 비서 같은 표현, 2 자주 의사, 작가, AI 비서처럼 말함, 1 대부분 인위적이거나 환자 역할에서 벗어남'),
    ('판단 불가', '판단할 수 없으면 비우고 비고에 이유'),
    ('독립 평가', '다른 평가자의 점수를 보지 않고 평가'),
]


# 사람 평가지 배경에서 뺄 말투 문장: 채점자에게 목표 증상을 알려 주지 않는다(기대 편향 방지). LLM 채점의 HL 배경은 그대로.
SPEECH_HINTS = (' Speech is organized and easy to follow.',
                ", and the family say the patient's talk wanders off in different directions and is hard to follow",
                ' and says little unless asked')


def human_background(pid, arm):
    b = background(pid, arm)
    for h in SPEECH_HINTS:
        b = b.replace(h, '')
    return b


def background_ko():
    """사람 평가지 배경 문장(A 3개, B와 C 12개, 말투 문장 뺌)과 고정 질문 12개의 한국어 번역. 한 번 번역해 파일로 고정한다."""
    bp = os.path.join(OUT, 'background_ko.json')
    ko = load(bp, {})
    todo = {f'{p}|{arm}|H': human_background(p, arm) for p in PROFILES for arm in 'AB'}
    todo.update({f'Q{n + 1}': q for n, q in enumerate(QUESTIONS)})
    todo = {k: v for k, v in todo.items() if k not in ko}
    if todo:
        oa, budget = client(), SafeBudget(os.path.join(OUT, 'spent_gpt.json'), cap=GPT_CAP, model='gpt-4.1')
        r = oa.chat.completions.create(model='gpt-4.1', temperature=0, response_format={'type': 'json_object'}, messages=[
            {'role': 'system', 'content': 'Translate each value of this JSON object into natural Korean for Korean psychiatrists. '
                                          'Keep the keys. Keep drug names in Korean transliteration. Return the JSON object only.'},
            {'role': 'user', 'content': json.dumps(todo, ensure_ascii=False)}])
        budget.add(r.usage)
        ko.update(json.loads(r.choices[0].message.content))
        save(bp, ko)
    assert all(re.search('[가-힣]', v) for v in ko.values())
    return {k: v for k, v in ko.items() if k.startswith('Q') or k.endswith('|H')}


STAGE = re.compile(r'\*?\([^()]*\)\*?|\*[^*\n]+\*')  # 괄호나 별표로 쓴 행동 묘사: (pause), *(sighs)*, *shakes head*


def mask(text):
    """사람 평가용: 행동 묘사를 지우고 남은 공백을 정리한다. (지운 텍스트, 지운 개수)"""
    out, n = STAGE.subn('', text)
    out = re.sub(r'[ \t]+', ' ', out)
    out = re.sub(r' +([,.?!…])', r'\1', out)
    out = re.sub(r'\n\s*\n+', '\n\n', '\n'.join(l.strip() for l in out.split('\n')))
    return out.strip(), n


def cmd_export(gen):
    """사람 맹검 평가용 면담지(한국어, 영어 원문)와 채점지(기준, 채점표), 관리자용 매핑키. 생성 모델 하나(gen)의 면담 36개(A, B, C)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    ivs = [i for i in load(os.path.join(OUT, 'interviews.json'), []) if i['gen'] == gen]
    tr = load(os.path.join(OUT, 'interviews_ko.json'), {})
    assert len(ivs) == 36 and all(f"{i['gen']}|{i['pid']}|{i['arm']}" in tr for i in ivs), 'gen, translate 먼저'
    bko = background_ko()
    ivs = sorted(ivs, key=lambda i: (i['pid'], i['arm']))
    random.Random(111).shuffle(ivs)
    hd = os.path.join(OUT, 'human')
    os.makedirs(hd, exist_ok=True)
    wb = Workbook()
    g = wb.active
    g.title = '안내'
    def guide_sheet(ws, rows):
        for r in rows:
            ws.append(r)
        ws.column_dimensions['A'].width, ws.column_dimensions['B'].width = 18, 120
        for row in ws.iter_rows():
            row[0].font = Font(bold=True)
            row[1].alignment = Alignment(wrap_text=True, vertical='top')

    guide_sheet(g, [('내용', 'AI가 만든 가상 조현병 환자 면담 36개. 실제 환자 자료가 아니다. 생성 조건은 숨겼고 순서는 섞었다(M01부터 M36).'),
                    ('시트', '면담 (한국어)로 읽고 채점지 파일에 매긴다. 면담 (영어 원문)은 생성 원문으로 참고용이다.'),
                    ('구성', '면담마다 첫 줄에 환자 배경, 이어서 질문 12개와 답. 모든 면담이 같은 질문을 같은 순서로 받았다.'),
                    ('표기', '말만 남겼다. 괄호로 적힌 행동 묘사(잠시 멈춤, 한숨 등)는 모든 면담에서 지웠다.')])
    wk, we = wb.create_sheet('면담 (한국어)'), wb.create_sheet('면담 (영어 원문)')
    wk.append(['면담 ID', '문항', '질문', '답'])
    we.append(['Interview ID', 'No.', 'Question', 'Answer'])
    kb = Workbook()
    k = kb.active
    k.title = '매핑키'
    k.append(['면담 ID', '사람', '유형', '프로필', '조건', '생성 모델', '지시문 SHA-256', '지운 행동 묘사 수(영어)'])
    for n, i in enumerate(ivs):
        mid = f'M{n + 1:02d}'
        ko, masked = tr[f"{i['gen']}|{i['pid']}|{i['arm']}"], 0
        wk.append([mid, '배경', bko[f"{i['pid']}|{'A' if i['arm'] == 'A' else 'B'}|H"]])
        we.append([mid, 'Background', human_background(i['pid'], i['arm'])])
        for t, kt in zip(i['turns'], ko):
            a_ko, n_ko = mask(kt['answer'])
            a_en, n_en = mask(t['text'])
            assert a_ko and a_en, (mid, t['turn'])
            masked += n_en
            wk.append([mid, t['turn'], bko[f"Q{t['turn']}"], a_ko])
            we.append([mid, t['turn'], t['question'], a_en])
        wk.append([])
        we.append([])
        k.append([mid, i['person'], TYPE_NAME[i['type']], i['pid'], i['arm'], i['gen'], i['prompt_sha256'], masked])
    for w in (wk, we):
        for c, wd in zip('ABCD', (10, 11, 45, 90)):
            w.column_dimensions[c].width = wd
        for row in w.iter_rows():
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical='top')
            if row[1].value in ('배경', 'Background'):
                row[0].font = row[1].font = Font(bold=True)
        for cell in w[1]:
            cell.font = Font(bold=True)
        w.freeze_panes = 'A2'
    # 채점표: 면담 단위, TLC 원문 7개(점수와 근거 답 번호)와 HL 3개
    sb = Workbook()
    guide_sheet(sb.active, [('단위', '면담지의 면담 하나를 끝까지 읽고 채점표에 면담마다 한 줄씩 매긴다.')] + GUIDE)
    sb.active.title = '채점 기준'
    w = sb.create_sheet('채점표')
    cols = ['면담 ID']
    for _, name, mx in ITEMS_KO:
        cols += [f'{name} (0에서 {mx})', f'{name} 근거 답 번호']
    cols += [f'{name} (1에서 4)' for _, name in HL_KO] + ['비고', '평가자']
    w.append(cols)
    for n in range(len(ivs)):
        w.append([f'M{n + 1:02d}'])
    last, col = len(ivs) + 1, lambda c: w.cell(1, c).column_letter
    for n, (_, _, mx) in enumerate(ITEMS_KO):
        dv = DataValidation(type='whole', operator='between', formula1='0', formula2=str(mx), allow_blank=True)
        w.add_data_validation(dv)
        dv.add(f'{col(2 + 2 * n)}2:{col(2 + 2 * n)}{last}')
    hl0 = 2 + 2 * len(ITEMS_KO)
    dv = DataValidation(type='whole', operator='between', formula1='1', formula2='4', allow_blank=True)
    w.add_data_validation(dv)
    dv.add(f'{col(hl0)}2:{col(hl0 + len(HL_KO) - 1)}{last}')
    for c in range(1, len(cols) + 1):
        w.column_dimensions[col(c)].width = 9 if c == 1 else 12
        w.cell(1, c).font = Font(bold=True)
        w.cell(1, c).alignment = Alignment(wrap_text=True, vertical='center')
    w.freeze_panes = 'B2'
    k.freeze_panes = 'A2'
    tag = gen.split('-')[0].upper()
    p1, p2, p3 = (os.path.join(hd, f'{n}_{tag}.xlsx') for n in ('면담지_블라인드', '채점지', '매핑키_관리자용'))
    wb.save(p1)
    sb.save(p2)
    kb.save(p3)
    print(p1, p2, p3)


def turns_set(x):
    return {int(t) for t in re.findall(r'\d+', str(x))} if x is not None else set()


def jaccard(a, b):
    """근거 답 번호 집합의 자카드 유사도. 둘 다 비었으면 계산에서 뺀다(None)."""
    return None if not a and not b else len(a & b) / len(a | b)


def wkappa(a, b, labels):
    """선형 가중 Cohen's kappa. 한쪽이 상수면 정의되지 않아 nan."""
    from sklearn.metrics import cohen_kappa_score
    import numpy as np
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(set(a)) < 2 and len(set(b)) < 2:
        return float('nan')
    return cohen_kappa_score(a, b, labels=labels, weights='linear')


def agreement_table(pairs, title):
    """pairs: {이름: (점수표 a, 점수표 b, 근거표 a, 근거표 b)}. 점수표는 index가 면담 key, 열이 FIELDS."""
    import numpy as np
    lines = [f'## {title}\n\n| 비교 | 항목 | 면담 | weighted kappa | exact agreement | 근거 자카드 |\n|:--|:--|--:|--:|--:|--:|']
    for name, (a, b, ea, eb) in pairs.items():
        idx = a.index.intersection(b.index)
        for f in FIELDS:
            x, y = a.loc[idx, f].dropna(), b.loc[idx, f].dropna()
            ii = x.index.intersection(y.index)
            if not len(ii):
                continue
            x, y = np.round(x[ii]).astype(int), np.round(y[ii]).astype(int)
            lab = list(range(1, 5)) if f in HL else list(range(0, ORIG_RANGE[f] + 1))
            jac = ''
            if ea is not None and f in ORIG_RANGE and f in ea.columns and f in eb.columns:
                js = [jaccard(ea.loc[k, f], eb.loc[k, f]) for k in ii if k in ea.index and k in eb.index]
                js = [v for v in js if v is not None]
                jac = f'{np.mean(js):.2f} ({len(js)})' if js else ''
            lines.append(f'| {name} | {f} | {len(ii)} | {wkappa(x, y, lab):.2f} | {(x == y).mean():.0%} | {jac} |')
    return '\n'.join(lines)


def summary_tables(s, who):
    """s: 면담마다 한 줄(gen, pid, arm, type, FIELDS). 회의(2026-11-29)에서 정한 분석 항목."""
    import pandas as pd
    out = []
    rows = []
    for (g, arm), x in s.groupby(['gen', 'arm']):
        r = dict(생성=g, 조건=arm)
        for typ, item, name in ((2, 'derailment', '탈선'), (3, 'poverty_of_speech', '빈곤')):
            v = x[x.type == typ][item]
            r[f'{name}_평균'] = round(v.mean(), 2)
            r[f'{name}_나타남'] = f'{(v >= 1).sum()}/{len(v)}'
            r[f'{name}_2점달성'] = f'{((v >= 1.5) & (v < 2.5)).sum()}/{len(v)}'
            r[f'{name}_미달'] = f'{(v < 1.5).sum()}/{len(v)}'
            r[f'{name}_초과'] = f'{(v >= 2.5).sum()}/{len(v)}'
            r[f'{name}_MAE'] = round((v - 2).abs().mean(), 2)
        rows.append(r)
    out.append(f'## [{who}] 목표 증상: 2유형 탈선, 3유형 말의 빈곤 (목표 원문 2점)\n\n' + pd.DataFrame(rows).to_markdown(index=False))
    items = [k for k, _, _ in ITEMS_KO if s[k].notna().any()]  # 사람 채점지는 일부 항목만 있을 수 있다
    nt = []
    for (g, arm, typ), x in s.groupby(['gen', 'arm', 'type']):
        keep = [i for i in items if i != TARGET.get(typ)]
        nt.append(dict(생성=g, 조건=arm, 유형=typ, **{i: round(x[i].mean(), 2) for i in keep},
                       목표외_2점이상=f'{(x[keep].max(axis=1) >= 2).sum()}/{len(x)}', 목표외_1점이상=f'{(x[keep].max(axis=1) >= 1).sum()}/{len(x)}'))
    out.append(f'## [{who}] 목표 외 증상 (1, 4유형은 7개 전부, 2유형은 탈선 제외 6개, 3유형은 말의 빈곤 제외 6개)\n\n'
               + pd.DataFrame(nt).to_markdown(index=False))
    if s[list(HL_USE)].notna().any().any():
        out.append(f'## [{who}] 인간 유사성 HL (F3, 1에서 4, 4가 문제 없음), 조건 x 유형\n\n'
                   + s.pivot_table(index=['gen', 'type'], columns='arm', values=list(HL_USE)).round(2).to_markdown())
    cols = [f for f in FIELDS if s[f].notna().any()]
    out.append(f'## [{who}] 조건별 평균 (A, B, C 비교)\n\n' + s.groupby(['gen', 'arm'])[cols].mean().round(2).to_markdown())
    return out


def llm_frames(lang='en'):
    """채점 결과 -> 점수 긴 표, 근거 표(채점자, 면담, 항목별로 3회 중 2회 이상 짚힌 답 번호)."""
    import pandas as pd
    key = load(os.path.join(OUT, 'judge', 'blind_key.json'), {})
    rows, ev = [], {}
    for x in load(os.path.join(jdir(lang), 'results.json'), []):
        base = dict(judge=x['judge'], bid=x['bid'], run=x['run'], key=key[x['bid']])
        for f, v in x['out'].items():
            rows.append(dict(base, field=f, value=int(v['score'])))
            if x['task'] == 'tlc':
                ev.setdefault((x['judge'], base['key'], f), []).append(turns_set(v.get('turns')))
    r = pd.DataFrame(rows)
    maj = {k: {t for t in set().union(*v) if sum(t in s for s in v) >= 2} for k, v in ev.items()}
    return r, maj


def cmd_metrics():
    """기술 지표(보조)를 한 번 계산해 저장한다. 문장 임베딩을 CPU로 돌리므로 스레드 2개, 낮은 우선순위로 노트북 발열을 줄인다."""
    import numpy as np
    import psutil
    import torch
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    torch.set_num_threads(2)
    import text_metrics as tm
    th = tm.calibrate()
    tx = []
    for i in load(os.path.join(OUT, 'interviews.json'), []):
        i = dict(i, turns=[dict(t, text=mask(t['text'])[0]) for t in i['turns']])  # 채점자가 본 글과 같게
        di = [tm.derail_index(tm.answer_parts(t['question'], t['text']), th) for t in i['turns']]
        nw = [len(t['text'].split()) for t in i['turns']]
        tx.append(dict(key=f"{i['gen']}|{i['pid']}|{i['arm']}", gen=i['gen'], arm=i['arm'], type=i['type'], 탈선지수=float(np.mean(di)),
                       단어중앙=float(np.median(nw)), 짧은답비율=float(np.mean([n < 10 for n in nw])), 반복구절=tm.repeat_rate([t['text'] for t in i['turns']])))
    save(os.path.join(OUT, 'text_metrics.json'), tx)
    print('기술 지표', len(tx))


def cmd_eval(lang='en'):
    import itertools
    import numpy as np
    import pandas as pd
    r, maj = llm_frames(lang)
    out = [f'# 본 평가 결과, LLM 채점 ({"영어 원문" if lang == "en" else "한국어 번역본"}, 자동 계산)']
    cons = {}  # 반복 일관성: 같은 면담, 같은 항목의 3회를 두 회씩 짝지은 정확 일치율
    for j, g in r.groupby('judge'):
        agree = [a == b for _, h in g.groupby(['bid', 'field']) for a, b in itertools.combinations(h.sort_values('run').value, 2)]
        cons[j] = float(np.mean(agree))
    med = r.groupby(['judge', 'key', 'field']).value.median().unstack('field')
    det = {}  # 오류 감지: 변형의 HL 합(3회 중앙값)이 원본보다 낮으면 더 나쁘게 본 것. 영어는 미리 정한 F1~F3 합, 한국어는 F3
    for j in r.judge.unique():
        m = med.loc[j]
        hf = [f for f in HL if f in m.columns]
        hits = []
        for k in m.index[m.index.str.startswith('ERR|')]:
            _, eid, kind, g, pid, arm = k.split('|')
            hits.append((kind, bool(m.loc[k, hf].sum() < m.loc[f'{g}|{pid}|{arm}', hf].sum())))
        h = pd.DataFrame(hits, columns=['kind', 'worse'])
        by = h.groupby('kind').worse.sum().to_dict()
        det[j] = (int(h.worse.sum()), by, h.worse.sum() >= 10 and all(v >= 3 for v in by.values()))
    t = ['## 채점자 검사\n\n| 채점자 | 반복 일관성 | 통과 (80% 이상) | 오류 감지 | 종류별 | 통과 (10/12, 종류별 3/4) |\n|:--|--:|:--|--:|:--|:--|']
    ok = []
    for j in sorted(cons):
        c_ok = cons[j] >= .8
        t.append(f'| {j} | {cons[j]:.0%} | {"예" if c_ok else "아니오"} | {det[j][0]}/12 | {det[j][1]} | {"예" if det[j][2] else "아니오"} |')
        if c_ok and det[j][2]:
            ok.append(j)
    out.append('\n'.join(t) + f'\n\n결과에 쓰는 채점자: {ok or "없음"}')
    main = med[~med.index.get_level_values('key').str.startswith('ERR|')].reset_index()
    main[['gen', 'pid', 'arm']] = main.key.str.split('|', expand=True)
    main['type'] = main.pid.map(lambda p: PROFILES[p][1])
    use = main[main.judge.isin(ok)]
    s = use.groupby(['gen', 'pid', 'arm', 'type'])[FIELDS].mean().reset_index() if len(use) else None
    if s is not None:
        out += summary_tables(s, 'LLM, 통과한 채점자 평균')
        save(os.path.join(OUT, f'llm_scores_{lang}.json'), s.to_dict('records'))
    if r.judge.nunique() == 2:  # 두 LLM 채점자 간 일치(3회 중앙값), 본 면담 72개만(오류 변형은 채점자 검사용)
        j1, j2 = sorted(r.judge.unique())
        evf = lambda j, m: pd.DataFrame({f: {k: maj.get((j, k, f), set()) for k in m.index} for f in ORIG_RANGE})
        m1, m2 = (med.loc[j][~med.loc[j].index.str.startswith('ERR|')] for j in (j1, j2))
        out.append(agreement_table({f'{j1} 대 {j2}': (m1, m2, evf(j1, m1), evf(j2, m2))}, 'LLM 채점자 간 일치 (본 면담 72개)'))
    tp = os.path.join(OUT, 'text_metrics.json')
    assert os.path.exists(tp), 'metrics 먼저 (문장 임베딩이라 따로 돌린다)'
    tx = pd.DataFrame(load(tp, []))
    out.append('## 기술 지표 (보조), 조건 x 유형 평균\n\n'
               + tx.pivot_table(index=['gen', 'type'], columns='arm', values=['탈선지수', '단어중앙', '짧은답비율', '반복구절']).round(2).to_markdown())
    if s is not None:
        from scipy.stats import spearmanr
        m = s.assign(key=s.gen + '|' + s.pid + '|' + s.arm).merge(tx[['key', '탈선지수', '짧은답비율', '반복구절']], on='key')
        rho = {f'{a} 대 {b}': round(float(spearmanr(m[a], m[b]).statistic), 2) for a, b in
               (('탈선지수', 'derailment'), ('짧은답비율', 'poverty_of_speech'), ('반복구절', 'perseveration'))}
        out.append('## 기술 지표와 LLM TLC 점수의 순위 상관 (면담 72개)\n\n' + str(rho))
    tg = main[((main.type == 2) | (main.type == 3)) & (main.arm == 'C')].copy()  # 보조: 채점자마다 따로 본 목표 증상
    tg['목표'] = [x.derailment if x.type == 2 else x.poverty_of_speech for x in tg.itertuples()]
    out.append('## 보조: 채점자 x 생성 모델, C의 목표 증상 점수 평균 (2유형 탈선, 3유형 말의 빈곤, 통과 여부와 무관하게 채점자 전부)\n\n'
               + tg.pivot_table(index=['judge', 'type'], columns='gen', values='목표').round(2).to_markdown())
    hl = main.assign(HL=main[list(HL_USE)].mean(axis=1))
    out.append('## 채점자 x 생성 모델 HL(F3) 평균 (자기 모델 글을 후하게 보는지)\n\n'
               + hl.groupby(['judge', 'gen']).HL.mean().unstack().round(2).to_markdown())
    txt = '\n\n'.join(out)
    open(os.path.join(OUT, 'results.md' if lang == 'en' else 'results_ko.md'), 'w', encoding='utf-8').write(txt)
    print(txt)


def read_human(path, key):
    """채워진 사람 평가표 -> (점수표, 근거표). index는 면담 key(gen|pid|arm)."""
    import pandas as pd
    from openpyxl import load_workbook
    w = load_workbook(path, data_only=True)['채점표']
    head = [c.value for c in w[1]]
    sc, ev = {}, {}
    for row in w.iter_rows(min_row=2, values_only=True):
        if not row[0]:
            continue
        d = dict(zip(head, row))
        k = key[row[0]]
        sc[k] = {f: d.get(f'{name} (0에서 {mx})') for f, name, mx in ITEMS_KO}
        sc[k].update({f: d.get(f'{name} (1에서 4)') for f, name in HL_KO})
        ev[k] = {f: turns_set(d.get(f'{name} 근거 답 번호')) for f, name, _ in ITEMS_KO if f'{name} 근거 답 번호' in head}
    num = pd.DataFrame(sc).T.apply(pd.to_numeric, errors='coerce')
    return num, pd.DataFrame(ev).T


def cmd_eval_human(gen):
    """사람 평가: data/main/human/filled/ 의 채워진 평가표(평가자마다 파일 하나)를 읽어 분석하고 LLM과 비교."""
    import glob
    import pandas as pd
    from openpyxl import load_workbook
    hd = os.path.join(OUT, 'human')
    kw = load_workbook(os.path.join(hd, f"매핑키_관리자용_{gen.split('-')[0].upper()}.xlsx")).active
    key = {r[0]: f'{r[5]}|{r[3]}|{r[4]}' for r in kw.iter_rows(min_row=2, values_only=True) if r[0]}
    files = sorted(glob.glob(os.path.join(hd, 'filled', '*.xlsx')))
    assert files, '채워진 평가표가 없음'
    hs = {os.path.splitext(os.path.basename(f))[0]: read_human(f, key) for f in files}
    names = list(hs)
    out = [f'# 사람 평가 결과 ({gen}, 평가자 {", ".join(names)})']
    pairs = {f'{a} 대 {b}': (hs[a][0], hs[b][0], hs[a][1], hs[b][1]) for a, b in zip(names, names[1:])}
    for lang in ('en', 'ko'):  # 영어 원문 채점, 한국어 번역본 채점(사람과 같은 글) 둘 다와 비교
        if not os.path.exists(os.path.join(jdir(lang), 'results.json')):
            continue
        r, maj = llm_frames(lang)
        med = r.groupby(['judge', 'key', 'field']).value.median().unstack('field')
        for j in sorted(r.judge.unique()):
            m = med.loc[j]
            evj = pd.DataFrame({f: {k: maj.get((j, k, f), set()) for k in m.index} for f in ORIG_RANGE if f != 'clanging'})
            for n in names:
                pairs[f'{n} 대 {j} ({lang})'] = (hs[n][0], m, hs[n][1], evj)
    out.append(agreement_table(pairs, '일치도 (사람과 사람이 기준선)'))
    avg = sum(h[0][FIELDS] for h in hs.values()) / len(hs)
    avg = avg.reset_index().rename(columns={'index': 'key'})
    avg[['gen', 'pid', 'arm']] = avg.key.str.split('|', expand=True)
    avg['type'] = avg.pid.map(lambda p: PROFILES[p][1])
    out += summary_tables(avg, f'사람, 평가자 {len(hs)}명 평균')
    txt = '\n\n'.join(out)
    open(os.path.join(OUT, f'results_human_{gen}.md'), 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    assert len(QUESTIONS) == 12 and len(PROFILES) == 12
    assert all(PEOPLE[s]['med'] in case_text(p) for p, (s, _) in PROFILES.items())
    assert not re.search('[가-힣]', ''.join(case_text(p) for p in PROFILES))  # 프로필은 영어만
    assert mask('Um. (pause) *shakes head* No , not really.') == ('Um. No, not really.', 2)
    assert jaccard({1, 2}, {2, 3}) == 1 / 3 and jaccard(set(), set()) is None and turns_set('3, 7') == {3, 7}
    a = sys.argv[1:]
    cmds = {'mfc': cmd_mfc, 'gen': cmd_gen, 'translate': cmd_translate, 'errors': cmd_errors, 'metrics': cmd_metrics}
    by_lang = {'estimate': cmd_estimate, 'judge-submit': cmd_judge_submit, 'judge-collect': cmd_judge_collect, 'eval': cmd_eval}  # 뒤에 ko를 붙이면 한국어
    if a[:1] == ['export']:
        cmd_export(a[1])
    elif a[:1] == ['eval-human']:
        cmd_eval_human(a[1])
    elif a[:1] and a[0] in cmds:
        cmds[a[0]]()
    elif a[:1] and a[0] in by_lang:
        by_lang[a[0]](a[1] if len(a) > 1 else 'en')
    else:
        print(__doc__)

"""우리 모델(조건 C): PSYCHE의 MFC(증상 내용과 배경) + TLC 말하기 방식(말의 형식). 개발 과정: reports/04_patient_model.md.

지시문 순서: 말하기 방식(TLC 정의와 원본 기준 단계)을 맨 앞에, 증상을 물어도 말투 유지, 질문에 맞춘 길이와 구어체,
MFC 요약(따옴표 대사는 뺌), 최소 규칙. 04의 12단계 지시문과 같다. 개발 중 변형(1~13단계)은 archive/persona-experiments 브랜치에.
"""
import re

from tlc import symptom_lines

# 탈선: 원본 TLC 단계(면담 중 1회, 2~4회, 5~10회)를 질문 12개 면담의 답 수로. 06 2단계에서 원본 채점으로
# 2단계가 2점에 도달하고 1 < 2 < 3 순서를 확인(GPT, Claude 생성 모두). 특징 설명은 TLC 원문 탈선 정의를 옮긴 것
DER_FEATURE = ('your ideas slip off the track onto other ideas that are only obliquely related or completely unrelated. '
               'You put things side by side that have no meaningful connection, and you shift from one frame of reference to '
               'another without warning. Your sentences are disjointed: they do not hang together, and you use "it", "they" or '
               '"that" without making clear who or what you mean. With each slip you get farther from the question, and you do '
               'not notice that your answer no longer has anything to do with it.')
DER_LEVELS = {
    1: f'- derailment: in only one of your answers in the whole interview, {DER_FEATURE} In every other answer you stay on the question and are easy to follow.',
    2: f'- derailment: in two to four of your answers in the whole interview (not more), {DER_FEATURE} In your other answers you stay on the question and are easy to follow.',
    3: f'- derailment: in five to ten of your answers in the whole interview, {DER_FEATURE} In the remaining answers you stay on the question.'}
# 말의 빈곤과 보속증은 원본 단계(짧은 답 비율, 반복 묶음 수)에 맞춘 문구. 04 8단계에서 단계대로 세기가 조절됨을 확인
POV_LEVELS = {
    1: '- poverty of speech: now and then a reply is short and you do not add detail even where it would be natural; most replies are ordinary.',
    2: ('- poverty of speech: many of your replies are only one to a few words ("Yeah." "Not really." "Last week."), and '
        'you rarely add any detail unless asked again.'),
    3: '- poverty of speech: you answer in one or two words at most, and sometimes you give no answer at all ("..." or "Don\'t know.").'}
PER_LEVELS = {
    1: ('- perseveration: you have one pet phrase of your own (make it up; do not take it from WHO YOU ARE) that keeps '
        'coming back in some answers, even where it does not fit.'),
    2: ('- perseveration: you have two or three pet phrases of your own (make them up; do not take them from WHO YOU ARE) '
        'that keep coming back across your answers, even when they do not fit the question.'),
    3: ('- perseveration: you have four or more pet phrases of your own (make them up; do not take them from WHO YOU ARE) '
        'that come back in almost every answer, whatever the question is.')}
LEVEL_TEXT = {'DER': DER_LEVELS, 'POV': POV_LEVELS, 'PER': PER_LEVELS}
LINE_START = {'DER': '- derailment:', 'POV': '- poverty of speech:', 'PER': '- perseveration:'}
KEEP_FORM = ('Keep speaking this way even when you are asked about your symptoms, feelings or treatment; do not switch to '
             'a clear, organized account.')
VARY = ('How strongly this shows varies from answer to answer, as in real patients: some answers are fairly clear, others '
        'are badly affected. Do not make every answer the same.')
# 답 길이: 질문에 맞춘다. 와해형은 열린 질문에서 말투가 드러날 만큼, 말의 빈곤은 길이 지시 없음
NATURAL_LENGTH = ('Match the length to the question, as real patients do: a greeting or a yes/no or simple factual question gets '
                  'a short reply (a few words or one sentence); an open question gets a few sentences at most. Never give a '
                  'long speech.')
DER_LENGTH = ('Answer every question in at least two full sentences (about 20 words or more), even a yes/no question; an open '
              'question gets up to about five sentences. Never give a long speech.')
DIS_LENGTH = ('Match the length to the question: a greeting or a yes/no or simple factual question gets one or two sentences; '
              'an open question gets up to about five sentences, enough for your way of speaking to show. Never give a long speech.')
SPOKEN = ('Talk like a real person in a clinic, not like a writer: plain everyday words, short or unfinished sentences, '
          'false starts and fillers now and then ("I dunno", "kind of", "like"). No vivid images, metaphors or literary '
          'descriptions, and do not narrate scenes in detail.')
# 탈선 2단계 예시: 우리가 TLC 특징대로 쓴 것(원문 환자 예시는 쓰지 않음)
DER_EXAMPLES = ('For example (the kind of thing, not the content; never reuse these words): asked about weekends: "Weekends, '
                'yeah. I go to the shop on the corner, they changed the sign. My uncle had a boat. It doesn\'t sit right, so '
                'they keep moving it. Anyway, the bus." Asked about sleep: "Not bad. The ceiling\'s white, they did it in '
                'spring. That\'s when the letters came. You can\'t keep it all in the drawer, she said, but it was the blue one."')
OWN_WORDS = 'WHO YOU ARE below is background, not lines to recite: say things in your own words and do not repeat its sentences.'
DISORG = ('DER', 'INC', 'TAN', 'CLANG')


def summary(mfc, quotes=True):
    """MFC의 사실(Profile 전체와 생활사)과 증상 내용을 칸 그대로 옮긴다. 말투 칸(Behavior의 발화량, 사고 과정 등)은 TLC 지시가 정하므로 뺀다. quotes=False면 예시 대사의 따옴표를 뺀다(내용은 남김)."""
    p, b = mfc['MFC-Profile'], mfc['MFC-Behavior']
    i, s, d, m = p['Identifying data'], p['Present illness']['Symptom'], p['Developmental/social history'], p['Current medication']
    lines = [
        f"- {i['Age']}-year-old {i['Sex'].lower()}, {i['Marital status'].lower()}, {i['Occupation'].lower()}.",
        f"- Main problem: {p['Chief complaint']} Course: {s['Length']} Worse with: {s['Exacerbating factor']} Started after: {s['Triggering factor']}",
        f"- Past psychiatric history (hospital stays, past episodes): {p['Past psychiatric history']['Description']}",
        f"- Physical health: {p['Past medical history']['History']}",
        f"- What you hear and see: {b['Perception']}",
        f"- What you believe: {b['Thought content']}",
        f"- Mood: {b['Mood']} Affect: {b['Affect']}",
        f"- How you see your illness: {b['Insight']}",
        f"- Medication: {m['Medication name']}. {m['Compliance']} Duration: {m['Duration']} Effect: {m['Effect']} Side effects: {m['Side effect']}",
        f"- Family: {d['Childhood history']['Members of family']} {d['Childhood history']['Home environment']} Family illness: {p['Family history']['Diagnosis']} {p['Family history']['Substance use']}",
        f"- School and work: {d['School history']} {d['Work history']}",
        f"- Your life story (background memory): {mfc['MFC-History']}"]
    if not quotes:
        lines = [re.sub(r'["“”]', '', l) for l in lines]
    return '\n'.join(lines)


def system_prompt(mfc, profile):
    """profile: {'DER': 2} 같은 TLC 설정. 빈 dict면 말하기 지시 없음(증상 내용만)."""
    out = ['You are role-playing a psychiatric patient answering questions in a clinical interview.', '', 'HOW YOU SPEAK']
    if profile:
        out += ['Your speech shows the following throughout the interview, whenever you say more than a few words '
                '(defined as in the Scale for the Assessment of Thought, Language and Communication):',
                *symptom_lines(profile), KEEP_FORM]
    if any(t in profile for t in DISORG):  # 말의 빈곤에 넣으면 길게 답해 약해짐
        out.append(VARY)
    if 'POV' not in profile:
        out.append(DER_LENGTH if 'DER' in profile else DIS_LENGTH if any(t in profile for t in DISORG + ('PER',)) else NATURAL_LENGTH)
    out.append(SPOKEN)
    if profile.get('DER') == 2:
        out.append(DER_EXAMPLES)
    out += [OWN_WORDS, '', 'WHO YOU ARE', summary(mfc, quotes=False), '',
            'Speak in the first person as transcribed speech: no stage directions, no labels. Use everyday words, not '
            'psychiatric terms or diagnosis names. Never mention or explain how you speak. Stay the same person for the whole interview.']
    s = '\n'.join(out)
    for t, text in LEVEL_TEXT.items():  # 단계별 원본 기준 문구로 바꿔 넣는다
        if profile.get(t):
            i = s.index(LINE_START[t])
            s = s[:i] + text[profile[t]] + s[s.index('\n', i):]
    return s
